//! Embedding lookup: token id to its f32 row of the embedding matrix.
//!
//! The embedding tensor is q4_0 like every other weight matrix, so a lookup is
//! a row address followed by a dequantization of that row's blocks. Dequant is
//! `stride::q4_0::dequant_block`, the same routine the kernels use, so the
//! reader, the kernels, and this path cannot disagree about the block layout.

use stride::q4_0::{BLOCK_BYTES, QK, dequant_block};
use stride_gguf::QTensor;

use crate::ForwardError;

/// A q4_0 embedding matrix: `vocab` rows of `dim` weights, row-major.
pub struct Embedding<'a> {
    blocks: &'a [u8],
    dim: usize,
    vocab: usize,
    /// Blocks spanned by one row, `dim / 32`.
    blocks_per_row: usize,
}

impl<'a> Embedding<'a> {
    /// Wraps a `token_embd.weight` tensor.
    ///
    /// ggml dimension order is fastest-varying first, so the tensor's dims are
    /// `[dim, vocab]`: `vocab` rows of `dim` weights each.
    pub fn new(tensor: &QTensor<'a>) -> Result<Self, ForwardError> {
        let [dim, vocab] = tensor.dims[..] else {
            return Err(ForwardError::EmbeddingRank {
                rank: tensor.dims.len(),
            });
        };
        let dim = dim as usize;
        let vocab = vocab as usize;
        if !dim.is_multiple_of(QK) {
            return Err(ForwardError::EmbeddingDim { dim });
        }
        let blocks_per_row = dim / QK;
        let expected = vocab * blocks_per_row;
        if tensor.block_count() != expected {
            return Err(ForwardError::EmbeddingBlocks {
                expected,
                actual: tensor.block_count(),
            });
        }
        Ok(Embedding {
            blocks: tensor.blocks,
            dim,
            vocab,
            blocks_per_row,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Byte offset where row `id` begins.
    ///
    /// Derived from the token id and the tensor layout rather than assumed: a
    /// row is `blocks_per_row` blocks of `BLOCK_BYTES`, and rows are contiguous
    /// in id order.
    pub fn row_offset(&self, id: u32) -> Option<usize> {
        if id as usize >= self.vocab {
            return None;
        }
        Some(id as usize * self.blocks_per_row * BLOCK_BYTES)
    }

    /// Writes the embedding for `id` into `out`, which must be `dim` long.
    pub fn lookup(&self, id: u32, out: &mut [f32]) -> Result<(), ForwardError> {
        if out.len() != self.dim {
            return Err(ForwardError::OutputLen {
                expected: self.dim,
                actual: out.len(),
            });
        }
        if id as usize >= self.vocab {
            return Err(ForwardError::TokenOutOfRange {
                id,
                vocab: self.vocab,
            });
        }

        let first = id as usize * self.blocks_per_row;
        for b in 0..self.blocks_per_row {
            let at = (first + b) * BLOCK_BYTES;
            let block: &[u8; BLOCK_BYTES] = self
                .blocks
                .get(at..at + BLOCK_BYTES)
                .and_then(|s| s.try_into().ok())
                .ok_or(ForwardError::RowOutOfRange { id, offset: at })?;
            out[b * QK..(b + 1) * QK].copy_from_slice(&dequant_block(block));
        }
        Ok(())
    }

    /// Looks up a sequence of ids, returning `ids.len() * dim` values with each
    /// token's row contiguous, matching the oracle's `{dim, n_tokens}` layout.
    pub fn lookup_sequence(&self, ids: &[u32]) -> Result<Vec<f32>, ForwardError> {
        let mut out = vec![0.0f32; ids.len() * self.dim];
        for (t, &id) in ids.iter().enumerate() {
            let (start, end) = (t * self.dim, (t + 1) * self.dim);
            self.lookup(id, &mut out[start..end])?;
        }
        Ok(out)
    }
}
