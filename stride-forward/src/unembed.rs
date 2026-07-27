//! The unembedding: Q6_K weights to vocabulary-width logits.
//!
//! This is the only weight in the file that is neither q4_0 nor f32, so it is
//! the only projection that does not go through the q4_0 kernel. The path is
//! separate on purpose: expand a row of super-blocks to f32, then take an
//! exact f32 dot, which is the same arithmetic every other stage here uses.
//!
//! Orientation is the trap. The tensor is `{4096, 128256}` and a transposed
//! read produces a full buffer of plausible numbers with no shape error to
//! catch it, so both widths are taken from the stored dims rather than from
//! the caller, and the caller's expectation is checked against them.

use stride::q6_k::{self, BLOCK_BYTES, QK_K};
use stride_gguf::Q6KTensor;

use crate::ForwardError;

/// The output projection, bound to a tensor whose dims have been checked.
pub struct Unembedding<'a> {
    tensor: Q6KTensor<'a>,
    hidden: usize,
    vocab: usize,
    row_bytes: usize,
}

impl<'a> Unembedding<'a> {
    /// Binds the tensor, taking both widths from the stored dims.
    ///
    /// ggml stores the fastest-varying dimension first, so `dims[0]` is the
    /// width each output row reduces over and `dims[1]` is the number of
    /// output rows. Reading them the other way round leaves the element count
    /// unchanged, which is why the check is on the dims and not on a length.
    pub fn new(tensor: Q6KTensor<'a>) -> Result<Self, ForwardError> {
        let [hidden, vocab] = tensor.dims[..] else {
            return Err(ForwardError::ProjectionRank {
                rank: tensor.dims.len(),
            });
        };
        let (hidden, vocab) = (hidden as usize, vocab as usize);
        if hidden == 0 || !hidden.is_multiple_of(QK_K) {
            return Err(ForwardError::UnembeddingWidth { hidden });
        }
        let row_bytes = (hidden / QK_K) * BLOCK_BYTES;
        let expected = vocab
            .checked_mul(row_bytes)
            .ok_or(ForwardError::UnembeddingWidth { hidden })?;
        if tensor.blocks.len() != expected {
            return Err(ForwardError::UnembeddingBytes {
                expected,
                actual: tensor.blocks.len(),
            });
        }
        Ok(Unembedding {
            tensor,
            hidden,
            vocab,
            row_bytes,
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Projects `rows` rows of `hidden` to `rows` rows of `vocab`.
    ///
    /// Each weight row is expanded once and reused across every input row, so
    /// the 431 MB of super-blocks are read once per call rather than once per
    /// token. Accumulation is sequential f32, matching the exact path the rest
    /// of the forward pass takes.
    pub fn project_rows(&self, x: &[f32], out: &mut [f32]) -> Result<(), ForwardError> {
        let mut row = vec![0.0f32; self.hidden];
        self.project_rows_into(x, &mut row, out)
    }

    /// `project_rows` with a caller-owned row buffer, for the generation path
    /// where no allocation is permitted.
    pub fn project_rows_into(
        &self,
        x: &[f32],
        w: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        if w.len() != self.hidden {
            return Err(ForwardError::OutputLen {
                expected: self.hidden,
                actual: w.len(),
            });
        }
        if !x.len().is_multiple_of(self.hidden) {
            return Err(ForwardError::RaggedRows {
                len: x.len(),
                dim: self.hidden,
            });
        }
        let rows = x.len() / self.hidden;
        if out.len() != rows * self.vocab {
            return Err(ForwardError::OutputLen {
                expected: rows * self.vocab,
                actual: out.len(),
            });
        }

        for v in 0..self.vocab {
            let start = v * self.row_bytes;
            let bytes = self
                .tensor
                .blocks
                .get(start..start + self.row_bytes)
                .ok_or(ForwardError::UnembeddingRange { row: v })?;
            q6_k::dequant_row(bytes, w).map_err(ForwardError::Q6K)?;

            for (r, xr) in x.chunks_exact(self.hidden).enumerate() {
                let mut acc = 0.0f32;
                for (a, b) in xr.iter().zip(&*w) {
                    acc += a * b;
                }
                out[r * self.vocab + v] = acc;
            }
        }
        Ok(())
    }
}
