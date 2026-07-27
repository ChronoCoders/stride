//! Q6_K dequantisation.
//!
//! A separate path from q4_0 by construction, not a widening of it. The q4_0
//! kernel reads 18-byte blocks of 32 weights and nothing else; this reads
//! 210-byte super-blocks of 256. Nothing here goes through `simd.rs`, and the
//! bit-identity gate on that kernel is untouched.
//!
//! Only the unembedding is Q6_K in this file. It runs once per token after 32
//! layers of q4_0 matmul, so a scalar dequant followed by an exact f32 dot
//! costs nothing worth optimising and keeps the same arithmetic the rest of
//! the pass uses.
//!
//! The layout, which is where this format goes wrong quietly: a super-block is
//! 128 bytes of low nibbles, 64 bytes holding four 2-bit fields each, 16 int8
//! sub-block scales, and one f16 super-block scale. A weight's 6 bits are
//! split across two of those arrays, so a transposed nibble or a misread bit
//! pair still produces values of a plausible magnitude.

use crate::q4_0::f16_to_f32;

/// Weights per super-block.
pub const QK_K: usize = 256;

/// Sub-blocks per super-block, each carrying its own int8 scale.
pub const SUB_BLOCKS: usize = QK_K / 16;

/// Bytes per super-block: 128 low nibbles, 64 packed bit-pairs, 16 scales, and
/// the f16 super-block scale.
pub const BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + SUB_BLOCKS + 2;

const QL: usize = 0;
const QH: usize = QK_K / 2;
const SC: usize = QH + QK_K / 4;
const D: usize = SC + SUB_BLOCKS;

/// Why a Q6_K expansion was rejected.
#[derive(Debug, PartialEq, Eq)]
pub enum Q6KError {
    /// The byte count is not a whole number of super-blocks.
    RaggedBlocks { bytes: usize },
    /// The destination does not hold exactly one f32 per weight.
    OutputLen { expected: usize, actual: usize },
}

impl core::fmt::Display for Q6KError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RaggedBlocks { bytes } => write!(
                f,
                "{bytes} bytes is not a whole number of {BLOCK_BYTES}-byte Q6_K blocks"
            ),
            Self::OutputLen { expected, actual } => {
                write!(f, "output must hold {expected} values, got {actual}")
            }
        }
    }
}

/// Expands one super-block into 256 f32.
///
/// Follows ggml's `dequantize_row_q6_K` in both the field extraction and the
/// multiply order. The order matters: the reference computes
/// `(d * scale) * q`, and folding it differently would change the last bit on
/// some values for no reason.
pub fn dequant_block(block: &[u8; BLOCK_BYTES], out: &mut [f32; QK_K]) {
    let d = f16_to_f32(u16::from_le_bytes([block[D], block[D + 1]]));

    // Two halves of 128 weights. Within a half, the four quarters are the two
    // nibble positions crossed with two of the four bit-pair positions, and
    // each quarter steps to a different pair of sub-block scales.
    for half in 0..2 {
        let (ql, qh, sc, y) = (QL + half * 64, QH + half * 32, SC + half * 8, half * 128);
        for l in 0..32 {
            let h = block[qh + l];
            let is = l / 16;
            let quarters = [
                (block[ql + l] & 0x0F) | ((h & 0x03) << 4),
                (block[ql + l + 32] & 0x0F) | (((h >> 2) & 0x03) << 4),
                (block[ql + l] >> 4) | (((h >> 4) & 0x03) << 4),
                (block[ql + l + 32] >> 4) | (((h >> 6) & 0x03) << 4),
            ];
            for (k, q) in quarters.iter().enumerate() {
                // Six bits are stored biased; the range is -32 to 31.
                let v = *q as i8 - 32;
                let scale = block[sc + is + 2 * k] as i8;
                out[y + l + 32 * k] = d * f32::from(scale) * f32::from(v);
            }
        }
    }
}

/// Expands a whole row of super-blocks.
pub fn dequant_row(blocks: &[u8], out: &mut [f32]) -> Result<(), Q6KError> {
    if !blocks.len().is_multiple_of(BLOCK_BYTES) {
        return Err(Q6KError::RaggedBlocks {
            bytes: blocks.len(),
        });
    }
    let n = blocks.len() / BLOCK_BYTES;
    if out.len() != n * QK_K {
        return Err(Q6KError::OutputLen {
            expected: n * QK_K,
            actual: out.len(),
        });
    }
    for (src, dst) in blocks
        .chunks_exact(BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let mut block = [0u8; BLOCK_BYTES];
        block.copy_from_slice(src);
        let mut values = [0.0f32; QK_K];
        dequant_block(&block, &mut values);
        dst.copy_from_slice(&values);
    }
    Ok(())
}
