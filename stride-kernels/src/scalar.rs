//! Scalar reference GEMV. Correctness only.

use crate::q4_0::{BLOCK_BYTES, QK, dequant_block};
use crate::{GemvError, LANES, reduce_lanes};

/// Computes `y = W * x`, where `W` is `m` rows of `k` q4_0 weights and `x`
/// and `y` are `f32`.
///
/// Rows are contiguous and each starts on a fresh block, so a row occupies
/// `k.div_ceil(32) * 18` bytes. When `k` is not a multiple of 32 the quants
/// past `k - 1` in the last block are neither read nor contributed.
pub fn gemv(w: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) -> Result<(), GemvError> {
    if m == 0 || k == 0 {
        return Err(GemvError::ZeroDim { m, k });
    }
    let blocks = k.div_ceil(QK);
    let row_bytes = blocks * BLOCK_BYTES;
    if w.len() != m * row_bytes {
        return Err(GemvError::WeightLen {
            expected: m * row_bytes,
            actual: w.len(),
        });
    }
    if x.len() != k {
        return Err(GemvError::InputLen {
            expected: k,
            actual: x.len(),
        });
    }
    if y.len() != m {
        return Err(GemvError::OutputLen {
            expected: m,
            actual: y.len(),
        });
    }

    for (row, out) in y.iter_mut().enumerate() {
        let start = row * row_bytes;
        // Exact multiple of BLOCK_BYTES by the length check above, so the
        // remainder as_chunks yields is empty.
        let (row_blocks, _) = w[start..start + row_bytes].as_chunks::<BLOCK_BYTES>();
        let mut acc = [0.0f32; LANES];
        for (b, block) in row_blocks.iter().enumerate() {
            let weights = dequant_block(block);
            let base = b * QK;
            for j in 0..QK.min(k - base) {
                acc[j % LANES] += weights[j] * x[base + j];
            }
        }
        *out = reduce_lanes(acc);
    }
    Ok(())
}
