//! AVX2 q4_0 GEMV. Bit-identical to [`crate::scalar::gemv`] by construction.
//!
//! The only module in the workspace permitted `unsafe`. Every block here is a
//! memory access whose bounds `validate` established, or the dispatch across
//! the AVX2 feature boundary after `gemv` confirmed the feature at runtime.
//! The register-only intrinsics are safe under `target_feature` and are not
//! wrapped.
//!
//! Each `__m256` lane `l` holds the running sum for weight indices `l`, `l+8`,
//! `l+16`, ... exactly the scalar reference's lane `l`. Per-lane float ops are
//! deterministic and this kernel uses neither FMA nor F16C, so lane `l` here
//! performs the same multiplies and adds in the same order as the reference,
//! and the horizontal reduction is the same tree. Nothing rounds differently.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::q4_0::{BLOCK_BYTES, QK, dequant_block, f16_to_f32};
use crate::{GemvError, LANES, validate};

/// Weights consumed per AVX2 group: one `__m256` of lanes.
#[cfg(target_arch = "x86_64")]
const GROUP: usize = LANES;

/// The four groups of a full block, as `(packed byte offset, high nibble, x
/// offset within the block)`. Low nibbles of the 16 packed bytes carry weights
/// 0..16, high nibbles carry 16..32, so eight consecutive weights come from
/// eight consecutive bytes on one nibble.
#[cfg(target_arch = "x86_64")]
const GROUPS: [(usize, bool, usize); 4] = [
    (0, false, 0),
    (GROUP, false, GROUP),
    (0, true, 2 * GROUP),
    (GROUP, true, 3 * GROUP),
];

/// Computes `y = W * x` on AVX2, bit-identical to the scalar reference.
///
/// Returns [`GemvError::Unsupported`] when AVX2 is not detected at runtime.
/// It never dispatches to another kernel in that case.
pub fn gemv(w: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) -> Result<(), GemvError> {
    let row_bytes = validate(w, x, y, m, k)?.row_bytes;

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: dispatch is gated on runtime AVX2 detection, the sole
            // precondition of the target feature. `validate` confirmed the
            // lengths `gemv_avx2` relies on: `w` is `m * row_bytes`, `x` is
            // `k`, `y` is `m`.
            unsafe { gemv_avx2(w, x, y, k, row_bytes) };
            return Ok(());
        }
    }
    Err(GemvError::Unsupported { feature: "avx2" })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn gemv_avx2(w: &[u8], x: &[f32], y: &mut [f32], k: usize, row_bytes: usize) {
    let full_blocks = k / QK;
    let rem = k % QK;
    let xp = x.as_ptr();

    for (row, out) in y.iter_mut().enumerate() {
        let row_ptr = w[row * row_bytes..].as_ptr();
        let mut acc = _mm256_setzero_ps();

        for b in 0..full_blocks {
            let block = row_ptr.wrapping_add(b * BLOCK_BYTES);
            let base = b * QK;
            let scale = _mm256_set1_ps(block_scale(block));
            for &(byte_off, high, x_off) in &GROUPS {
                let packed = block.wrapping_add(BLOCK_BYTES - 16 + byte_off);
                acc = accumulate_group(acc, packed, high, scale, xp.wrapping_add(base + x_off));
            }
        }

        if rem > 0 {
            let mut lanes = [0.0f32; LANES];
            // SAFETY: AVX2 enabled; `lanes` holds 8 floats, matching the store.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };

            let base = full_blocks * QK;
            let block = row_ptr.wrapping_add(full_blocks * BLOCK_BYTES);
            // SAFETY: the tail is block index `full_blocks < blocks`, so its 18
            // bytes lie within the row `validate` sized.
            let tail = unsafe { &*(block as *const [u8; BLOCK_BYTES]) };
            let weights = dequant_block(tail);
            for j in 0..rem {
                lanes[j % LANES] += weights[j] * x[base + j];
            }
            // SAFETY: AVX2 enabled; `lanes` is 8 floats.
            acc = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        }

        *out = reduce256(acc);
    }
}

/// Reads the 2-byte f16 scale at a block's head and decodes it in software,
/// the routine the scalar kernel also uses.
#[cfg(target_arch = "x86_64")]
fn block_scale(block: *const u8) -> f32 {
    // SAFETY: `block` addresses a full 18-byte block, so bytes 0 and 1 are
    // readable.
    let (lo, hi) = unsafe { (*block, *block.add(1)) };
    f16_to_f32(u16::from_le_bytes([lo, hi]))
}

/// Accumulates one group of eight consecutive weights into `acc`.
///
/// Reproduces the scalar per-weight expression `((q - 8) as f32 * scale) *
/// x[k]`: nibble minus eight, converted to float, multiplied by the broadcast
/// scale, then multiplied by `x`, then added. Two multiplies, no fused
/// multiply-add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn accumulate_group(acc: __m256, packed: *const u8, high: bool, scale: __m256, x: *const f32) -> __m256 {
    // SAFETY: `packed` addresses 8 readable bytes, a within-block nibble group
    // sized by the caller.
    let bytes = unsafe { _mm_loadl_epi64(packed as *const __m128i) };
    let mask = _mm_set1_epi8(0x0f);
    let nibbles = if high {
        _mm_and_si128(_mm_srli_epi16(bytes, 4), mask)
    } else {
        _mm_and_si128(bytes, mask)
    };
    let quant = _mm256_cvtepu8_epi32(nibbles);
    let signed = _mm256_sub_epi32(quant, _mm256_set1_epi32(8));
    let dequant = _mm256_mul_ps(_mm256_cvtepi32_ps(signed), scale);
    // SAFETY: `x` addresses 8 readable floats, bounds checked by the caller.
    let xv = unsafe { _mm256_loadu_ps(x) };
    let prod = _mm256_mul_ps(dequant, xv);
    _mm256_add_ps(acc, prod)
}

/// Horizontal sum of the eight lanes in the fixed reduction tree.
///
/// Adds the two 128-bit halves to form `b0..b3`, folds to `c0, c1`, then
/// `c0 + c1`, matching [`crate::reduce_lanes`] operand for operand. All
/// operations are register-only and safe under the target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn reduce256(acc: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let b = _mm_add_ps(lo, hi);
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    let y = _mm_add_ss(c, _mm_shuffle_ps(c, c, 1));
    _mm_cvtss_f32(y)
}

/// Exposes the reduction to tests so its tree can be checked against the
/// scalar one directly, not only through a full GEMV.
#[cfg(target_arch = "x86_64")]
pub fn reduce_lanes_avx2(acc: [f32; LANES]) -> Result<f32, GemvError> {
    if !is_x86_feature_detected!("avx2") {
        return Err(GemvError::Unsupported { feature: "avx2" });
    }
    // SAFETY: AVX2 was just detected, so the target-feature call is sound; the
    // load reads the 8-float array.
    Ok(unsafe {
        let v = _mm256_loadu_ps(acc.as_ptr());
        reduce256(v)
    })
}

/// Whether the running CPU offers the kernel's required feature.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
