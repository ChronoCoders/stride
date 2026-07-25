//! A fused-multiply-add q4_0 GEMV, built only to be measured.
//!
//! This kernel is **not bit-identical** to the scalar reference and is not part
//! of the correctness story. `_mm256_fmadd_ps` rounds the multiply and the add
//! together, once, where the reference and [`crate::simd`] round them
//! separately, twice. It exists so the throughput cost of that separation can
//! be measured rather than estimated.
//!
//! Nothing dispatches to it. [`crate::scalar::gemv`] and [`crate::simd::gemv`]
//! are the only kernels the library selects; this one is reached solely by a
//! benchmark that names it. It must never be wired into a correctness path.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::q4_0::{BLOCK_BYTES, QK, dequant_block, f16_to_f32};
use crate::{GemvError, LANES, validate};

#[cfg(target_arch = "x86_64")]
const GROUP: usize = LANES;

#[cfg(target_arch = "x86_64")]
const GROUPS: [(usize, bool, usize); 4] = [
    (0, false, 0),
    (GROUP, false, GROUP),
    (0, true, 2 * GROUP),
    (GROUP, true, 3 * GROUP),
];

/// Computes `y = W * x` on AVX2 + FMA. Numerically close to the scalar
/// reference but deliberately not bit-identical.
///
/// Returns [`GemvError::Unsupported`] when AVX2 or FMA is absent at runtime.
pub fn gemv_fma(w: &[u8], x: &[f32], y: &mut [f32], m: usize, k: usize) -> Result<(), GemvError> {
    let row_bytes = validate(w, x, y, m, k)?.row_bytes;

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: dispatch is gated on runtime AVX2 and FMA detection, the
            // preconditions of the target features enabled below. `validate`
            // confirmed the buffer lengths the kernel relies on.
            unsafe { gemv_fma_avx2(w, x, y, k, row_bytes) };
            return Ok(());
        }
    }
    Err(GemvError::Unsupported { feature: "avx2+fma" })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn gemv_fma_avx2(w: &[u8], x: &[f32], y: &mut [f32], k: usize, row_bytes: usize) {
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
            // SAFETY: FMA/AVX2 enabled; `lanes` holds 8 floats, matching the store.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };

            let base = full_blocks * QK;
            let block = row_ptr.wrapping_add(full_blocks * BLOCK_BYTES);
            // SAFETY: the tail is block index `full_blocks < blocks`, so its 18
            // bytes lie within the row `validate` sized.
            let tail = unsafe { &*(block as *const [u8; BLOCK_BYTES]) };
            let weights = dequant_block(tail);
            // Plain multiply-add here; the tail is not where throughput is won
            // and this keeps the epilogue close to the reference.
            for j in 0..rem {
                lanes[j % LANES] += weights[j] * x[base + j];
            }
            // SAFETY: FMA/AVX2 enabled; `lanes` is 8 floats.
            acc = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
        }

        *out = reduce256(acc);
    }
}

#[cfg(target_arch = "x86_64")]
fn block_scale(block: *const u8) -> f32 {
    // SAFETY: `block` addresses a full 18-byte block, so bytes 0 and 1 are
    // readable.
    let (lo, hi) = unsafe { (*block, *block.add(1)) };
    f16_to_f32(u16::from_le_bytes([lo, hi]))
}

/// Accumulates eight consecutive weights with a fused multiply-add.
///
/// The dequantized weight is `(q - 8) as f32 * scale`; the fused step folds
/// `weight * x + acc` into one rounded operation, which is the whole point of
/// this kernel and the reason it diverges from the bit-identical one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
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
    _mm256_fmadd_ps(dequant, xv, acc)
}

/// Horizontal sum in the same tree the bit-identical kernel uses. Register-only,
/// safe under the target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn reduce256(acc: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let b = _mm_add_ps(lo, hi);
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    let y = _mm_add_ss(c, _mm_shuffle_ps(c, c, 1));
    _mm_cvtss_f32(y)
}

/// Whether the running CPU offers this kernel's required features.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
