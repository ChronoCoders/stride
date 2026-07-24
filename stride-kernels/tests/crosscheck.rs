//! The bit-identity gate: AVX2 GEMV against the scalar reference.
//!
//! Every comparison is `to_bits()`, never an epsilon. On a mismatch this fails
//! and names the first differing index, both bit patterns, `m`, `k`, and the
//! seed. If AVX2 is absent at runtime the whole file is skipped with a warning
//! rather than passing vacuously.

mod common;

use common::{
    Rng, SEED, assert_bit_identical, assert_finite, pack_block, random_weights, random_x,
    uniform_weights,
};
use stride::q4_0::QK;
use stride::simd::{self, reduce_lanes_avx2};
use stride::{GemvError, LANES, reduce_lanes, scalar};

/// Runs both kernels and compares. Returns `false` when AVX2 is unavailable so
/// a caller can note the skip; panics on any bit mismatch.
#[must_use]
fn cross(w: &[u8], x: &[f32], m: usize, k: usize) -> bool {
    let mut want = vec![0.0f32; m];
    match scalar::gemv(w, x, &mut want, m, k) {
        Ok(()) => {}
        Err(e) => panic!("scalar gemv rejected a valid m={m} k={k} call: {e}"),
    }

    let mut got = vec![0.0f32; m];
    match simd::gemv(w, x, &mut got, m, k) {
        Ok(()) => {}
        Err(GemvError::Unsupported { .. }) => return false,
        Err(e) => panic!("simd gemv rejected a valid m={m} k={k} call: {e}"),
    }

    assert_bit_identical(&got, &want, m, k);
    true
}

fn skipped() {
    eprintln!("WARNING: AVX2 not detected, cross-check skipped; this is not a pass");
}

#[test]
fn matches_scalar_on_the_unit_one_edge_cases() {
    if !simd::available() {
        return skipped();
    }
    let full: [u8; QK] = std::array::from_fn(|i| (i % 16) as u8);

    // zero scale
    let w = uniform_weights(2, QK, 0x0000, &full);
    assert!(cross(&w, &[1.5; QK], 2, QK));
    // all-zero nibbles
    let w = uniform_weights(1, QK, 0x3c00, &[0; QK]);
    assert!(cross(&w, &[1.0; QK], 1, QK));
    // all-15 nibbles
    let w = uniform_weights(1, QK, 0x3c00, &[15; QK]);
    assert!(cross(&w, &[1.0; QK], 1, QK));
    // single block, single row
    let w = uniform_weights(1, QK, 0x3800, &full);
    assert!(cross(&w, &[0.5; QK], 1, QK));
    // tail quants past k-1 must be ignored identically
    let tail: [u8; QK] = std::array::from_fn(|i| if i < 8 { 12 } else { 0 });
    let w = uniform_weights(1, 8, 0x3c00, &tail);
    assert!(cross(&w, &[1.0; 8], 1, 8));
}

#[test]
fn matches_scalar_across_the_k_sweep() {
    if !simd::available() {
        return skipped();
    }
    let mut rng = Rng::new();
    // K=1 and the 4095 endpoint from unit 1, plus values straddling the 32-weight
    // block boundary and the 8-lane boundary.
    for k in [1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 4095] {
        let m = 3;
        let w = random_weights(&mut rng, m, k);
        let x = random_x(&mut rng, k);
        assert!(cross(&w, &x, m, k), "unexpected skip at k={k}");
    }
}

#[test]
fn matches_scalar_for_single_row_large_k() {
    if !simd::available() {
        return skipped();
    }
    let mut rng = Rng::new();
    for k in [4096usize, 14336, 16384] {
        let w = random_weights(&mut rng, 1, k);
        let x = random_x(&mut rng, k);
        assert!(cross(&w, &x, 1, k), "unexpected skip at k={k}");
    }
}

#[test]
fn matches_scalar_on_random_shapes() {
    if !simd::available() {
        return skipped();
    }
    println!("seed = {SEED:#018x}");
    let mut rng = Rng::new();
    for (m, k) in [(1, 32), (1, 33), (2, 64), (5, 96), (17, 128), (64, 291), (128, 4096)] {
        let w = random_weights(&mut rng, m, k);
        let x = random_x(&mut rng, k);
        assert!(cross(&w, &x, m, k), "unexpected skip at m={m} k={k}");
    }
}

#[test]
fn matches_scalar_on_the_llama_shapes() {
    if !simd::available() {
        return skipped();
    }
    let mut rng = Rng::new();
    // ffn_up, attn_qo, attn_kv rows against a common K, at reduced M so the test
    // stays quick while still crossing many blocks per row.
    for (m, k) in [(112, 4096), (64, 4096), (16, 4096)] {
        let w = random_weights(&mut rng, m, k);
        let x = random_x(&mut rng, k);
        assert!(cross(&w, &x, m, k), "unexpected skip at m={m} k={k}");
    }
}

#[test]
fn random_inputs_stay_finite() {
    let mut rng = Rng::new();
    for _ in 0..50_000 {
        assert_finite(rng.modest_f16());
    }
}

#[test]
fn simd_reduction_matches_scalar_reduction() {
    if !simd::available() {
        return skipped();
    }
    let mut rng = Rng::new();
    for _ in 0..50_000 {
        let acc: [f32; LANES] =
            std::array::from_fn(|_| rng.unit_f32() * 2f32.powi(rng.next() as i32 % 30 - 15));
        let want = reduce_lanes(acc);
        match reduce_lanes_avx2(acc) {
            Ok(got) => assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "lanes {acc:?} seed={SEED:#018x}"
            ),
            Err(_) => return skipped(),
        }
    }
}

#[test]
fn absent_feature_is_a_named_error_not_a_silent_fallback() {
    // Only meaningful where AVX2 is missing; where present, the call succeeds
    // and there is nothing to assert about the error path.
    if simd::available() {
        return;
    }
    let w = uniform_weights(1, QK, 0x3c00, &[8; QK]);
    let mut y = [0.0f32; 1];
    assert_eq!(
        simd::gemv(&w, &[1.0; QK], &mut y, 1, QK),
        Err(GemvError::Unsupported { feature: "avx2" })
    );
}

#[test]
fn simd_rejects_bad_dimensions_like_scalar() {
    let w = pack_block(0x3c00, &[8; QK]);
    let mut y = [0.0f32; 1];
    assert_eq!(
        simd::gemv(&[], &[], &mut y, 0, QK),
        Err(GemvError::ZeroDim { m: 0, k: QK })
    );
    assert_eq!(
        simd::gemv(&w[..17], &[1.0; QK], &mut y, 1, QK),
        Err(GemvError::WeightLen {
            expected: 18,
            actual: 17
        })
    );
}
