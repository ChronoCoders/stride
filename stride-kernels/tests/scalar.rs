//! Scalar reference tests.
//!
//! The nibble unpacking and f16 decode under test are checked against
//! expansions written here independently: the block expansion indexes weights
//! the slow obvious way, and the f16 decode is built from arithmetic rather
//! than from bit assembly, so a bug in the bit twiddling cannot hide in both.

mod common;

use common::{Rng, SEED, pack_block, random_weights, random_x, uniform_weights};
use stride::GemvError;
use stride::LANES;
use stride::q4_0::{BLOCK_BYTES, QK, dequant_block, f16_to_f32};
use stride::reduce_lanes;
use stride::scalar::gemv;

fn f16_obvious(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0f32 } else { -1.0 };
    let exp = (bits >> 10) as i32 & 0x1f;
    let mant = (bits & 0x03ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 if mant == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn expand_block(block: &[u8]) -> Vec<f32> {
    let scale = f16_obvious(u16::from_le_bytes([block[0], block[1]]));
    (0..QK)
        .map(|w| {
            let packed = block[2 + w % (QK / 2)];
            let nibble = if w < QK / 2 { packed & 0x0f } else { packed >> 4 };
            (nibble as i32 - 8) as f32 * scale
        })
        .collect()
}

fn dense(w: &[u8], m: usize, k: usize) -> Vec<f32> {
    let blocks = k.div_ceil(QK);
    (0..m)
        .flat_map(|row| {
            let start = row * blocks * BLOCK_BYTES;
            (0..blocks)
                .flat_map(move |b| {
                    let at = start + b * BLOCK_BYTES;
                    expand_block(&w[at..at + BLOCK_BYTES])
                })
                .take(k)
        })
        .collect()
}

/// The reduction tree transcribed from SPEC.md rather than called from the
/// library, so that changing the library's tree fails here instead of moving
/// both sides of the comparison together.
fn reduce_spec(acc: [f32; LANES]) -> f32 {
    let b0 = acc[0] + acc[4];
    let b1 = acc[1] + acc[5];
    let b2 = acc[2] + acc[6];
    let b3 = acc[3] + acc[7];
    let c0 = b0 + b2;
    let c1 = b1 + b3;
    c0 + c1
}

/// GEMV over a dense f32 matrix, in the lane order SPEC.md fixes.
fn gemv_dense(dense: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    (0..m)
        .map(|row| {
            let mut acc = [0.0f32; LANES];
            for j in 0..k {
                acc[j % LANES] += dense[row * k + j] * x[j];
            }
            reduce_spec(acc)
        })
        .collect()
}

/// Runs the kernel against the independent expansion and compares bit
/// patterns. No epsilon.
fn check(w: &[u8], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m];
    match gemv(w, x, &mut y, m, k) {
        Ok(()) => {}
        Err(e) => panic!("gemv rejected a valid m={m} k={k} call: {e}"),
    }
    let want = gemv_dense(&dense(w, m, k), x, m, k);
    for (row, (got, want)) in y.iter().zip(&want).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "m={m} k={k} row={row} seed={SEED:#018x}: got {:#010x} ({got:e}), want {:#010x} ({want:e})",
            got.to_bits(),
            want.to_bits()
        );
    }
    y
}

#[test]
fn f16_decodes_known_patterns() {
    let cases = [
        (0x0000u16, 0.0f32),
        (0x8000, -0.0),
        (0x3c00, 1.0),
        (0xbc00, -1.0),
        // Written as exact ratios: largest subnormal, smallest subnormal and
        // smallest normal are where a decoder is most likely to be off.
        (0x3555, 1365.0 / 4096.0),
        (0x0001, 1.0 / 16_777_216.0),
        (0x03ff, 1023.0 / 16_777_216.0),
        (0x0400, 1.0 / 16_384.0),
        (0x7bff, 65504.0),
        (0xfbff, -65504.0),
    ];
    for (bits, want) in cases {
        assert_eq!(
            f16_to_f32(bits).to_bits(),
            want.to_bits(),
            "f16 {bits:#06x} decoded to {}",
            f16_to_f32(bits)
        );
    }
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!(f16_to_f32(0xfe00).is_nan());
}

#[test]
fn f16_matches_independent_decode_over_every_pattern() {
    for bits in 0..=u16::MAX {
        if bits & 0x7c00 == 0x7c00 {
            continue;
        }
        assert_eq!(
            f16_to_f32(bits).to_bits(),
            f16_obvious(bits).to_bits(),
            "f16 {bits:#06x}"
        );
    }
}

#[test]
fn random_scale_corpora_are_finite() {
    let mut rng = Rng(SEED);
    for _ in 0..200_000 {
        let bits = rng.finite_f16();
        assert!(
            f16_to_f32(bits).is_finite(),
            "finite_f16 emitted {bits:#06x}"
        );
        let bits = rng.modest_f16();
        let scale = f16_to_f32(bits);
        assert!(
            scale.is_finite() && scale.abs() <= 2.0,
            "modest_f16 emitted {bits:#06x} = {scale}"
        );
    }
}

#[test]
fn reduction_tree_matches_the_spec() {
    let mut rng = Rng(SEED);
    for _ in 0..50_000 {
        // Lanes span a wide exponent range, so a regrouped tree rounds
        // differently instead of coincidentally agreeing.
        let acc: [f32; LANES] =
            std::array::from_fn(|_| rng.unit_f32() * 2f32.powi(rng.next() as i32 % 30 - 15));
        assert_eq!(
            reduce_lanes(acc).to_bits(),
            reduce_spec(acc).to_bits(),
            "lanes {acc:?} seed={SEED:#018x}"
        );
    }
}

#[test]
fn dequant_matches_independent_expansion() {
    println!("seed = {SEED:#018x}");
    let mut rng = Rng(SEED);
    for _ in 0..20_000 {
        let scale = rng.finite_f16();
        let block = pack_block(scale, &rng.nibbles());
        let got = dequant_block(&block);
        let want = expand_block(&block);
        for (j, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "scale={scale:#06x} weight={j} seed={SEED:#018x}"
            );
        }
    }
}

#[test]
fn zero_scale_gives_zero_weights() {
    let nibbles: [u8; QK] = std::array::from_fn(|i| (i % 16) as u8);
    let block = pack_block(0x0000, &nibbles);
    for (j, w) in dequant_block(&block).iter().enumerate() {
        assert_eq!(*w, 0.0, "weight {j} of a zero-scale block was {w}");
    }
    let w = uniform_weights(2, QK, 0x0000, &nibbles);
    let x = vec![1.5f32; QK];
    assert_eq!(check(&w, &x, 2, QK), vec![0.0, 0.0]);
}

#[test]
fn all_zero_nibbles_give_minus_eight_scale() {
    let block = pack_block(0x3c00, &[0; QK]);
    assert_eq!(dequant_block(&block), [-8.0f32; QK]);

    let w = uniform_weights(1, QK, 0x3c00, &[0; QK]);
    let x = vec![1.0f32; QK];
    assert_eq!(check(&w, &x, 1, QK), vec![-256.0]);
}

#[test]
fn all_fifteen_nibbles_give_seven_scale() {
    let block = pack_block(0x3c00, &[15; QK]);
    assert_eq!(dequant_block(&block), [7.0f32; QK]);

    let w = uniform_weights(1, QK, 0x3c00, &[15; QK]);
    let x = vec![1.0f32; QK];
    assert_eq!(check(&w, &x, 1, QK), vec![224.0]);
}

#[test]
fn single_block_single_row() {
    let mut rng = Rng(SEED);
    let w = random_weights(&mut rng, 1, QK);
    assert_eq!(w.len(), BLOCK_BYTES);
    let x = random_x(&mut rng, QK);
    check(&w, &x, 1, QK);
}

#[test]
fn k_not_a_multiple_of_the_block() {
    let mut rng = Rng(SEED);
    for k in [1usize, 2, 7, 17, 31, 33, 63, 65, 100, 4095] {
        let m = 3;
        let w = random_weights(&mut rng, m, k);
        assert_eq!(w.len(), m * k.div_ceil(QK) * BLOCK_BYTES);
        let x = random_x(&mut rng, k);
        check(&w, &x, m, k);
    }
}

#[test]
fn tail_quants_do_not_contribute() {
    let nibbles: [u8; QK] = std::array::from_fn(|i| if i < 8 { 12 } else { 0 });
    let w = uniform_weights(1, 8, 0x3c00, &nibbles);
    let x = vec![1.0f32; 8];
    // Weights 8..32 are -8.0 and would drag the row negative if they were read.
    assert_eq!(check(&w, &x, 1, 8), vec![32.0]);
}

#[test]
fn single_row_wide_k() {
    let mut rng = Rng(SEED);
    let k = 4096;
    let w = random_weights(&mut rng, 1, k);
    let x = random_x(&mut rng, k);
    check(&w, &x, 1, k);
}

#[test]
fn random_shapes_match_the_expansion() {
    println!("seed = {SEED:#018x}");
    let mut rng = Rng(SEED);
    for (m, k) in [(1, 32), (1, 33), (2, 64), (5, 96), (17, 128), (64, 291)] {
        let w = random_weights(&mut rng, m, k);
        let x = random_x(&mut rng, k);
        check(&w, &x, m, k);
    }
}

#[test]
fn zero_dimensions_are_rejected() {
    let mut y = [0.0f32; 1];
    assert_eq!(
        gemv(&[], &[], &mut y, 0, 32),
        Err(GemvError::ZeroDim { m: 0, k: 32 })
    );
    assert_eq!(
        gemv(&[], &[], &mut y, 1, 0),
        Err(GemvError::ZeroDim { m: 1, k: 0 })
    );
}

#[test]
fn mismatched_buffers_are_rejected() {
    let w = uniform_weights(1, QK, 0x3c00, &[8; QK]);
    let x = [1.0f32; QK];
    let mut y = [0.0f32; 1];

    assert_eq!(
        gemv(&w[..BLOCK_BYTES - 1], &x, &mut y, 1, QK),
        Err(GemvError::WeightLen {
            expected: BLOCK_BYTES,
            actual: BLOCK_BYTES - 1
        })
    );
    assert_eq!(
        gemv(&w, &x[..QK - 1], &mut y, 1, QK),
        Err(GemvError::InputLen {
            expected: QK,
            actual: QK - 1
        })
    );
    let mut short = [0.0f32; 0];
    assert_eq!(
        gemv(&w, &x, &mut short, 1, QK),
        Err(GemvError::OutputLen {
            expected: 1,
            actual: 0
        })
    );
}
