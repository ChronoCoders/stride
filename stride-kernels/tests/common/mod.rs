//! Shared test generators. The scalar tests and the SIMD cross-check draw
//! their random inputs from here, so both exercise the identical finite
//! corpus SPEC.md requires.
//!
//! Each test binary that includes this module uses a different subset, so
//! items unused by one are not dead across the crate.
#![allow(dead_code)]

use stride::q4_0::{BLOCK_BYTES, QK, f16_to_f32};

/// Fixed seed, printed with any failure so a run reproduces from its output.
pub const SEED: u64 = 0x5729_3f1b_a4c6_d801;

pub struct Rng(pub u64);

impl Rng {
    pub fn new() -> Self {
        Rng(SEED)
    }

    pub fn next(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }

    /// Any f16 bit pattern except infinity and NaN.
    pub fn finite_f16(&mut self) -> u16 {
        let bits = self.next() as u16;
        if bits & 0x7c00 == 0x7c00 {
            bits & !0x0400
        } else {
            bits
        }
    }

    /// An f16 with magnitude at or below 2, so GEMV sums stay clear of overflow
    /// and a mismatch means a real disagreement rather than a saturated one.
    pub fn modest_f16(&mut self) -> u16 {
        let bits = self.next();
        let exp = 1 + (bits >> 20) as u32 % 15;
        ((bits as u16) & 0x83ff) | (exp as u16) << 10
    }

    pub fn unit_f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    pub fn nibbles(&mut self) -> [u8; QK] {
        let mut out = [0u8; QK];
        for n in out.iter_mut() {
            *n = (self.next() & 0x0f) as u8;
        }
        out
    }
}

/// Packs a scale and 32 nibbles into a block, ggml order: byte `2 + i` holds
/// weight `i` low and weight `i + 16` high.
pub fn pack_block(scale_bits: u16, nibbles: &[u8; QK]) -> [u8; BLOCK_BYTES] {
    let mut block = [0u8; BLOCK_BYTES];
    block[0..2].copy_from_slice(&scale_bits.to_le_bytes());
    for i in 0..QK / 2 {
        block[2 + i] = (nibbles[i] & 0x0f) | (nibbles[i + QK / 2] & 0x0f) << 4;
    }
    block
}

/// One block repeated across every row, for the hand-picked cases.
pub fn uniform_weights(m: usize, k: usize, scale_bits: u16, nibbles: &[u8; QK]) -> Vec<u8> {
    pack_block(scale_bits, nibbles).repeat(m * k.div_ceil(QK))
}

/// `m * ceil(k/32)` random blocks with modest finite scales.
pub fn random_weights(rng: &mut Rng, m: usize, k: usize) -> Vec<u8> {
    (0..m * k.div_ceil(QK))
        .flat_map(|_| {
            let scale = rng.modest_f16();
            pack_block(scale, &rng.nibbles())
        })
        .collect()
}

pub fn random_x(rng: &mut Rng, k: usize) -> Vec<f32> {
    (0..k).map(|_| rng.unit_f32()).collect()
}

/// Asserts the two outputs are equal bit for bit, naming the first difference.
pub fn assert_bit_identical(a: &[f32], b: &[f32], m: usize, k: usize) {
    assert_eq!(a.len(), b.len(), "length mismatch m={m} k={k}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "m={m} k={k} first diff at index {i}: {:#010x} ({x:e}) vs {:#010x} ({y:e}), seed={SEED:#018x}",
            x.to_bits(),
            y.to_bits()
        );
    }
}

/// Confirms `f16_to_f32` never yields a non-finite value for a generator that
/// promises finite scales.
pub fn assert_finite(bits: u16) {
    assert!(
        f16_to_f32(bits).is_finite(),
        "generator emitted non-finite f16 {bits:#06x}"
    );
}
