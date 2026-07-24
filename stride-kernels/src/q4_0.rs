//! The q4_0 block format: an f16 scale followed by 32 packed 4-bit quants.

/// Weights per block.
pub const QK: usize = 32;

/// Bytes per block: a 2-byte scale followed by 16 bytes of packed nibbles.
pub const BLOCK_BYTES: usize = 18;

/// Converts IEEE 754 binary16 bits to `f32`, exactly, for every input
/// including subnormals, infinities and NaN.
///
/// Done in software rather than through `f16c` so that both kernels decode
/// scales through one code path. See SPEC.md on determinism.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = (bits >> 10) as u32 & 0x1f;
    let mant = bits as u32 & 0x03ff;

    match exp {
        0 if mant == 0 => f32::from_bits(sign),
        // Subnormal: value is mant * 2^-24, renormalized around the highest
        // set bit so the f32 form carries an implicit leading one.
        0 => {
            let high = 31 - mant.leading_zeros();
            f32::from_bits(sign | ((high + 103) << 23) | ((mant - (1 << high)) << (23 - high)))
        }
        // Infinity or NaN. Shifting the payload left by 13 puts the f16 quiet
        // bit on the f32 quiet bit, so quiet stays quiet.
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// Expands one block to its 32 weights.
///
/// ggml nibble order: byte `2 + i` holds weight `i` low and weight `i + 16`
/// high.
pub fn dequant_block(block: &[u8; BLOCK_BYTES]) -> [f32; QK] {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0; QK];
    for i in 0..QK / 2 {
        let packed = block[2 + i];
        out[i] = ((packed & 0x0f) as i32 - 8) as f32 * scale;
        out[i + QK / 2] = ((packed >> 4) as i32 - 8) as f32 * scale;
    }
    out
}
