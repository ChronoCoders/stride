//! Q6_K dequantisation, checked against llama.cpp's own expansion of the real
//! unembedding.
//!
//! The reference values come from gguf-py: a separate implementation of the
//! format, in another language, written by someone else, applied to the same
//! tensor in the same file. Checking a dequant against a slow expansion of my
//! own would only establish that two transcriptions of my reading of the
//! layout agree, and that reading is the thing in doubt. A weight's six bits
//! are split across a nibble array and a bit-pair array, and every wrong way of
//! recombining them still produces values of a plausible magnitude.
//!
//! The comparison is bit equality, not a tolerance. Both sides decode the same
//! bytes and neither accumulates, so a difference is a layout or scale defect
//! rather than rounding.

#[path = "data/q6k_reference.rs"]
mod q6k_reference;

use std::path::Path;

use q6k_reference::{BLOCK_COUNT, BLOCKS, DIMS, TENSOR};
use stride::q6_k::{self, BLOCK_BYTES, QK_K, dequant_block};
use stride_gguf::{Gguf, GgufError};

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks Q6_K expansion against llama.cpp's own expansion of a real\n\
             tensor and is mandatory: its absence is a failure, never a skip, because a\n\
             run that quietly omits it looks identical to one that passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

#[test]
fn q6_k_blocks_match_the_llama_cpp_expansion_of_the_real_tensor() {
    let g = gguf();
    let t = g.q6_k(TENSOR).expect("output.weight as Q6_K");

    // Reversing these leaves the product unchanged, so no size check catches
    // it. The generator recorded ggml order and this pins the reader to it.
    assert_eq!(t.dims[..], DIMS[..], "dims, fastest-varying first");
    assert_eq!(
        t.blocks.len(),
        BLOCK_COUNT * BLOCK_BYTES,
        "tensor byte length"
    );

    let mut nonzero = 0usize;
    for (index, want) in BLOCKS {
        assert_eq!(want.len(), QK_K, "reference block {index} is not 256 wide");
        let start = index * BLOCK_BYTES;
        let mut block = [0u8; BLOCK_BYTES];
        block.copy_from_slice(&t.blocks[start..start + BLOCK_BYTES]);

        let mut got = [0.0f32; QK_K];
        dequant_block(&block, &mut got);

        for (i, (g, w)) in got.iter().zip(*want).enumerate() {
            assert_eq!(
                g.to_bits(),
                *w,
                "block {index} value {i}: got {g:e}, want {:e}",
                f32::from_bits(*w)
            );
            if *w != 0 {
                nonzero += 1;
            }
        }
    }

    // A dequant that returned zeros would match a reference of zeros. It does
    // not, and this says so rather than leaving the pass ambiguous.
    assert!(
        nonzero > BLOCKS.len() * QK_K / 2,
        "only {nonzero} non-zero reference values; the comparison would be near vacuous"
    );
}

#[test]
fn the_row_expansion_agrees_with_the_block_expansion() {
    let g = gguf();
    let t = g.q6_k(TENSOR).expect("output.weight as Q6_K");
    let hidden = t.dims[0] as usize;
    let blocks_per_row = hidden / QK_K;

    // One whole row, expanded as a row and then block by block. These share
    // dequant_block, so what this pins is the striding between blocks, which
    // is the part a row expansion can get wrong on its own.
    let bytes = &t.blocks[..blocks_per_row * BLOCK_BYTES];
    let mut row = vec![0.0f32; hidden];
    q6_k::dequant_row(bytes, &mut row).expect("row expansion");

    for b in 0..blocks_per_row {
        let mut block = [0u8; BLOCK_BYTES];
        block.copy_from_slice(&bytes[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES]);
        let mut want = [0.0f32; QK_K];
        dequant_block(&block, &mut want);
        assert_eq!(
            &row[b * QK_K..(b + 1) * QK_K],
            &want[..],
            "row expansion differs at block {b}"
        );
    }
}

#[test]
fn a_ragged_or_short_buffer_is_rejected_rather_than_truncated() {
    let mut out = vec![0.0f32; QK_K];
    assert_eq!(
        q6_k::dequant_row(&[0u8; BLOCK_BYTES + 1], &mut out),
        Err(q6_k::Q6KError::RaggedBlocks {
            bytes: BLOCK_BYTES + 1
        })
    );
    let mut short = vec![0.0f32; QK_K - 1];
    assert_eq!(
        q6_k::dequant_row(&[0u8; BLOCK_BYTES], &mut short),
        Err(q6_k::Q6KError::OutputLen {
            expected: QK_K,
            actual: QK_K - 1
        })
    );
}

#[test]
fn the_two_quantised_types_are_not_interchangeable() {
    // The reader must not hand a Q6_K tensor to the q4_0 path or the reverse.
    // Both would produce a full buffer of plausible numbers.
    let g = gguf();
    match g.q4_0(TENSOR) {
        Err(GgufError::TensorType { ggml_type, .. }) => assert_eq!(ggml_type, 14),
        Err(e) => panic!("output.weight rejected for the wrong reason: {e}"),
        Ok(_) => panic!("output.weight accepted as q4_0"),
    }
    match g.q6_k("blk.0.attn_q.weight") {
        Err(GgufError::TensorType { ggml_type, .. }) => assert_eq!(ggml_type, 2),
        Err(e) => panic!("a q4_0 tensor rejected for the wrong reason: {e}"),
        Ok(_) => panic!("a q4_0 tensor accepted as Q6_K"),
    }
}
