//! The RMSNorm gate: agreement with the llama.cpp oracle within the tolerance
//! SPEC-FORWARD.md derives for this stage.
//!
//! SPEC derives the RMSNorm tolerance from the accumulation width: the sum of
//! squares runs over 4096 terms, so independent rounding grows as
//! `sqrt(4096) * eps = 64 * 5.96e-8 = 3.8e-6`, and the division by the norm
//! cancels most common-mode error. The ceiling is `1e-5` on
//! `max|a-b| / rms(oracle)`. It is a ceiling, not a target; the observed error
//! is asserted to sit below it and is reported either way.
//!
//! Every element of every compared tensor is checked. No sampling.

#[path = "data/norm_reference.rs"]
mod norm_reference;

use std::path::Path;

use norm_reference::{
    ATTN_NORM_0, DIM, FFN_INP_0, FFN_NORM_0, L_OUT_31, NORM_0, PROMPT, RESULT_NORM,
};
use stride_forward::rmsnorm::EPS_KEY;
use stride_forward::{Embedding, ForwardError, rms_norm, rms_norm_rows, rms_scale};
use stride_gguf::Gguf;

/// SPEC-FORWARD.md, RMSNorm row: sqrt(4096) * f32 eps, with headroom.
const TOLERANCE: f32 = 1e-5;

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks RMSNorm against a llama.cpp oracle dump and is mandatory:\n\
             its absence is a failure, never a skip, because a run that quietly omits it\n\
             looks identical to one that passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

/// Frozen rows are f32 bit patterns in hex, so the reference is exact.
fn rows(hex: &[&str]) -> Vec<f32> {
    let mut out = Vec::new();
    for row in hex {
        for w in row.split_whitespace() {
            let bits = u32::from_str_radix(w, 16).expect("hex word");
            out.push(f32::from_bits(bits));
        }
    }
    out
}

fn eps_of(g: &Gguf) -> f32 {
    g.meta_f32(EPS_KEY).expect("eps must be present in the gguf")
}

fn weight(g: &Gguf, name: &str) -> Vec<f32> {
    let (dims, values) = g.f32_tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(dims, vec![DIM as u64], "{name} shape");
    values
}

/// Compares elementwise and returns the observed error, failing with the first
/// disagreement rather than only a summary.
fn compare(tensor: &str, got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "{tensor}: length");
    let rms = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>()
        / want.len() as f64)
        .sqrt() as f32;
    assert!(rms > 0.0, "{tensor}: oracle tensor is all zero");

    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{tensor}: element {i} is not finite: {g}");
        let abs = (g - w).abs();
        if abs > worst {
            worst = abs;
            worst_at = i;
        }
    }
    let rel = worst / rms;
    // SPEC requires the observed error be recorded on every comparison, not
    // only checked against the ceiling.
    eprintln!("{tensor}: observed relative error {rel:e}, permitted {TOLERANCE:e}");
    assert!(
        rel <= TOLERANCE,
        "{tensor} exceeds tolerance\n  prompt: {PROMPT:?}\n  first worst index: {worst_at}\n  \
         got:  {:e}\n  want: {:e}\n  absolute error: {:e}\n  relative error: {rel:e}\n  \
         permitted: {TOLERANCE:e}",
        got[worst_at],
        want[worst_at],
        worst
    );
    rel
}

fn embedding_rows(g: &Gguf) -> Vec<f32> {
    let tensor = g.q4_0("token_embd.weight").expect("token_embd.weight");
    let embed = Embedding::new(&tensor).expect("embedding");
    embed
        .lookup_sequence(&[128000, 9906])
        .expect("lookup the prompt")
}

#[test]
fn normalisation_alone_matches_the_oracle() {
    // NORM_0 is the RMS_NORM output before any weight, so the weight is all
    // ones here. This isolates the normalisation from the weight application.
    let g = gguf();
    let x = embedding_rows(&g);
    let ones = vec![1.0f32; DIM];
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &ones, eps_of(&g), DIM, &mut out).expect("norm");
    let rel = compare("norm-0", &out, &rows(NORM_0));
    assert!(rel < TOLERANCE, "observed {rel:e}");
}

#[test]
fn attention_norm_matches_the_oracle() {
    let g = gguf();
    let x = embedding_rows(&g);
    let w = weight(&g, "blk.0.attn_norm.weight");
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &w, eps_of(&g), DIM, &mut out).expect("norm");
    compare("attn_norm-0", &out, &rows(ATTN_NORM_0));
}

#[test]
fn feed_forward_norm_matches_the_oracle() {
    // The input is the oracle's post-attention residual, so this stage is
    // tested in isolation rather than through an attention path that does not
    // exist yet.
    let g = gguf();
    let x = rows(FFN_INP_0);
    let w = weight(&g, "blk.0.ffn_norm.weight");
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &w, eps_of(&g), DIM, &mut out).expect("norm");
    compare("ffn_norm-0", &out, &rows(FFN_NORM_0));
}

#[test]
fn final_norm_matches_the_oracle() {
    let g = gguf();
    let x = rows(L_OUT_31);
    let w = weight(&g, "output_norm.weight");
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &w, eps_of(&g), DIM, &mut out).expect("norm");
    compare("result_norm", &out, &rows(RESULT_NORM));
}

#[test]
fn eps_comes_from_the_file_and_is_actually_used() {
    let g = gguf();
    let eps = eps_of(&g);
    assert_eq!(eps, 1e-5, "the file's epsilon");

    // A hardcoded epsilon would still pass the comparisons above if it happened
    // to equal this file's. Changing it must change the result, or the value is
    // being ignored.
    let x: Vec<f32> = (0..DIM).map(|i| (i % 7) as f32 * 0.01).collect();
    assert_ne!(
        rms_scale(&x, eps).to_bits(),
        rms_scale(&x, 1.0).to_bits(),
        "epsilon does not affect the scale"
    );
}

#[test]
fn eps_is_inside_the_square_root() {
    // Both orderings produce plausible output. Only `1/sqrt(mean + eps)` is
    // correct; `1/(sqrt(mean) + eps)` is the plausible wrong one. A large eps
    // separates them far beyond any rounding difference.
    let x = vec![2.0f32; 64];
    let eps = 0.5f32;
    let mean = 4.0f32;

    let inside = 1.0 / (mean + eps).sqrt();
    let outside = 1.0 / (mean.sqrt() + eps);
    assert!((inside - outside).abs() > 1e-3, "the orderings must differ here");

    let got = rms_scale(&x, eps);
    assert!(
        (got - inside).abs() < 1e-6,
        "eps is not inside the root: got {got:e}, inside {inside:e}, outside {outside:e}"
    );
}

#[test]
fn the_mean_is_over_the_hidden_dimension_not_the_token_axis() {
    // Two rows with deliberately different magnitudes. Normalised per row, each
    // ends at unit root-mean-square. A mean taken across tokens would give both
    // rows one shared scale, leaving the second far from unit RMS.
    let dim = 8;
    let mut x = vec![1.0f32; dim];
    x.extend(std::iter::repeat_n(100.0f32, dim));
    let ones = vec![1.0f32; dim];
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &ones, 0.0, dim, &mut out).expect("norm");

    for (r, row) in out.chunks_exact(dim).enumerate() {
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
        assert!(
            (rms - 1.0).abs() < 1e-5,
            "row {r} has rms {rms}, so rows are not normalised independently"
        );
    }
}

#[test]
fn the_weight_is_applied_after_normalisation() {
    // Scaling the weight scales the output exactly. Applying the weight before
    // the normalisation would be absorbed by the division and leave the output
    // unchanged, which is the silent failure this asserts against.
    let dim = 16;
    let x: Vec<f32> = (0..dim).map(|i| (i + 1) as f32).collect();
    let ones = vec![1.0f32; dim];
    let doubled = vec![2.0f32; dim];

    let mut a = vec![0.0f32; dim];
    let mut b = vec![0.0f32; dim];
    rms_norm(&x, &ones, 0.0, &mut a).expect("norm");
    rms_norm(&x, &doubled, 0.0, &mut b).expect("norm");

    for (i, (p, q)) in a.iter().zip(&b).enumerate() {
        assert!(
            (q - 2.0 * p).abs() < 1e-5,
            "element {i}: doubling the weight did not double the output"
        );
    }
}

#[test]
fn the_wrong_layers_weight_is_detectable() {
    // A right-looking vector scaled by another layer's weights is the failure
    // mode this stage has. If the two weight tensors were interchangeable the
    // gate could not tell them apart, so confirm they are not.
    let g = gguf();
    let x = rows(FFN_INP_0);
    let right = weight(&g, "blk.0.ffn_norm.weight");
    let wrong = weight(&g, "blk.0.attn_norm.weight");
    assert_ne!(right, wrong, "the two norm weights are identical");

    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows(&x, &wrong, eps_of(&g), DIM, &mut out).expect("norm");

    let want = rows(FFN_NORM_0);
    let rms = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>()
        / want.len() as f64)
        .sqrt() as f32;
    let worst = out
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst / rms > TOLERANCE,
        "the wrong layer's weight still passed the tolerance"
    );
}

#[test]
fn mismatched_lengths_are_rejected() {
    let x = vec![1.0f32; 8];
    let w = vec![1.0f32; 7];
    let mut out = vec![0.0f32; 8];
    assert_eq!(
        rms_norm(&x, &w, 0.0, &mut out),
        Err(ForwardError::WeightLen {
            expected: 8,
            actual: 7
        })
    );

    let w8 = vec![1.0f32; 8];
    let mut short = vec![0.0f32; 7];
    assert_eq!(
        rms_norm(&x, &w8, 0.0, &mut short),
        Err(ForwardError::OutputLen {
            expected: 8,
            actual: 7
        })
    );

    let ragged = vec![1.0f32; 9];
    let mut out9 = vec![0.0f32; 9];
    assert_eq!(
        rms_norm_rows(&ragged, &w8, 0.0, 8, &mut out9),
        Err(ForwardError::RaggedRows { len: 9, dim: 8 })
    );
}
