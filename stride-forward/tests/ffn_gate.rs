//! The feed-forward gate: agreement with the llama.cpp oracle at every
//! intermediate, plus direct proof of the weight binding, the activation, the
//! product, and the down projection's orientation.
//!
//! Two tolerances apply, per SPEC-FORWARD.md, and which one applies is decided
//! by whether a q4_0 matmul sits in the path:
//!
//! - `ffn_gate`, `ffn_up`, and `ffn_out` are q4_0 matmuls. The reference
//!   quantises their activation to q8_0 first, giving a relative rms of
//!   `(amax/sigma)/439.9`, bounded at `1.4e-2`. The bound is independent of the
//!   width, so the 14336-wide projections carry the same value as the 4096.
//! - `ffn_swiglu` is elementwise on tensors this test supplies from the oracle,
//!   so no matmul intervenes and it keeps the tight `2e-5`.
//!
//! Both use `rms|a-b| / rms(oracle)`, the single metric SPEC settles on.
//!
//! Each intermediate is compared separately. Comparing only the output would
//! let a sign error in the gate cancel against a compensating error in the
//! product.

#[path = "data/ffn_reference.rs"]
mod ffn_reference;
#[path = "data/norm_reference.rs"]
#[allow(dead_code)]
mod norm_reference;

use std::path::Path;

use ffn_reference::{
    FFN_GATE, FFN_GATE_WIDTH, FFN_OUT, FFN_OUT_WIDTH, FFN_SWIGLU, FFN_SWIGLU_WIDTH, FFN_UP,
    FFN_UP_WIDTH, N_TOKENS, PROMPT,
};
use stride_forward::{FeedForward, ForwardError, linear, silu, swiglu};
use stride_gguf::{Gguf, QTensor};

/// SPEC-FORWARD.md: elementwise stages.
const TOLERANCE_F32: f32 = 2e-5;
/// SPEC-FORWARD.md: stages whose reference operand is quantised to q8_0.
const TOLERANCE_Q4_0: f32 = 1.4e-2;

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks the feed forward against a llama.cpp oracle dump and is\n\
             mandatory: its absence is a failure, never a skip, because a run that quietly\n\
             omits it looks identical to one that passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

fn rows(hex: &[&str]) -> Vec<f32> {
    let mut out = Vec::new();
    for row in hex {
        for w in row.split_whitespace() {
            out.push(f32::from_bits(u32::from_str_radix(w, 16).expect("hex word")));
        }
    }
    out
}

/// Widths from the file, never hardcoded.
fn feed_forward(g: &Gguf) -> FeedForward {
    FeedForward::new(
        g.dims.embedding_length as usize,
        g.dims.feed_forward_length as usize,
    )
    .expect("feed forward geometry")
}

fn weight<'a>(g: &'a Gguf, name: &str) -> QTensor<'a> {
    g.q4_0(name).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Relative rms error, the metric SPEC settles on.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    let n = want.len() as f64;
    let rms_w = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n).sqrt();
    let rms_e = (got
        .iter()
        .zip(want)
        .map(|(a, b)| {
            let d = f64::from(*a) - f64::from(*b);
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();
    (rms_e / rms_w) as f32
}

fn compare(tensor: &str, got: &[f32], want: &[f32], tolerance: f32) -> f32 {
    assert_eq!(got.len(), want.len(), "{tensor}: length");
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{tensor}: element {i} is not finite: {g}");
        if (g - w).abs() > worst {
            worst = (g - w).abs();
            at = i;
        }
    }
    let rel = relative(got, want);
    eprintln!("{tensor}: observed relative rms {rel:e}, permitted {tolerance:e}");
    let width = want.len() / N_TOKENS;
    assert!(
        rel <= tolerance,
        "{tensor} exceeds tolerance\n  prompt: {PROMPT:?}\n  \
         relative rms error: {rel:e}\n  permitted: {tolerance:e}\n  \
         worst element at flat index {at}\n  row: {}\n  index within row: {}\n  \
         got:  {:e}\n  want: {:e}\n  absolute error: {:e}",
        at / width,
        at % width,
        got[at],
        want[at],
        worst
    );
    rel
}

/// The oracle's own pre-FFN norm, so this stage inherits no upstream error.
fn input() -> Vec<f32> {
    rows(norm_reference::FFN_NORM_0)
}

fn project_all(g: &Gguf, name: &str, x: &[f32], width: usize) -> Vec<f32> {
    let w = weight(g, name);
    let mut out = vec![0.0f32; N_TOKENS * width];
    linear::project_rows(&w, x, x.len() / N_TOKENS, width, &mut out).expect("projection");
    out
}

#[test]
fn widths_come_from_the_file() {
    let g = gguf();
    let f = feed_forward(&g);
    assert_eq!(f.hidden(), 4096, "hidden width");
    assert_eq!(f.intermediate(), 14336, "intermediate width");
    // Gate, up, and the activation all live at the intermediate width; only the
    // down projection returns to hidden. A width that disagreed would mean the
    // comparison was aligning tensors of different shapes.
    assert_eq!(FFN_GATE_WIDTH, f.intermediate(), "oracle gate width");
    assert_eq!(FFN_UP_WIDTH, f.intermediate(), "oracle up width");
    assert_eq!(FFN_SWIGLU_WIDTH, f.intermediate(), "oracle activation width");
    assert_eq!(FFN_OUT_WIDTH, f.hidden(), "oracle output width");
}

#[test]
fn gate_projection_matches_the_oracle() {
    let g = gguf();
    let got = project_all(&g, "blk.0.ffn_gate.weight", &input(), FFN_GATE_WIDTH);
    compare("ffn_gate-0", &got, &rows(FFN_GATE), TOLERANCE_Q4_0);
}

#[test]
fn up_projection_matches_the_oracle() {
    let g = gguf();
    let got = project_all(&g, "blk.0.ffn_up.weight", &input(), FFN_GATE_WIDTH);
    compare("ffn_up-0", &got, &rows(FFN_UP), TOLERANCE_Q4_0);
}

#[test]
fn swiglu_matches_the_oracle() {
    // Fed the oracle's own gate and up, so this compares the activation and the
    // product alone, with no projection error in the way. Elementwise, so the
    // tight tolerance applies.
    let (gate, up) = (rows(FFN_GATE), rows(FFN_UP));
    let mut got = vec![0.0f32; gate.len()];
    swiglu(&gate, &up, &mut got).expect("swiglu");
    compare("ffn_swiglu-0", &got, &rows(FFN_SWIGLU), TOLERANCE_F32);
}

#[test]
fn down_projection_matches_the_oracle() {
    // Fed the oracle's own swiglu, isolating the down projection.
    let g = gguf();
    let got = project_all(&g, "blk.0.ffn_down.weight", &rows(FFN_SWIGLU), FFN_OUT_WIDTH);
    compare("ffn_out-0 from oracle swiglu", &got, &rows(FFN_OUT), TOLERANCE_Q4_0);
}

#[test]
fn the_whole_feed_forward_matches_the_oracle() {
    let g = gguf();
    let f = feed_forward(&g);
    let x = input();
    let mut out = vec![0.0f32; N_TOKENS * f.hidden()];
    f.forward(
        &x,
        &weight(&g, "blk.0.ffn_gate.weight"),
        &weight(&g, "blk.0.ffn_up.weight"),
        &weight(&g, "blk.0.ffn_down.weight"),
        &mut out,
    )
    .expect("feed forward");
    compare("ffn_out-0", &out, &rows(FFN_OUT), TOLERANCE_Q4_0);
}

#[test]
fn swapping_gate_and_up_fails_the_gate() {
    // The two weights have identical shapes, so no shape check can tell them
    // apart and swapping them yields a full, plausible tensor. The gate's power
    // to reject it is demonstrated rather than assumed.
    let (gate, up) = (rows(FFN_GATE), rows(FFN_UP));
    let mut swapped = vec![0.0f32; gate.len()];
    swiglu(&up, &gate, &mut swapped).expect("swiglu");
    let rel = relative(&swapped, &rows(FFN_SWIGLU));
    assert!(
        rel > TOLERANCE_F32,
        "swapping gate and up passed the gate at {rel:e}"
    );
}

#[test]
fn the_activation_is_silu_not_sigmoid_or_gelu() {
    // Chosen where the three visibly separate, including the negative region
    // where SiLU is non-monotonic and dips below zero.
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let gelu = |x: f32| 0.5 * x * (1.0 + (x / std::f32::consts::SQRT_2).tanh());

    for x in [-4.0f32, -1.28, -0.5, 0.0, 0.5, 2.0, 4.0] {
        let s = silu(x);
        assert!(
            (s - x * sigmoid(x)).abs() < 1e-6,
            "silu({x}) is not x*sigmoid(x)"
        );
        if x != 0.0 {
            assert!(
                (s - sigmoid(x)).abs() > 1e-3,
                "silu and sigmoid agree at {x}, so the test cannot separate them"
            );
        }
    }

    // SiLU is negative for negative x; sigmoid never is.
    assert!(silu(-1.28) < 0.0, "silu must dip below zero");
    assert!(sigmoid(-1.28) > 0.0);

    // Non-monotonic: the minimum sits near -1.28, so a point either side is
    // higher than the dip.
    assert!(silu(-1.28) < silu(-4.0), "silu is not dipping");
    assert!(silu(-1.28) < silu(-0.5), "silu is not recovering");

    // And it is not GELU, which differs materially in the same region.
    assert!(
        (silu(-1.28) - gelu(-1.28)).abs() > 1e-2,
        "silu and gelu agree at -1.28, so the test cannot separate them"
    );
}

#[test]
fn the_product_is_elementwise_and_ordered() {
    // silu applies to the gate, and the result multiplies up. Reversing gives
    // silu(up)*gate, a different function wherever the two differ.
    let gate = vec![2.0f32, -1.0, 0.5];
    let up = vec![-3.0f32, 4.0, 1.5];
    let mut out = vec![0.0f32; 3];
    swiglu(&gate, &up, &mut out).expect("swiglu");
    for i in 0..3 {
        assert!(
            (out[i] - silu(gate[i]) * up[i]).abs() < 1e-6,
            "element {i} is not silu(gate)*up"
        );
    }

    let mut reversed = vec![0.0f32; 3];
    swiglu(&up, &gate, &mut reversed).expect("swiglu");
    assert_ne!(out, reversed, "the operand order does not matter, so it is untested");
}

#[test]
fn the_down_projection_maps_intermediate_back_to_hidden() {
    // A transposed weight of the wrong shape fails loudly. A contraction along
    // the wrong axis of the right shape would not, so the orientation is
    // asserted from the tensor's own dims.
    let g = gguf();
    let f = feed_forward(&g);
    let down = weight(&g, "blk.0.ffn_down.weight");
    assert_eq!(
        down.dims,
        vec![f.intermediate() as u64, f.hidden() as u64],
        "ffn_down must contract the intermediate axis and emit the hidden one"
    );

    let gate = weight(&g, "blk.0.ffn_gate.weight");
    assert_eq!(
        gate.dims,
        vec![f.hidden() as u64, f.intermediate() as u64],
        "ffn_gate must contract the hidden axis and emit the intermediate one"
    );

    // Feeding the down projection a hidden-width vector must be rejected, which
    // it could not be if the contraction axis were wrong.
    let mut out = vec![0.0f32; f.hidden()];
    let short = vec![0.0f32; f.hidden()];
    assert!(matches!(
        linear::project(&down, &short, &mut out),
        Err(ForwardError::AttentionLen { .. })
    ));
}

#[test]
fn mismatched_buffers_are_rejected() {
    let gate = vec![0.0f32; 8];
    let up = vec![0.0f32; 7];
    let mut out = vec![0.0f32; 8];
    assert_eq!(
        swiglu(&gate, &up, &mut out),
        Err(ForwardError::AttentionLen {
            what: "swiglu up",
            expected: 8,
            actual: 7
        })
    );
    assert!(matches!(
        FeedForward::new(0, 14336),
        Err(ForwardError::FfnShape { .. })
    ));
}
