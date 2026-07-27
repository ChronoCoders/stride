//! The layer gate: one whole transformer layer against the llama.cpp oracle.
//!
//! Every intermediate is compared, not only `l_out`. Two errors that cancel at
//! the layer's output would pass a final-output check and corrupt every later
//! layer, which is the failure this unit exists to prevent.
//!
//! Tolerances are per SPEC-FORWARD.md and chosen per tensor by whether a q4_0
//! matmul lies between the layer's input and that tensor. Every reference here
//! comes from one dump, so the input, the intermediates, and the output are
//! mutually consistent.

#[path = "data/layer_reference.rs"]
mod layer_reference;

use std::path::Path;

use layer_reference::{
    ATTN_NORM, ATTN_NORM_WIDTH, ATTN_OUT, ATTN_OUT_WIDTH, EMBD, EMBD_WIDTH, FFN_INP,
    FFN_INP_WIDTH, FFN_NORM, FFN_NORM_WIDTH, FFN_OUT, FFN_OUT_WIDTH, KQV_OUT, KQV_OUT_WIDTH,
    K_POST, K_POST_WIDTH, K_PRE, K_PRE_WIDTH, L_OUT, L_OUT_WIDTH, N_TOKENS, PROMPT, Q_POST,
    Q_POST_WIDTH, Q_PRE, Q_PRE_WIDTH, V, V_WIDTH,
};
use stride_forward::rmsnorm::EPS_KEY;
use stride_forward::rope::{DIM_COUNT_KEY, FREQ_BASE_KEY};
use stride_forward::{Attention, FeedForward, Layer, LayerTrace, LayerWeights, Rope};
use stride_gguf::Gguf;

/// SPEC-FORWARD.md: elementwise stages, and the residual adds.
const TOLERANCE_F32: f32 = 5e-5;
/// SPEC-FORWARD.md: anything reached through a q4_0 matmul.
const TOLERANCE_Q4_0: f32 = 1.4e-2;

const POSITIONS: &[u32] = &[0, 1];

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks a whole transformer layer against a llama.cpp oracle dump and\n\
             is mandatory: its absence is a failure, never a skip, because a run that\n\
             quietly omits it looks identical to one that passed it.\n\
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

fn layer(g: &Gguf) -> Layer {
    let n_head = g.dims.head_count as usize;
    let n_kv = g.dims.head_count_kv as usize;
    let hidden = g.dims.embedding_length as usize;
    let head_dim = hidden / n_head;
    Layer::new(
        hidden,
        g.meta_f32(EPS_KEY).expect("eps"),
        Attention::new(n_head, n_kv, head_dim).expect("attention"),
        Rope::new(
            g.meta_f32(FREQ_BASE_KEY).expect("freq_base"),
            g.meta_u32(DIM_COUNT_KEY).expect("rope dims") as usize,
        )
        .expect("rope"),
        FeedForward::new(hidden, g.dims.feed_forward_length as usize).expect("ffn"),
    )
}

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

fn run(g: &Gguf, index: usize) -> LayerTrace {
    let w = LayerWeights::load(g, index).expect("layer weights");
    layer(g)
        .forward(&rows(EMBD), &w, POSITIONS)
        .expect("layer forward")
}

#[test]
fn the_oracle_shapes_match_what_the_layer_computes() {
    // A comparison between tensors of different layouts would be meaningless
    // even when the element counts agree, so the widths are checked against the
    // model's own dimensions rather than assumed.
    let g = gguf();
    let l = layer(&g);
    let hidden = g.dims.embedding_length as usize;
    let head_dim = hidden / l.attention().n_head();

    for (name, width) in [
        ("embd", EMBD_WIDTH),
        ("attn_norm", ATTN_NORM_WIDTH),
        ("kqv_out", KQV_OUT_WIDTH),
        ("attn_out", ATTN_OUT_WIDTH),
        ("ffn_inp", FFN_INP_WIDTH),
        ("ffn_norm", FFN_NORM_WIDTH),
        ("ffn_out", FFN_OUT_WIDTH),
        ("l_out", L_OUT_WIDTH),
    ] {
        assert_eq!(width, hidden, "{name} must be the hidden width");
    }
    for (name, width) in [
        ("q_pre", Q_PRE_WIDTH),
        ("q_post", Q_POST_WIDTH),
        ("k_pre", K_PRE_WIDTH),
        ("k_post", K_POST_WIDTH),
        ("v", V_WIDTH),
    ] {
        assert_eq!(width, head_dim, "{name} rows must be one head wide");
    }

    // Rotation preserves shape, and Q is wider than K and V by the GQA ratio.
    assert_eq!(rows(Q_PRE).len(), rows(Q_POST).len(), "rotation changed Q's size");
    assert_eq!(rows(K_PRE).len(), rows(K_POST).len(), "rotation changed K's size");
    assert_eq!(rows(K_PRE).len(), rows(V).len(), "K and V must match");
    assert_eq!(
        rows(Q_PRE).len(),
        rows(K_PRE).len() * l.attention().gqa_ratio(),
        "Q must be the GQA ratio wider than K"
    );
}

#[test]
fn every_intermediate_matches_the_oracle() {
    let g = gguf();
    let t = run(&g, 0);

    // Before any q4_0 matmul: elementwise, tight.
    compare("attn_norm-0", &t.attn_norm, &rows(ATTN_NORM), TOLERANCE_F32);

    // Reached through the Q/K/V projections.
    compare("Qcur-0 pre-rope", &t.q_pre, &rows(Q_PRE), TOLERANCE_Q4_0);
    compare("Kcur-0 pre-rope", &t.k_pre, &rows(K_PRE), TOLERANCE_Q4_0);
    compare("Vcur-0", &t.v, &rows(V), TOLERANCE_Q4_0);
    compare("Qcur-0 post-rope", &t.q_post, &rows(Q_POST), TOLERANCE_Q4_0);
    compare("Kcur-0 post-rope", &t.k_post, &rows(K_POST), TOLERANCE_Q4_0);

    compare("kqv_out-0", &t.kqv_out, &rows(KQV_OUT), TOLERANCE_Q4_0);
    compare("attn_out-0", &t.attn_out, &rows(ATTN_OUT), TOLERANCE_Q4_0);
    compare("ffn_inp-0", &t.ffn_inp, &rows(FFN_INP), TOLERANCE_Q4_0);
    compare("ffn_norm-0", &t.ffn_norm, &rows(FFN_NORM), TOLERANCE_Q4_0);
    compare("ffn_out-0", &t.ffn_out, &rows(FFN_OUT), TOLERANCE_Q4_0);
    compare("l_out-0", &t.l_out, &rows(L_OUT), TOLERANCE_Q4_0);
}

#[test]
fn both_residuals_are_present_and_take_the_right_source() {
    // Asserted against the oracle's own tensors, not against this layer's
    // output. Checking that my ffn_inp equals my embd plus my attn_out would
    // restate how it was computed and prove nothing.
    let (embd, attn_out, ffn_inp) = (rows(EMBD), rows(ATTN_OUT), rows(FFN_INP));
    let (ffn_out, l_out) = (rows(FFN_OUT), rows(L_OUT));

    let first: Vec<f32> = embd.iter().zip(&attn_out).map(|(a, b)| a + b).collect();
    let rel = relative(&first, &ffn_inp);
    assert!(
        rel < TOLERANCE_F32,
        "the oracle's ffn_inp is not embd + attn_out ({rel:e}), so the residual \
         structure assumed here is wrong"
    );

    // The second residual adds ffn_inp, not the layer input again. Both are the
    // same shape, so only the values tell them apart.
    let second: Vec<f32> = ffn_inp.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();
    let rel = relative(&second, &l_out);
    assert!(
        rel < TOLERANCE_F32,
        "the oracle's l_out is not ffn_inp + ffn_out ({rel:e})"
    );

    let wrong: Vec<f32> = embd.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();
    assert!(
        relative(&wrong, &l_out) > TOLERANCE_Q4_0,
        "adding the embedding instead of ffn_inp still matched, so the source is untested"
    );
}

#[test]
fn dropping_either_residual_fails_the_gate() {
    let g = gguf();
    let t = run(&g, 0);

    // Without the first residual, ffn_inp would be attn_out alone.
    assert!(
        relative(&t.attn_out, &rows(FFN_INP)) > TOLERANCE_Q4_0,
        "the first residual contributes nothing detectable"
    );
    // Without the second, l_out would be ffn_out alone.
    assert!(
        relative(&t.ffn_out, &rows(L_OUT)) > TOLERANCE_Q4_0,
        "the second residual contributes nothing detectable"
    );
}

#[test]
fn the_norms_feed_the_branches_not_the_residual_path() {
    // Pre-norm: the residual carries the unnormalised value. If the norm were
    // applied to the residual path instead, ffn_inp would be built from
    // attn_norm rather than from the layer input.
    let g = gguf();
    let t = run(&g, 0);
    let embd = rows(EMBD);

    let post_norm: Vec<f32> = t
        .attn_norm
        .iter()
        .zip(&t.attn_out)
        .map(|(a, b)| a + b)
        .collect();
    assert!(
        relative(&post_norm, &rows(FFN_INP)) > TOLERANCE_Q4_0,
        "the residual carries the normalised value, so this is not pre-norm"
    );

    // And the layer input is not itself already normalised, or the distinction
    // above would be vacuous.
    assert!(
        relative(&t.attn_norm, &embd) > TOLERANCE_Q4_0,
        "attn_norm equals its input, so the norm is doing nothing"
    );
}

#[test]
fn a_layer_one_weight_fails_the_gate() {
    // Every weight must come from block 0. Substituting block 1 keeps every
    // shape identical and produces a full, plausible layer output.
    let g = gguf();
    let t = run(&g, 1);
    let rel = relative(&t.l_out, &rows(L_OUT));
    assert!(
        rel > TOLERANCE_Q4_0,
        "layer 1's weights reproduced layer 0's output at {rel:e}, so the binding is untested"
    );
}

#[test]
fn q_k_and_v_are_three_distinct_weights() {
    let g = gguf();
    let w = LayerWeights::load(&g, 0).expect("weights");
    assert_eq!(w.index, 0, "weights must record their block");

    // K and V share a shape, so a swap between them is invisible to any shape
    // check. Q differs in width, which is why the swap tested below is K for V.
    assert_eq!(w.attn_k.dims, w.attn_v.dims, "k and v share a shape");
    assert_ne!(w.attn_q.dims, w.attn_k.dims, "q is wider than k");
    assert_ne!(w.attn_k.blocks, w.attn_v.blocks, "k and v are the same tensor");
}

#[test]
fn swapping_k_and_v_fails_the_gate() {
    // Same shape, so nothing structural rejects it; only the values do.
    let g = gguf();
    let l = layer(&g);
    let w = LayerWeights::load(&g, 0).expect("weights");
    let swapped = LayerWeights {
        index: w.index,
        attn_norm: w.attn_norm.clone(),
        attn_q: w.attn_q,
        attn_k: w.attn_v,
        attn_v: w.attn_k,
        attn_output: w.attn_output,
        ffn_norm: w.ffn_norm.clone(),
        ffn_gate: w.ffn_gate,
        ffn_up: w.ffn_up,
        ffn_down: w.ffn_down,
    };
    let t = l
        .forward(&rows(EMBD), &swapped, POSITIONS)
        .expect("layer forward");
    assert!(
        relative(&t.l_out, &rows(L_OUT)) > TOLERANCE_Q4_0,
        "swapping K and V still matched the oracle"
    );
}

#[test]
fn swapping_the_two_norm_weights_fails_the_gate() {
    let g = gguf();
    let l = layer(&g);
    let w = LayerWeights::load(&g, 0).expect("weights");
    let swapped = LayerWeights {
        index: w.index,
        attn_norm: w.ffn_norm.clone(),
        attn_q: w.attn_q,
        attn_k: w.attn_k,
        attn_v: w.attn_v,
        attn_output: w.attn_output,
        ffn_norm: w.attn_norm.clone(),
        ffn_gate: w.ffn_gate,
        ffn_up: w.ffn_up,
        ffn_down: w.ffn_down,
    };
    let t = l
        .forward(&rows(EMBD), &swapped, POSITIONS)
        .expect("layer forward");
    assert!(
        relative(&t.l_out, &rows(L_OUT)) > TOLERANCE_Q4_0,
        "swapping the norm weights still matched the oracle"
    );
}

#[test]
fn v_is_not_rotated() {
    // Q and K are rotated, V is not. Rotating V would change nothing about the
    // shapes and would still produce a full output.
    let g = gguf();
    let t = run(&g, 0);
    compare("Vcur-0 unrotated", &t.v, &rows(V), TOLERANCE_Q4_0);

    // Q and K genuinely changed under rotation at position 1, or the claim that
    // V is left alone says nothing.
    let per_token_q = t.q_pre.len() / N_TOKENS;
    assert_ne!(
        t.q_pre[per_token_q..],
        t.q_post[per_token_q..],
        "Q was not rotated, so leaving V alone is not a distinction"
    );
}

#[test]
fn a_mismatched_input_length_is_rejected() {
    let g = gguf();
    let l = layer(&g);
    let w = LayerWeights::load(&g, 0).expect("weights");
    let short = vec![0.0f32; 4096];
    assert!(l.forward(&short, &w, POSITIONS).is_err());
}
