//! The full-pass gate: all 32 layers to logits, against the llama.cpp oracle.
//!
//! Only the embedding is supplied. Every layer after the first consumes
//! stride's own output, so this is the first unit where error propagates
//! rather than being reset at each stage. Per-layer agreement is necessary but
//! not sufficient: a small error re-injected every layer would sit inside the
//! tolerance at every layer and still ruin the logits, so the trend across
//! layers is the real check.
//!
//! Two comparisons run here and they are not interchangeable. The
//! **accumulating** pass supplies only the embedding and measures what the
//! whole prefix has produced, so it carries the cumulative bound
//! `1.4e-2 * sqrt(N+1)`. The **isolated** pass feeds every layer the oracle's
//! own `l_out-(N-1)`, so error cannot accumulate and each layer's own error is
//! measured at its own depth against the single-layer `1.4e-2`.
//!
//! The isolated pass is what makes the cumulative bound honest. The growth
//! ratio `rel(N)/rel(N-1)` was the original test and cannot discriminate: a
//! layer re-injecting correlated error and a clean layer with an already
//! drifted input both push it above 1. The carry gain, recovered by removing
//! the layer's own error from the accumulated one, does discriminate, and
//! `g <= 1` is the premise the cumulative bound rests on, so it is asserted
//! rather than assumed.
//!
//! A shape note: llama.cpp prunes its graph to the rows it needs for sampling,
//! so layers 0 to 30 carry both prompt tokens while layer 31, the final norm,
//! and the logits carry only the last token's row. The reference computed less,
//! not something different. Full tensors are compared where the reference has
//! them, and the drift series is measured on the last token's row at every
//! layer so the trend is one quantity throughout.

#[path = "data/model_reference.rs"]
mod model_reference;

use std::path::Path;

use model_reference::{
    LAYER_OUTPUTS, LOGITS, LOGITS_TOKENS, LOGITS_WIDTH, N_LAYERS, N_TOKENS, PROMPT, RESULT_NORM,
    RESULT_NORM_TOKENS, RESULT_NORM_WIDTH,
};
use stride_forward::rmsnorm::EPS_KEY;
use stride_forward::rope::{DIM_COUNT_KEY, FREQ_BASE_KEY};
use stride_forward::{
    Attention, FeedForward, Layer, Model, ModelTrace, ModelWeights, Rope, Unembedding,
};
use stride_gguf::{Gguf, Q6KTensor};

/// SPEC-FORWARD.md: anything reached through a q4_0 matmul, whose reference
/// operand is q8_0 in 32-value blocks.
const TOLERANCE_Q4_0: f32 = 1.4e-2;

/// SPEC-FORWARD.md: the outlier ratio bound for Q8_K, the 256-value blocks the
/// Q6_K unembedding quantises its activation to.
///
/// The 6 assumed for 32-value blocks does not transfer. A block's outlier
/// ratio is the maximum of its samples, and that grows with the sample count,
/// so the same rule applied at 256 gives a larger number. Derived in SPEC, not
/// fitted: the measured value is 6.038 and this is 7.35.
const OUTLIER_Q8_K: f32 = 7.35;

/// The unembedding's own activation-quantisation bound. The divisor is the
/// same 439.9 as q8_0: Q8_K's reference quantiser uses `-127.f/max`, verified
/// in source, where a commented-out `-128.f/max` sits directly above it.
const TOLERANCE_Q8_K: f32 = OUTLIER_Q8_K / 439.9;

const POSITIONS: &[u32] = &[0, 1];

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks the whole forward pass against a llama.cpp oracle dump and\n\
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

fn model(g: &Gguf) -> Model {
    let n_head = g.dims.head_count as usize;
    let hidden = g.dims.embedding_length as usize;
    let head_dim = hidden / n_head;
    let eps = g.meta_f32(EPS_KEY).expect("eps");
    let layer = Layer::new(
        hidden,
        eps,
        Attention::new(n_head, g.dims.head_count_kv as usize, head_dim).expect("attention"),
        Rope::new(
            g.meta_f32(FREQ_BASE_KEY).expect("freq_base"),
            g.meta_u32(DIM_COUNT_KEY).expect("rope dims") as usize,
        )
        .expect("rope"),
        FeedForward::new(hidden, g.dims.feed_forward_length as usize).expect("ffn"),
    );
    Model::new(layer, hidden, eps, g.meta_u32("llama.vocab_size").expect("vocab") as usize)
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch in comparison");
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

/// The embedding rows for the fixed prompt, the only input the pass is given.
fn embedding(g: &Gguf) -> Vec<f32> {
    let tensor = g.q4_0("token_embd.weight").expect("token_embd.weight");
    stride_forward::Embedding::new(&tensor)
        .expect("embedding")
        .lookup_sequence(&[128000, 9906])
        .expect("lookup")
}

fn run(g: &Gguf) -> (ModelTrace, ModelWeights<'_>) {
    let w = ModelWeights::load(g).expect("model weights");
    let t = model(g)
        .forward(&embedding(g), &w, POSITIONS)
        .expect("forward");
    (t, w)
}

/// Binds the unembedding, which lives behind an `Option` because a file
/// quantised some other way would land there rather than silently skipping the
/// projection.
fn unembedding<'a>(w: &'a ModelWeights<'a>) -> Unembedding<'a> {
    let t = w.output.as_ref().expect("the Q6_K unembedding loaded");
    Unembedding::new(Q6KTensor {
        dims: t.dims.clone(),
        blocks: t.blocks,
    })
    .expect("unembedding")
}

/// The last token's row of a hidden-state tensor, which is the row the
/// reference keeps at every depth and the row the logits come from.
fn last_row(x: &[f32], width: usize) -> &[f32] {
    &x[x.len() - width..]
}

/// SPEC-FORWARD.md, the accumulating pass at depth `n`: `s * sqrt(n + 1)`.
///
/// The per-stage `1.4e-2` bounds the error one layer introduces. This bounds
/// the error `n + 1` layers have introduced between them, which is a different
/// question, and applying the single-layer number at depth 32 is what the
/// derivation calls a category error. Valid while the carry gain stays at or
/// below 1, which the gate below re-establishes on every run.
fn cumulative_bound(n: usize) -> f32 {
    TOLERANCE_Q4_0 * ((n + 1) as f32).sqrt()
}

/// The carry gain: what a layer does to the error it inherits, as distinct
/// from the error it adds.
///
/// From `acc(n)^2 = (g * acc(n-1))^2 + iso(n)^2`. When the layer's own error
/// already accounts for everything observed, the difference goes negative and
/// the gain is zero rather than imaginary.
fn carry_gain(acc_prev: f32, acc: f32, iso: f32) -> f32 {
    let v = f64::from(acc) * f64::from(acc) - f64::from(iso) * f64::from(iso);
    if v <= 0.0 {
        0.0
    } else {
        (v.sqrt() / f64::from(acc_prev)) as f32
    }
}

#[test]
fn every_layer_stays_inside_the_cumulative_bound_and_the_carry_gain_holds() {
    // The premise the cumulative bound rests on is `g <= 1`. The gain is
    // recovered from a difference of squares, which is ill conditioned where
    // the layer's own error is close to the accumulated one, so a few percent
    // per layer is measurement noise. The mean is held to 1 exactly, which is
    // the quantity the bound actually uses.
    const GAIN_CEILING: f32 = 1.05;

    let g = gguf();
    let hidden = g.dims.embedding_length as usize;
    let w = ModelWeights::load(&g).expect("weights");
    let m = model(&g);
    let embd = embedding(&g);
    let t = m.forward(&embd, &w, POSITIONS).expect("forward");

    assert_eq!(t.layer_outputs.len(), N_LAYERS, "layer count");
    assert_eq!(LAYER_OUTPUTS.len(), N_LAYERS, "reference layer count");

    let mut acc = Vec::with_capacity(N_LAYERS);
    let mut iso = Vec::with_capacity(N_LAYERS);
    let mut gains = Vec::with_capacity(N_LAYERS);
    let mut full_errors = Vec::with_capacity(N_LAYERS);

    eprintln!("layer  accumulating   bound    used    isolated   gain");
    for (n, (tokens, hex)) in LAYER_OUTPUTS.iter().enumerate() {
        let want = rows(hex);
        let got = &t.layer_outputs[n];

        // Where the reference kept both tokens, compare everything. Where it
        // kept only the sampling row, compare that row.
        let full = if *tokens == N_TOKENS {
            relative(got, &want)
        } else {
            assert_eq!(*tokens, 1, "unexpected token count at layer {n}");
            relative(last_row(got, hidden), &want)
        };
        full_errors.push(full);

        // Drift is measured on one quantity at every depth: the last row.
        let tail = last_row(&want, hidden);
        acc.push(relative(last_row(got, hidden), tail));

        let input = if n == 0 {
            embd.clone()
        } else {
            rows(LAYER_OUTPUTS[n - 1].1)
        };
        let out = m
            .layer()
            .forward(&input, &w.layers[n], POSITIONS)
            .expect("isolated layer")
            .l_out;
        iso.push(relative(last_row(&out, hidden), tail));

        let gain = if n == 0 {
            f32::NAN
        } else {
            carry_gain(acc[n - 1], acc[n], iso[n])
        };
        gains.push(gain);

        let bound = cumulative_bound(n);
        eprintln!(
            "{n:>5}   {:.4e}   {bound:.4e}  {:>5.1}%   {:.4e}  {gain:>6.3}",
            acc[n],
            100.0 * acc[n] / bound,
            iso[n]
        );
    }

    let measured: Vec<f32> = gains[1..].to_vec();
    let mean_gain = measured.iter().sum::<f32>() / measured.len() as f32;
    let max_gain = measured.iter().copied().fold(0.0f32, f32::max);
    eprintln!("carry gain: mean {mean_gain:.4}, max {max_gain:.4}");
    eprintln!(
        "worst use of the cumulative bound: {:.1}%",
        (0..N_LAYERS)
            .map(|n| 100.0 * acc[n] / cumulative_bound(n))
            .fold(0.0f32, f32::max)
    );

    // Premise first. If the gain has gone above 1 the bound below is not
    // valid, and reporting a pass against an invalid bound would be worse than
    // reporting the exceedance.
    for (n, gain) in measured.iter().enumerate() {
        assert!(
            *gain <= GAIN_CEILING,
            "carry gain at layer {} is {gain:.4}, above {GAIN_CEILING}. Each layer is \
             amplifying the error it inherits rather than contracting it, which is \
             correlated error re-injected each layer and invalidates the cumulative bound.",
            n + 1
        );
    }
    assert!(
        mean_gain <= 1.0,
        "mean carry gain {mean_gain:.4} exceeds 1, so error grows without limit with depth \
         and the sqrt(N+1) bound does not hold"
    );

    for (n, rel) in full_errors.iter().enumerate() {
        let bound = cumulative_bound(n);
        assert!(
            *rel <= bound,
            "layer {n} exceeds the cumulative bound: {rel:e} > {bound:e} \
             (single-layer {TOLERANCE_Q4_0:e} at depth {})\n  prompt: {PROMPT:?}",
            n + 1
        );
    }
}

/// The discriminating run: every layer fed the oracle's own previous output.
///
/// The accumulating pass cannot separate two causes that share a signature. A
/// layer re-injecting a correlated error and a clean layer whose input has
/// already drifted both produce a rising curve. Feeding layer `N` the oracle's
/// `l_out-(N-1)` removes accumulation entirely, so what is left is that
/// layer's own error at its own depth.
///
/// Flat and inside tolerance means the composition is clean and the rise in
/// the accumulating curve is carried-in divergence. A climb here means a
/// correlated error the per-stage gates could not see, because each of those
/// was fed the oracle's input and so measured one stage at depth zero.
#[test]
fn the_isolated_pass_separates_composition_error_from_accumulation() {
    let g = gguf();
    let hidden = g.dims.embedding_length as usize;
    let w = ModelWeights::load(&g).expect("weights");
    let m = model(&g);
    let embd = embedding(&g);

    let t = m.forward(&embd, &w, POSITIONS).expect("forward");

    let mut accumulating = Vec::with_capacity(N_LAYERS);
    let mut isolated = Vec::with_capacity(N_LAYERS);
    let mut isolated_full = Vec::with_capacity(N_LAYERS);

    for (n, (tokens, hex)) in LAYER_OUTPUTS.iter().enumerate() {
        let want = rows(hex);
        let tail = last_row(&want, hidden);

        accumulating.push(relative(last_row(&t.layer_outputs[n], hidden), tail));

        // Layer 0 has no predecessor: the embedding is already exact input, so
        // its isolated and accumulating errors are the same number by
        // construction. Every later layer takes the oracle's l_out before it.
        let input = if n == 0 {
            embd.clone()
        } else {
            rows(LAYER_OUTPUTS[n - 1].1)
        };
        assert_eq!(
            input.len(),
            N_TOKENS * hidden,
            "isolated input for layer {n} is not a full two-token tensor"
        );

        let out = m
            .layer()
            .forward(&input, &w.layers[n], POSITIONS)
            .expect("isolated layer")
            .l_out;

        isolated.push(relative(last_row(&out, hidden), tail));
        isolated_full.push(if *tokens == N_TOKENS {
            relative(&out, &want)
        } else {
            relative(last_row(&out, hidden), &want)
        });
    }

    // Printed before any assertion so the table survives a failure.
    eprintln!("layer   isolated     accumulating   acc/iso");
    for n in 0..N_LAYERS {
        let ratio = accumulating[n] / isolated[n];
        eprintln!(
            "{n:>5}   {:.4e}   {:.4e}     {ratio:>6.3}",
            isolated[n], accumulating[n]
        );
    }

    let half = N_LAYERS / 2;
    let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
    let (first, second) = (mean(&isolated[..half]), mean(&isolated[half..]));

    // Least squares slope of the isolated error against layer index, which is
    // the direct statement of "no upward trend across layer index".
    let n = N_LAYERS as f64;
    let mean_x = (n - 1.0) / 2.0;
    let mean_y = f64::from(mean(&isolated));
    let (mut sxy, mut sxx) = (0.0f64, 0.0f64);
    for (i, v) in isolated.iter().enumerate() {
        let dx = i as f64 - mean_x;
        sxy += dx * (f64::from(*v) - mean_y);
        sxx += dx * dx;
    }
    let slope = sxy / sxx;

    eprintln!("isolated mean, first half {first:.4e}, second half {second:.4e}");
    eprintln!("isolated slope per layer {slope:.3e}, mean {mean_y:.4e}");
    eprintln!(
        "isolated max {:.4e}, accumulating max {:.4e}",
        isolated.iter().copied().fold(0.0f32, f32::max),
        accumulating.iter().copied().fold(0.0f32, f32::max)
    );

    for (n, rel) in isolated_full.iter().enumerate() {
        assert!(
            *rel <= TOLERANCE_Q4_0,
            "isolated layer {n} exceeds tolerance on clean input: {rel:e} > {TOLERANCE_Q4_0:e}. \
             Error cannot accumulate under this condition, so this is the layer's own error \
             and the composition, not carried-in divergence, is what to find."
        );
    }
}

/// The q8_0 block outlier ratio, measured the way the tolerance derivation
/// uses it.
///
/// SPEC-FORWARD.md bounds `amax/sigma` at 6 per 32-value block. What governs
/// the relative rms error of a whole tensor is not the single worst block but
/// the quadratic mean of the block maxima against the tensor's own rms: the
/// error rms is `sqrt(mean_b(amax_b^2)) / (127 * sqrt(12))` and the signal rms
/// is `sigma`, so the effective ratio is `sqrt(mean_b(amax_b^2)) / sigma`.
/// Both that and the worst single block are returned, because a bound stated
/// per block is only breached by the worst block.
/// `block` is the quantiser's block size: 32 for q8_0, which is what the q4_0
/// matmuls quantise their activations to, and 256 for Q8_K, which is what the
/// Q6_K unembedding quantises against.
fn outlier_ratio(x: &[f32], block: usize) -> (f32, f32) {
    let n = x.len() as f64;
    let sigma = (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n).sqrt();
    let mut sum_sq = 0.0f64;
    let mut worst = 0.0f64;
    let mut blocks = 0usize;
    for b in x.chunks(block) {
        let amax = b.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
        sum_sq += amax * amax;
        worst = worst.max(amax);
        blocks += 1;
    }
    let effective = (sum_sq / blocks as f64).sqrt() / sigma;
    (effective as f32, (worst / sigma) as f32)
}

/// The activations the reference quantises to q8_0, per layer, on clean input.
///
/// Layer 31's isolated error is an outlier at 8.996e-3, and the derivation's
/// only free quantity is this ratio, so whether the assumption survives at
/// depth is a measurement rather than a story about late-layer outliers.
#[test]
fn the_q8_0_outlier_ratio_is_measured_against_the_bound_it_assumes() {
    const ASSUMED: f32 = 6.0;

    let g = gguf();
    let hidden = g.dims.embedding_length as usize;
    let intermediate = g.dims.feed_forward_length as usize;
    let w = ModelWeights::load(&g).expect("weights");
    let m = model(&g);
    let embd = embedding(&g);

    eprintln!("layer  attn_norm    kqv_out    ffn_norm     ffn_act     max   worst   s=max/439.9");
    let mut governing = Vec::with_capacity(N_LAYERS);
    for n in 0..N_LAYERS {
        let input = if n == 0 {
            embd.clone()
        } else {
            rows(LAYER_OUTPUTS[n - 1].1)
        };
        let lw = &w.layers[n];
        let t = m.layer().forward(&input, lw, POSITIONS).expect("layer");

        // The down projection's input is not kept in the trace, so it is
        // rebuilt here from the same exported primitives the layer runs.
        let norm_row = last_row(&t.ffn_norm, hidden);
        let mut gate = vec![0.0f32; intermediate];
        let mut up = vec![0.0f32; intermediate];
        let mut act = vec![0.0f32; intermediate];
        stride_forward::project(&lw.ffn_gate, norm_row, &mut gate).expect("gate");
        stride_forward::project(&lw.ffn_up, norm_row, &mut up).expect("up");
        stride_forward::swiglu(&gate, &up, &mut act).expect("swiglu");

        let quantised = [
            outlier_ratio(last_row(&t.attn_norm, hidden), 32),
            outlier_ratio(last_row(&t.kqv_out, hidden), 32),
            outlier_ratio(norm_row, 32),
            outlier_ratio(&act, 32),
        ];
        let max_eff = quantised.iter().map(|q| q.0).fold(0.0f32, f32::max);
        let max_worst = quantised.iter().map(|q| q.1).fold(0.0f32, f32::max);
        governing.push((max_eff, max_worst));

        eprintln!(
            "{n:>5}  {:>9.3}  {:>9.3}  {:>9.3}  {:>10.3}  {max_eff:>6.3}  {max_worst:>6.3}   {:.4e}",
            quantised[0].0,
            quantised[1].0,
            quantised[2].0,
            quantised[3].0,
            max_eff / 439.9
        );
    }

    let breached: Vec<usize> = (0..N_LAYERS).filter(|n| governing[*n].1 > ASSUMED).collect();
    eprintln!(
        "layers whose worst block exceeds the assumed {ASSUMED}: {breached:?} of {N_LAYERS}"
    );
    eprintln!(
        "effective ratio: max {:.3} at layer {}, layer 31 {:.3}",
        governing.iter().map(|q| q.0).fold(0.0f32, f32::max),
        (0..N_LAYERS)
            .max_by(|a, b| governing[*a].0.total_cmp(&governing[*b].0))
            .unwrap_or(0),
        governing[N_LAYERS - 1].0
    );

    // Only the effective ratio is gated, and deliberately so. The per-block
    // form of the assumption is breached in every layer of this model, by up
    // to 15x, and the bound still holds because what sets a tensor's relative
    // rms error is the quadratic mean of the block maxima rather than the
    // worst block. Asserting on `worst` here would fail a correct
    // implementation; asserting nothing at all, which is what this test did
    // when it was written, leaves SPEC-FORWARD.md's claim that `R` stays under
    // 6 as an unchecked assertion in a document.
    for (n, (eff, _)) in governing.iter().enumerate() {
        assert!(
            *eff <= ASSUMED,
            "layer {n} has effective outlier ratio {eff:.3}, above the {ASSUMED} that the \
             single-layer tolerance assumes, so {TOLERANCE_Q4_0:e} no longer bounds it and \
             the derivation needs a per-layer treatment rather than a wider number"
        );
    }
}

#[test]
fn the_final_norm_matches_the_oracle() {
    let g = gguf();
    let hidden = g.dims.embedding_length as usize;
    let (t, _w) = run(&g);

    assert_eq!(RESULT_NORM_WIDTH, hidden, "final norm width");
    assert_eq!(RESULT_NORM_TOKENS, 1, "reference keeps one row");

    // The final norm sits on the accumulating pass, one RMSNorm past layer 31
    // and with no matmul of its own, so it carries layer 31's cumulative bound
    // rather than a single-stage tolerance. Its own contribution is 1e-5, four
    // orders below, and does not move the bound.
    let bound = cumulative_bound(N_LAYERS - 1);
    let rel = relative(last_row(&t.result_norm, hidden), &rows(RESULT_NORM));
    eprintln!(
        "result_norm: observed relative rms {rel:e}, permitted {bound:e} ({:.1}% used)",
        100.0 * rel / bound
    );
    assert!(rel <= bound, "result_norm exceeds the cumulative bound: {rel:e} > {bound:e}");
}

#[test]
fn the_unembedding_is_q6_k_and_is_oriented_from_its_dims() {
    let g = gguf();
    let w = ModelWeights::load(&g).expect("weights");
    assert_eq!(w.output_type, 14, "output.weight is expected to be Q6_K");

    // Orientation is the whole check. A transposed read of a {4096, 128256}
    // tensor has exactly the same element count, so nothing but the dims
    // separates it from a correct one.
    let u = unembedding(&w);
    assert_eq!(
        u.hidden(),
        g.dims.embedding_length as usize,
        "reduction width is not the hidden size"
    );
    assert_eq!(u.vocab(), LOGITS_WIDTH, "vocabulary width");
    assert_ne!(
        u.hidden(),
        u.vocab(),
        "a square unembedding would make the orientation check vacuous"
    );

    // The q4_0 path must still refuse it. Both are dims plus bytes, and the
    // wrong reader produces plausible numbers rather than an error.
    match g.q4_0("output.weight") {
        Err(stride_gguf::GgufError::TensorType { ggml_type, .. }) => assert_eq!(ggml_type, 14),
        Err(e) => panic!("output.weight rejected for the wrong reason: {e}"),
        Ok(_) => panic!("output.weight accepted as q4_0"),
    }
}

/// SPEC-FORWARD.md: the logits sit one matmul past layer 31, so they carry the
/// accumulating bound at depth 32 combined in quadrature with the
/// unembedding's own activation-quantisation bound.
fn logits_bound() -> f32 {
    let carried = cumulative_bound(N_LAYERS - 1);
    (carried * carried + TOLERANCE_Q8_K * TOLERANCE_Q8_K).sqrt()
}

/// Token ids of the `k` largest logits, most likely first.
fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
    idx.truncate(k);
    idx
}

#[test]
fn the_logits_match_the_oracle_and_the_top_ranking_agrees() {
    let g = gguf();
    let hidden = g.dims.embedding_length as usize;
    let w = ModelWeights::load(&g).expect("weights");
    let m = model(&g);
    let t = m.forward(&embedding(&g), &w, POSITIONS).expect("forward");

    assert_eq!(LOGITS_TOKENS, 1, "reference keeps one row");
    assert_eq!(LOGITS_WIDTH, 128256, "oracle logit width");
    let want = rows(LOGITS);
    assert_eq!(want.len(), LOGITS_WIDTH, "frozen logits are complete");

    // The reference kept only the sampling row, so project that row.
    let last = last_row(&t.result_norm, hidden).to_vec();

    // What the reference quantises here is Q8_K, 256-value blocks, not the
    // 32-value q8_0 the layer matmuls use. Confirmed from llama.cpp's type
    // traits: Q6_K's vec_dot_type is GGML_TYPE_Q8_K. Wider blocks admit a
    // larger outlier ratio, so the assumption is measured rather than carried
    // over from the 32-value case.
    let (eff, worst) = outlier_ratio(&last, 256);
    eprintln!("result_norm Q8_K outlier ratio: effective {eff:.3}, worst block {worst:.3}");

    let got = m.logits(&last, &w).expect("logits");
    assert_eq!(
        got.len(),
        LOGITS_WIDTH,
        "logits are vocabulary width, not hidden width"
    );
    assert_ne!(
        got.len(),
        hidden,
        "a hidden-width result would mean the projection never widened"
    );

    let bound = logits_bound();
    let rel = relative(&got, &want);
    eprintln!(
        "logits: observed relative rms {rel:e}, permitted {bound:e} ({:.1}% used)",
        100.0 * rel / bound
    );

    // Ranking is what step 6 will actually consume, and it can disagree while
    // the rms error looks fine, so it is checked as ids in order and not as a
    // second look at the same magnitudes.
    let top_got = top_k(&got, 5);
    let top_want = top_k(&want, 5);
    eprintln!("top 5 ids, stride {top_got:?}");
    eprintln!("top 5 ids, oracle {top_want:?}");
    for (rank, id) in top_want.iter().enumerate() {
        eprintln!(
            "  rank {rank}: id {id}, stride {:e}, oracle {:e}",
            got[*id], want[*id]
        );
    }

    assert_eq!(
        top_got, top_want,
        "the top 5 token ids disagree with the oracle, in identity or in order"
    );
    assert!(
        eff <= OUTLIER_Q8_K,
        "the Q8_K outlier ratio {eff:.3} breaches the {OUTLIER_Q8_K} the bound assumes, so \
         the logit bound needs a further derivation rather than a wider number"
    );
    assert!(rel <= bound, "logits exceed the bound: {rel:e} > {bound:e}");
}

#[test]
fn layer_weights_advance_with_the_layer() {
    let g = gguf();
    let w = ModelWeights::load(&g).expect("weights");
    assert_eq!(w.layers.len(), g.dims.block_count as usize, "layer count");
    for (n, l) in w.layers.iter().enumerate() {
        assert_eq!(l.index, n, "layer {n} carries the wrong index");
    }

    // Consecutive layers must hold genuinely different tensors, or pinning the
    // index would be undetectable.
    assert_ne!(
        w.layers[0].attn_q.blocks, w.layers[1].attn_q.blocks,
        "layers 0 and 1 share a Q weight"
    );
    assert_ne!(
        w.layers[0].attn_norm, w.layers[1].attn_norm,
        "layers 0 and 1 share a norm weight"
    );
}

#[test]
fn the_final_norm_uses_the_output_norm_weight() {
    // Layer 31's ffn_norm has the same shape, so substituting it produces a
    // full plausible result. Only the values separate them.
    let g = gguf();
    let w = ModelWeights::load(&g).expect("weights");
    let last = &w.layers[N_LAYERS - 1];
    assert_ne!(
        w.output_norm, last.ffn_norm,
        "output_norm equals layer 31's ffn_norm, so the distinction is untestable"
    );
    assert_eq!(w.output_norm.len(), last.ffn_norm.len(), "same shape");
}

#[test]
fn a_mismatched_embedding_length_is_rejected() {
    let g = gguf();
    let w = ModelWeights::load(&g).expect("weights");
    let short = vec![0.0f32; 4096];
    assert!(model(&g).forward(&short, &w, POSITIONS).is_err());
}
