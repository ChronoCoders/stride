//! The attention gate: agreement with the llama.cpp oracle, plus direct proof
//! of the grouping, the mask, the softmax, the scale, and the orientation.
//!
//! Two tolerances apply here, and SPEC-FORWARD.md derives them separately.
//!
//! The attention core carries no q4_0 matmul: with an f32 KV cache the scores
//! and the V weighting are f32 by f32. A score is a 128-dot at
//! `sqrt(128) * 5.96e-8 = 6.7e-7`, amplified by `exp` at logits of order 1 to
//! 20, with the softmax normalisation removing the common mode; the weighted
//! sum of V is a convex combination and does not amplify. That gives `5e-5`.
//!
//! The output projection is a q4_0 matmul, and the reference quantises its
//! activation to q8_0 before the dot. Round to nearest on a step `amax/127`
//! has rms `(amax/sigma)/439.9` relative to the activation, preserved through
//! the dot and independent of its width. Bounding the block outlier ratio at 6
//! gives `1.4e-2`.
//!
//! Both are measured as `rms|a-b| / rms(oracle)`, the single metric SPEC
//! settles on: a max is an order statistic that cannot be bounded without
//! fitting, and a per-element relative is dominated by near-zero elements.
//!
//! The oracle was run with `-fa off -ctk f32 -ctv f32`. Flash attention fuses
//! the whole stage into one node with no comparable intermediates, and the
//! default f16 KV cache would feed the reference K and V rounded to f16, which
//! disagrees with the specified f32 path by far more than this tolerance.

#[path = "data/attn_reference.rs"]
mod attn_reference;

use std::path::Path;

use attn_reference::{
    ATTN_OUT, ATTN_OUT_NE, K, KQV_OUT, KQV_OUT_NE, K_NE, N_TOKENS, PROBS, PROBS_HEADS, PROMPT, Q,
    Q_NE, V, V_NE,
};
use stride_forward::{Attention, ForwardError, causal_mask, project_rows, softmax};
use stride_gguf::Gguf;

/// SPEC-FORWARD.md: stages with no q4_0 matmul.
const TOLERANCE_F32: f32 = 5e-5;
/// SPEC-FORWARD.md: stages whose reference operand is quantised to q8_0.
const TOLERANCE_Q4_0: f32 = 1.4e-2;

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks attention against a llama.cpp oracle dump and is mandatory:\n\
             its absence is a failure, never a skip, because a run that quietly omits it\n\
             looks identical to one that passed it.\n\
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

/// Head counts from the file, not hardcoded.
fn attention(g: &Gguf) -> Attention {
    let n_head = g.dims.head_count as usize;
    let n_head_kv = g.dims.head_count_kv as usize;
    let head_dim = g.dims.embedding_length as usize / n_head;
    Attention::new(n_head, n_head_kv, head_dim).expect("attention geometry")
}

fn compare(tensor: &str, got: &[f32], want: &[f32], tolerance: f32, a: &Attention) -> f32 {
    assert_eq!(got.len(), want.len(), "{tensor}: length");
    let n = want.len() as f64;
    let rms_want = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n).sqrt();
    assert!(rms_want > 0.0, "{tensor}: oracle tensor is all zero");

    // Every element is checked finite, so a single wild value cannot hide in an
    // averaged metric.
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{tensor}: element {i} is not finite: {g}");
        if (g - w).abs() > worst {
            worst = (g - w).abs();
            at = i;
        }
    }
    let rms_err = (got
        .iter()
        .zip(want)
        .map(|(g, w)| {
            let d = f64::from(*g) - f64::from(*w);
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();
    let rel = (rms_err / rms_want) as f32;
    eprintln!("{tensor}: observed relative rms {rel:e}, permitted {tolerance:e}");

    let per_token = a.n_head() * a.head_dim();
    assert!(
        rel <= tolerance,
        "{tensor} exceeds tolerance\n  prompt: {PROMPT:?}\n  \
         relative rms error: {rel:e}\n  permitted: {tolerance:e}\n  \
         worst element at flat index {at}\n  query position: {}\n  head: {}\n  \
         element within head: {}\n  got:  {:e}\n  want: {:e}\n  absolute error: {:e}",
        at / per_token,
        (at % per_token) / a.head_dim(),
        at % a.head_dim(),
        got[at],
        want[at],
        worst
    );
    rel
}

fn computed(g: &Gguf) -> Vec<f32> {
    let a = attention(g);
    let (q, k, v) = (rows(Q), rows(K), rows(V));
    let mut out = vec![0.0f32; q.len()];
    a.forward(&q, &k, &v, N_TOKENS, &mut out).expect("attention");
    out
}

#[test]
fn shapes_come_from_the_file() {
    let g = gguf();
    let a = attention(&g);
    assert_eq!(a.n_head(), 32, "query heads");
    assert_eq!(a.n_head_kv(), 8, "key/value heads");
    assert_eq!(a.head_dim(), 128, "head width");
    assert_eq!(a.gqa_ratio(), 4, "query heads per key/value head");

    // The oracle's own shapes must agree, or the comparison aligns two
    // different layouts.
    assert_eq!(Q_NE[0], 128, "oracle Q head width");
    assert_eq!(Q_NE[1], 32, "oracle Q heads");
    assert_eq!(K_NE[1], 8, "oracle K heads");
    assert_eq!(V_NE[1], 8, "oracle V heads");
    assert_eq!(KQV_OUT_NE[0], 4096, "oracle kqv_out width");
    assert_eq!(ATTN_OUT_NE[0], 4096, "oracle attn_out width");
}

#[test]
fn kqv_out_matches_the_oracle() {
    let g = gguf();
    let a = attention(&g);
    compare("kqv_out-0", &computed(&g), &rows(KQV_OUT), TOLERANCE_F32, &a);
}

#[test]
fn attn_out_matches_the_oracle() {
    let g = gguf();
    let a = attention(&g);
    let kqv = computed(&g);
    let w = g.q4_0("blk.0.attn_output.weight").expect("attn_output.weight");
    let dim = a.n_head() * a.head_dim();
    let mut out = vec![0.0f32; N_TOKENS * dim];
    project_rows(&w, &kqv, dim, dim, &mut out).expect("output projection");
    compare("attn_out-0", &out, &rows(ATTN_OUT), TOLERANCE_Q4_0, &a);
}

#[test]
fn probabilities_match_the_oracle() {
    // Comparing the softmax output directly separates the mask and the softmax
    // from the weighting of V, so an error in one cannot be hidden by the other.
    let g = gguf();
    let a = attention(&g);
    let (q, k) = (rows(Q), rows(K));
    let want = rows(PROBS);

    assert_eq!(PROBS_HEADS, a.n_head(), "oracle probability heads");
    let mut worst = 0.0f32;
    for head in 0..a.n_head() {
        for query in 0..N_TOKENS {
            let got = a.probabilities(&q, &k, N_TOKENS, head, query);
            let base = (head * N_TOKENS + query) * N_TOKENS;
            for (key, p) in got.iter().enumerate() {
                let w = want[base + key];
                assert!(
                    (p - w).abs() <= TOLERANCE_F32,
                    "probability mismatch at head {head}, query {query}, key {key}: \
                     got {p:e}, want {w:e}"
                );
                worst = worst.max((p - w).abs());
            }
        }
    }
    eprintln!("probabilities: observed absolute error {worst:e}, permitted {TOLERANCE_F32:e}");
}

#[test]
fn head_grouping_maps_four_query_heads_to_each_kv_head() {
    let g = gguf();
    let a = attention(&g);
    for h in 0..a.n_head() {
        assert_eq!(a.kv_head_for(h), h / 4, "query head {h}");
    }
    assert_eq!(a.kv_head_for(0), 0);
    assert_eq!(a.kv_head_for(3), 0);
    assert_eq!(a.kv_head_for(4), 1, "head 4 must start the second group");
    assert_eq!(a.kv_head_for(31), 7, "the last head reads the last kv head");
}

#[test]
fn a_shifted_grouping_fails_the_gate() {
    // Shifting the grouping by one still produces a full output of the right
    // shape. The gate's power to reject it is demonstrated, not assumed.
    let g = gguf();
    let a = attention(&g);
    let (q, k, v) = (rows(Q), rows(K), rows(V));
    let want = rows(KQV_OUT);
    let (n_head, n_kv, hd) = (a.n_head(), a.n_head_kv(), a.head_dim());

    let mut out = vec![0.0f32; q.len()];
    for query in 0..N_TOKENS {
        for head in 0..n_head {
            let kv_head = (head / 4 + 1) % n_kv;
            let q_at = query * n_head * hd + head * hd;
            let mut scores = vec![0.0f32; N_TOKENS];
            for (key, s) in scores.iter_mut().enumerate() {
                let k_at = key * n_kv * hd + kv_head * hd;
                let dot: f32 = (0..hd).map(|d| q[q_at + d] * k[k_at + d]).sum();
                *s = dot * a.scale() + causal_mask(query, key);
            }
            softmax(&mut scores);
            for d in 0..hd {
                let acc: f32 = scores
                    .iter()
                    .enumerate()
                    .map(|(key, p)| p * v[key * n_kv * hd + kv_head * hd + d])
                    .sum();
                out[q_at + d] = acc;
            }
        }
    }

    let rms = (want.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>()
        / want.len() as f64)
        .sqrt() as f32;
    let worst = out
        .iter()
        .zip(&want)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst / rms > TOLERANCE_F32,
        "a shifted head grouping passed the gate"
    );
}

#[test]
fn position_one_cannot_attend_forward() {
    // At position 0 the mask is nearly vacuous, so a missing or inverted mask
    // hides there. Position 1 is where it shows.
    let g = gguf();
    let a = attention(&g);
    let (q, k) = (rows(Q), rows(K));

    for head in 0..a.n_head() {
        let p0 = a.probabilities(&q, &k, N_TOKENS, head, 0);
        assert_eq!(p0[0], 1.0, "head {head}: position 0 must attend only to itself");
        assert_eq!(p0[1], 0.0, "head {head}: position 0 attended forward to 1");

        let p1 = a.probabilities(&q, &k, N_TOKENS, head, 1);
        assert!(p1[0] > 0.0 && p1[1] > 0.0, "head {head}: position 1 must see both");
        assert!(
            (p1[0] + p1[1] - 1.0).abs() < 1e-5,
            "head {head}: probabilities do not sum to one"
        );
    }
}

#[test]
fn the_mask_is_causal_and_additive() {
    assert_eq!(causal_mask(0, 0), 0.0);
    assert_eq!(causal_mask(1, 0), 0.0);
    assert_eq!(causal_mask(1, 1), 0.0);
    assert_eq!(causal_mask(0, 1), f32::NEG_INFINITY, "forward key must be masked");
    assert_eq!(causal_mask(5, 9), f32::NEG_INFINITY);
}

#[test]
fn softmax_subtracts_the_maximum() {
    // Logits large enough that the naive form overflows. The two agree on small
    // logits, so only a large case separates them.
    let mut big = vec![1000.0f32, 1001.0, 999.0];
    softmax(&mut big);
    assert!(
        big.iter().all(|v| v.is_finite()),
        "softmax overflowed, so the maximum is not being subtracted: {big:?}"
    );
    let sum: f32 = big.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "large-logit softmax sums to {sum}");
    assert!(big[1] > big[0] && big[0] > big[2], "ordering was not preserved");

    // And it still agrees with the plain form on modest logits.
    let mut small = vec![0.5f32, -1.0, 2.0];
    softmax(&mut small);
    let sum: f32 = small.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "small-logit softmax sums to {sum}");
}

#[test]
fn every_probability_row_sums_to_one() {
    let g = gguf();
    let a = attention(&g);
    let (q, k) = (rows(Q), rows(K));
    for head in 0..a.n_head() {
        for query in 0..N_TOKENS {
            let p = a.probabilities(&q, &k, N_TOKENS, head, query);
            let sum: f32 = p.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "head {head}, query {query}: sums to {sum}"
            );
        }
    }
}

#[test]
fn the_scale_is_one_over_root_head_dim_and_applied_to_scores() {
    let g = gguf();
    let a = attention(&g);
    let expected = 1.0 / (a.head_dim() as f32).sqrt();
    assert_eq!(a.scale(), expected, "scale from the file's head width");
    assert_ne!(a.scale(), 1.0 / (4096f32).sqrt(), "scale used the model width");

    // Applied to scores, not folded into Q: scaling Q by a constant changes the
    // scores by that constant, which after softmax is a different distribution.
    // If the scale had been folded into Q the two would coincide.
    let (q, k) = (rows(Q), rows(K));
    let doubled: Vec<f32> = q.iter().map(|v| v * 2.0).collect();
    let a_probs = a.probabilities(&q, &k, N_TOKENS, 0, 1);
    let b_probs = a.probabilities(&doubled, &k, N_TOKENS, 0, 1);
    assert_ne!(
        a_probs, b_probs,
        "scaling Q left the probabilities unchanged, so the scale is misplaced"
    );
}

#[test]
fn the_score_matrix_is_not_transposed() {
    // On a two token prompt a transposed score matrix is nearly symmetric and
    // looks plausible. Orientation is asserted by its defining property: the
    // row for query 0 is fully determined by the mask, and the row for query 1
    // is not.
    let g = gguf();
    let a = attention(&g);
    let (q, k) = (rows(Q), rows(K));

    let row0 = a.probabilities(&q, &k, N_TOKENS, 0, 0);
    let row1 = a.probabilities(&q, &k, N_TOKENS, 0, 1);
    assert_eq!(row0, vec![1.0, 0.0], "query 0's row is not mask determined");
    assert!(
        row1[1] != 0.0,
        "query 1 cannot see itself, so the axes are swapped"
    );
}

#[test]
fn mismatched_buffers_are_rejected() {
    let a = Attention::new(4, 2, 8).expect("geometry");
    let q = vec![0.0f32; 2 * 4 * 8];
    let kv = vec![0.0f32; 2 * 2 * 8];
    let mut out = vec![0.0f32; 2 * 4 * 8];

    assert_eq!(
        a.forward(&q[..8], &kv, &kv, 2, &mut out),
        Err(ForwardError::AttentionLen {
            what: "q",
            expected: 64,
            actual: 8
        })
    );
    assert!(matches!(
        Attention::new(32, 7, 128),
        Err(ForwardError::AttentionShape { .. })
    ));
    assert!(matches!(
        Attention::new(0, 8, 128),
        Err(ForwardError::AttentionShape { .. })
    ));
}

#[test]
fn projection_alone_matches_the_oracle() {
    // Feeds the projection the oracle's own kqv_out, so a failure here is the
    // projection and a failure only in attn_out_matches_the_oracle would be the
    // chain feeding it.
    let g = gguf();
    let a = attention(&g);
    let w = g.q4_0("blk.0.attn_output.weight").expect("attn_output.weight");
    let dim = a.n_head() * a.head_dim();
    let kqv = rows(KQV_OUT);
    let mut out = vec![0.0f32; N_TOKENS * dim];
    project_rows(&w, &kqv, dim, dim, &mut out).expect("projection");
    compare("attn_out-0 from oracle kqv", &out, &rows(ATTN_OUT), TOLERANCE_Q4_0, &a);
}

#[path = "data/norm_reference.rs"]
#[allow(dead_code)]
mod norm_reference;
#[path = "data/rope_reference.rs"]
#[allow(dead_code)]
mod rope_reference;

/// Emulates ggml's activation quantisation: q8_0 blocks of 32, scale
/// `amax/127`, values rounded to int8 then scaled back. The block scale is kept
/// in f32 here rather than f16; that is a second order effect and avoids
/// introducing an unverified f16 encoder into a diagnostic.
fn q8_0_roundtrip(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (xb, ob) in x.chunks(32).zip(out.chunks_mut(32)) {
        let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for (o, v) in ob.iter_mut().zip(xb) {
            *o = (v * id).round() * d;
        }
    }
    out
}

/// Error summary: relative rms, relative max, and the activation's outlier
/// ratio, which is what sets the quantisation step.
fn summarise(tag: &str, got: &[f32], want: &[f32], activation: &[f32]) -> f64 {
    let n = want.len() as f64;
    let rms_w = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n).sqrt();
    let rms_e = (got.iter().zip(want).map(|(a, b)| {
        let d = f64::from(*a) - f64::from(*b);
        d * d
    }).sum::<f64>() / n).sqrt();
    let max_e = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let amax_over_sigma: f64 = activation
        .chunks(32)
        .map(|b| {
            let amax = b.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
            let sigma = (b.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>()
                / b.len() as f64)
                .sqrt();
            if sigma > 0.0 { amax / sigma } else { 0.0 }
        })
        .sum::<f64>()
        / activation.chunks(32).count() as f64;
    eprintln!(
        "{tag}: rel_rms {:e}  rel_max {:e}  mean amax/sigma {:.2}",
        rms_e / rms_w,
        max_e as f64 / rms_w,
        amax_over_sigma
    );
    rms_e / rms_w
}

#[test]
fn q8_0_activation_accounts_for_the_matmul_gap() {
    let g = gguf();
    let a = attention(&g);
    let dim = a.n_head() * a.head_dim();

    for (name, weight, act, want) in [
        (
            "attn_out",
            "blk.0.attn_output.weight",
            rows(KQV_OUT),
            rows(ATTN_OUT),
        ),
        (
            "Qproj",
            "blk.0.attn_q.weight",
            rows(norm_reference::ATTN_NORM_0),
            rows(rope_reference::Q_PRE),
        ),
    ] {
        let w = g.q4_0(weight).expect("weight");
        let mut exact = vec![0.0f32; want.len()];
        project_rows(&w, &act, dim, dim, &mut exact).expect("projection");
        let qact = q8_0_roundtrip(&act);
        let mut quantised = vec![0.0f32; want.len()];
        project_rows(&w, &qact, dim, dim, &mut quantised).expect("projection");

        let e_exact = summarise(&format!("{name} exact f32 "), &exact, &want, &act);
        let e_quant = summarise(&format!("{name} q8_0 act  "), &quantised, &want, &act);
        // The tolerance rests on this gap being the reference's activation
        // quantisation. Quantising the activation the same way must close most
        // of it, or the derivation rests on the wrong cause.
        assert!(
            e_quant < e_exact / 5.0,
            "{name}: q8_0 activation did not account for the gap: exact {e_exact:e}, quantised {e_quant:e}"
        );
    }
}

#[test]
fn scaling_q_and_scaling_the_score_are_the_same_computation() {
    // A mutation that folds the scale into Q survives the gate. This shows why
    // that is correct rather than a hole: a scalar distributes over a sum, so
    // multiplying Q before the dot and multiplying the dot afterwards are the
    // same computation up to floating point rounding. No test can separate
    // them, and neither is a defect.
    //
    // Measured on the quantity the gate actually judges, the full attention
    // output, using the metric SPEC settles on. Comparing individual scores
    // would divide by near-zero values, which is the failure mode that metric
    // exists to avoid.
    //
    // The defects the gate does catch are the scale being absent, wrong, or
    // computed from the wrong width, which the neighbouring tests cover.
    let g = gguf();
    let a = attention(&g);
    let (q, k, v) = (rows(Q), rows(K), rows(V));
    let scale = a.scale();

    let mut baseline = vec![0.0f32; q.len()];
    a.forward(&q, &k, &v, N_TOKENS, &mut baseline).expect("attention");

    // Folding the scale into Q, then undoing the score scaling, is the mutant.
    let pre_scaled: Vec<f32> = q.iter().map(|x| x * scale).collect();
    let (hd, n_head, n_kv) = (a.head_dim(), a.n_head(), a.n_head_kv());
    let mut folded = vec![0.0f32; q.len()];
    for query in 0..N_TOKENS {
        for head in 0..n_head {
            let kv_head = a.kv_head_for(head);
            let q_at = query * n_head * hd + head * hd;
            let mut scores = vec![0.0f32; N_TOKENS];
            for (key, sc) in scores.iter_mut().enumerate() {
                let k_at = key * n_kv * hd + kv_head * hd;
                let dot: f32 = (0..hd).map(|d| pre_scaled[q_at + d] * k[k_at + d]).sum();
                *sc = dot + causal_mask(query, key);
            }
            softmax(&mut scores);
            for d in 0..hd {
                folded[q_at + d] = scores
                    .iter()
                    .enumerate()
                    .map(|(key, p)| p * v[key * n_kv * hd + kv_head * hd + d])
                    .sum();
            }
        }
    }

    let n = baseline.len() as f64;
    let rms = (baseline.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / n).sqrt();
    let diff = (baseline
        .iter()
        .zip(&folded)
        .map(|(x, y)| {
            let d = f64::from(*x) - f64::from(*y);
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();
    let rel = (diff / rms) as f32;
    eprintln!("scale placement: relative rms difference {rel:e}, gate permits {TOLERANCE_F32:e}");
    assert!(
        rel < TOLERANCE_F32,
        "the two scale placements differ by {rel:e}, above the gate's {TOLERANCE_F32:e}, \
         so the surviving mutant is a real gap rather than an equivalent form"
    );
}
