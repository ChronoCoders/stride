//! The RoPE gate: agreement with the llama.cpp oracle, and proof that the
//! pairing convention is the right one.
//!
//! SPEC-FORWARD.md derives the RoPE tolerance from the operation's shape: the
//! rotation is elementwise, so there is no accumulation to grow error. What
//! remains is the input's own error plus one `sin`/`cos` pair, which differ by
//! a few ulp between libm implementations. The ceiling is `2e-5` on
//! `max|a-b| / rms(oracle)`. This stage is fed the oracle's own pre-RoPE
//! tensors, so no input error is inherited and only the trigonometry differs.
//!
//! Values alone cannot prove the pairing, because split-half rotation produces
//! a tensor of the same shape and magnitude. The gate therefore also shows that
//! split-half fails it.

#[path = "data/rope_reference.rs"]
mod rope_reference;

use std::path::Path;

use rope_reference::{
    K_POST, K_POST_HEAD_DIM, K_POST_HEADS, K_PRE, K_PRE_HEAD_DIM, K_PRE_HEADS, POSITIONS, PROMPT,
    Q_POST, Q_POST_HEAD_DIM, Q_POST_HEADS, Q_PRE, Q_PRE_HEAD_DIM, Q_PRE_HEADS,
};
use stride_forward::rope::{DIM_COUNT_KEY, FREQ_BASE_KEY};
use stride_forward::{ForwardError, Rope};
use stride_gguf::Gguf;

/// SPEC-FORWARD.md, RoPE row: elementwise, so a few ulp of `sin`/`cos`.
const TOLERANCE: f32 = 2e-5;

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate checks RoPE against a llama.cpp oracle dump and is mandatory: its\n\
             absence is a failure, never a skip, because a run that quietly omits it looks\n\
             identical to one that passed it.\n\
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

fn rope_of(g: &Gguf) -> Rope {
    let freq_base = g.meta_f32(FREQ_BASE_KEY).expect("rope freq_base in the gguf");
    let n_dims = g.meta_u32(DIM_COUNT_KEY).expect("rope dimension count") as usize;
    Rope::new(freq_base, n_dims).expect("rope parameters")
}

/// Compares elementwise, reporting head and position of the worst element.
fn compare(tensor: &str, got: &[f32], want: &[f32], head_dim: usize, n_heads: usize) -> f32 {
    assert_eq!(got.len(), want.len(), "{tensor}: length");
    let rms = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>()
        / want.len() as f64)
        .sqrt() as f32;
    assert!(rms > 0.0, "{tensor}: oracle tensor is all zero");

    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{tensor}: element {i} is not finite: {g}");
        if (g - w).abs() > worst {
            worst = (g - w).abs();
            at = i;
        }
    }
    let rel = worst / rms;
    eprintln!("{tensor}: observed relative error {rel:e}, permitted {TOLERANCE:e}");
    let token = at / (n_heads * head_dim);
    let head = (at % (n_heads * head_dim)) / head_dim;
    assert!(
        rel <= TOLERANCE,
        "{tensor} exceeds tolerance\n  prompt: {PROMPT:?}\n  flat index: {at}\n  \
         token/position: {token}\n  head: {head}\n  element within head: {}\n  \
         got:  {:e}\n  want: {:e}\n  absolute error: {:e}\n  relative error: {rel:e}\n  \
         permitted: {TOLERANCE:e}",
        at % head_dim,
        got[at],
        want[at],
        worst
    );
    rel
}

fn rotated(g: &Gguf, pre: &[&str], head_dim: usize, n_heads: usize) -> Vec<f32> {
    let mut x = rows(pre);
    rope_of(g)
        .apply(&mut x, head_dim, n_heads, POSITIONS)
        .expect("apply rope");
    x
}

#[test]
fn rotation_preserves_the_shape() {
    // A rotation changes values, never the layout. If the oracle's post-RoPE
    // shape differed from its pre-RoPE shape the comparison would be aligning
    // two different things.
    assert_eq!(Q_PRE_HEAD_DIM, Q_POST_HEAD_DIM, "Q head width");
    assert_eq!(Q_PRE_HEADS, Q_POST_HEADS, "Q head count");
    assert_eq!(K_PRE_HEAD_DIM, K_POST_HEAD_DIM, "K head width");
    assert_eq!(K_PRE_HEADS, K_POST_HEADS, "K head count");
    assert_eq!(Q_PRE_HEADS, 32, "Q heads");
    assert_eq!(K_PRE_HEADS, 8, "K heads");
}

#[test]
fn q_matches_the_oracle() {
    let g = gguf();
    let got = rotated(&g, Q_PRE, Q_PRE_HEAD_DIM, Q_PRE_HEADS);
    compare("Qcur-0 rope", &got, &rows(Q_POST), Q_PRE_HEAD_DIM, Q_PRE_HEADS);
}

#[test]
fn k_matches_the_oracle() {
    // K has 8 heads where Q has 32. A head-indexing error can show in one and
    // not the other, so they are compared separately rather than concatenated.
    let g = gguf();
    let got = rotated(&g, K_PRE, K_PRE_HEAD_DIM, K_PRE_HEADS);
    compare("Kcur-0 rope", &got, &rows(K_POST), K_PRE_HEAD_DIM, K_PRE_HEADS);
}

#[test]
fn both_positions_are_compared_and_position_one_actually_rotates() {
    // Position 0 has theta = 0 for every pair, so the rotation is the identity
    // and a position bug hides completely. Position 1 must differ from its
    // input, or the comparison at position 0 is proving nothing.
    let pre = rows(Q_PRE);
    let post = rows(Q_POST);
    let per_token = Q_PRE_HEADS * Q_PRE_HEAD_DIM;

    assert_eq!(POSITIONS, &[0, 1], "the fixed prompt's positions");
    assert_eq!(pre[..per_token], post[..per_token], "position 0 must be identity");
    assert_ne!(
        pre[per_token..],
        post[per_token..],
        "position 1 is unchanged, so the position index is not reaching the angle"
    );
}

#[test]
fn split_half_pairing_fails_the_gate() {
    // The gate's power to tell the two conventions apart is demonstrated, not
    // assumed. Rotating j with j + n_dims/2 has the right shape and a similar
    // magnitude, and must still be rejected.
    let g = gguf();
    let rope = rope_of(&g);
    let n_dims = rope.n_dims();
    let mut x = rows(Q_PRE);
    let want = rows(Q_POST);

    let per_token = Q_PRE_HEADS * Q_PRE_HEAD_DIM;
    for (t, &position) in POSITIONS.iter().enumerate() {
        let cache = rope.angles(position);
        for h in 0..Q_PRE_HEADS {
            let base = t * per_token + h * Q_PRE_HEAD_DIM;
            for j in 0..n_dims / 2 {
                let (cos, sin) = (cache[2 * j], cache[2 * j + 1]);
                let (lo, hi) = (base + j, base + j + n_dims / 2);
                let (x0, x1) = (x[lo], x[hi]);
                x[lo] = x0 * cos - x1 * sin;
                x[hi] = x0 * sin + x1 * cos;
            }
        }
    }

    let rms = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>()
        / want.len() as f64)
        .sqrt() as f32;
    let worst = x
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst / rms > TOLERANCE,
        "split-half pairing passed the gate, so the gate cannot tell the conventions apart"
    );
}

#[test]
fn rotation_stays_within_a_head() {
    // Rotating one head must leave every other head untouched. A pair offset
    // that crossed a head boundary would disturb a neighbour.
    let g = gguf();
    let rope = rope_of(&g);
    let head_dim = Q_PRE_HEAD_DIM;
    let n_heads = 4;

    let mut x = vec![0.0f32; n_heads * head_dim];
    for (i, v) in x.iter_mut().enumerate() {
        *v = if i < head_dim { (i % 13) as f32 + 1.0 } else { 0.0 };
    }
    rope.apply(&mut x, head_dim, n_heads, &[1]).expect("apply");

    assert!(
        x[head_dim..].iter().all(|v| *v == 0.0),
        "rotation of the first head disturbed a later head"
    );
    assert!(
        x[..head_dim].iter().any(|v| *v != 0.0),
        "the first head was not rotated at all"
    );
}

#[test]
fn the_rotation_direction_is_not_flipped() {
    // A flipped sign produces the same magnitudes, so magnitude cannot detect
    // it. Take a pair whose values are known and check the signed result.
    let rope = Rope::new(500000.0, 128).expect("rope");
    let mut x = vec![0.0f32; 128];
    x[0] = 1.0;
    x[1] = 0.0;
    rope.apply(&mut x, 128, 1, &[1]).expect("apply");

    // theta for pair 0 at position 1 is exactly 1 radian.
    let (cos1, sin1) = (1.0f32.cos(), 1.0f32.sin());
    assert!((x[0] - cos1).abs() < 1e-6, "x0 should be cos(1), got {}", x[0]);
    assert!(
        (x[1] - sin1).abs() < 1e-6,
        "x1 should be +sin(1), got {}; a flipped sign would give -sin(1)",
        x[1]
    );
    assert!(x[1] > 0.0, "the rotation direction is inverted");
}

#[test]
fn parameters_come_from_the_file() {
    let g = gguf();
    assert_eq!(g.meta_f32(FREQ_BASE_KEY), Some(500000.0), "freq_base");
    assert_eq!(g.meta_u32(DIM_COUNT_KEY), Some(128), "rope dimension count");

    // A hardcoded base would still match this file. Changing it must change the
    // angles, or the value read from the file is being ignored.
    let a = Rope::new(500000.0, 128).expect("rope").angles(1);
    let b = Rope::new(10000.0, 128).expect("rope").angles(1);
    assert_ne!(a, b, "freq_base does not affect the angles");
}

#[test]
fn a_tail_beyond_the_rotary_count_is_left_alone() {
    // ggml copies elements at or past n_dims through unchanged. Llama 3 has
    // n_dims equal to the head width so no tail arises, but the behaviour is
    // pinned so a future model with a partial rotation does not silently rotate
    // its tail.
    let rope = Rope::new(500000.0, 4).expect("rope");
    let mut x = vec![1.0f32; 8];
    rope.apply(&mut x, 8, 1, &[1]).expect("apply");
    assert_eq!(&x[4..], &[1.0, 1.0, 1.0, 1.0], "the tail was rotated");
    assert_ne!(&x[..4], &[1.0, 1.0, 1.0, 1.0], "the head was not rotated");
}

#[test]
fn bad_parameters_are_rejected() {
    assert_eq!(
        Rope::new(500000.0, 0).err(),
        Some(ForwardError::RopeDims { n_dims: 0 })
    );
    assert_eq!(
        Rope::new(500000.0, 127).err(),
        Some(ForwardError::RopeDims { n_dims: 127 })
    );
    assert_eq!(
        Rope::new(0.0, 128).err(),
        Some(ForwardError::RopeFreqBase { freq_base: 0.0 })
    );

    let rope = Rope::new(500000.0, 128).expect("rope");
    let mut small = vec![0.0f32; 64];
    assert_eq!(
        rope.apply(&mut small, 64, 1, &[0]),
        Err(ForwardError::RopeHeadDim {
            head_dim: 64,
            n_dims: 128
        })
    );
}
