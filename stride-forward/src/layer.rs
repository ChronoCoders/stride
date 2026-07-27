//! One transformer layer, composed from the stages already built.
//!
//! Nothing here reimplements a stage. What this module contributes is wiring,
//! and wiring is what fails silently: a dropped residual, a residual reading
//! the wrong source, a norm on the residual path instead of the branch, or a
//! weight taken from the neighbouring layer. Every one of those leaves the
//! shapes intact and the magnitudes plausible.

use stride_gguf::{Gguf, GgufError, QTensor};

use crate::{Attention, FeedForward, ForwardError, Rope, linear, rms_norm_rows};

/// The weights one layer needs, all drawn from the same block index.
pub struct LayerWeights<'a> {
    pub index: usize,
    pub attn_norm: Vec<f32>,
    pub attn_q: QTensor<'a>,
    pub attn_k: QTensor<'a>,
    pub attn_v: QTensor<'a>,
    pub attn_output: QTensor<'a>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: QTensor<'a>,
    pub ffn_up: QTensor<'a>,
    pub ffn_down: QTensor<'a>,
}

impl<'a> LayerWeights<'a> {
    /// Loads every tensor for block `index`.
    ///
    /// The index is applied once, here, so a layer cannot end up holding a
    /// mixture of blocks: either all of these names resolve for the same block
    /// or the load fails.
    pub fn load(gguf: &'a Gguf, index: usize) -> Result<Self, GgufError> {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        Ok(LayerWeights {
            index,
            attn_norm: gguf.f32_tensor(&name("attn_norm.weight"))?.1,
            attn_q: gguf.q4_0(&name("attn_q.weight"))?,
            attn_k: gguf.q4_0(&name("attn_k.weight"))?,
            attn_v: gguf.q4_0(&name("attn_v.weight"))?,
            attn_output: gguf.q4_0(&name("attn_output.weight"))?,
            ffn_norm: gguf.f32_tensor(&name("ffn_norm.weight"))?.1,
            ffn_gate: gguf.q4_0(&name("ffn_gate.weight"))?,
            ffn_up: gguf.q4_0(&name("ffn_up.weight"))?,
            ffn_down: gguf.q4_0(&name("ffn_down.weight"))?,
        })
    }
}

/// Every tensor a layer produces, kept so each can be checked rather than only
/// the layer's output.
pub struct LayerTrace {
    pub attn_norm: Vec<f32>,
    pub q_pre: Vec<f32>,
    pub k_pre: Vec<f32>,
    pub v: Vec<f32>,
    pub q_post: Vec<f32>,
    pub k_post: Vec<f32>,
    pub kqv_out: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub ffn_inp: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub l_out: Vec<f32>,
}

/// One layer's geometry and parameters.
pub struct Layer {
    hidden: usize,
    eps: f32,
    attention: Attention,
    rope: Rope,
    ffn: FeedForward,
}

impl Layer {
    pub fn new(hidden: usize, eps: f32, attention: Attention, rope: Rope, ffn: FeedForward) -> Self {
        Layer {
            hidden,
            eps,
            attention,
            rope,
            ffn,
        }
    }

    pub fn attention(&self) -> &Attention {
        &self.attention
    }

    pub fn ffn(&self) -> &FeedForward {
        &self.ffn
    }

    pub fn rope(&self) -> &Rope {
        &self.rope
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Runs the layer, returning every intermediate.
    ///
    /// The two residuals are the load-bearing wiring. `ffn_inp` adds the
    /// layer's own input to the attention branch, and `l_out` adds `ffn_inp`,
    /// not the input again: the branches accumulate rather than each starting
    /// from the same place. Both norms feed their branch only, leaving the
    /// residual path untouched, which is what makes this pre-norm.
    pub fn forward(
        &self,
        x: &[f32],
        w: &LayerWeights,
        positions: &[u32],
    ) -> Result<LayerTrace, ForwardError> {
        let n_tokens = positions.len();
        if x.len() != n_tokens * self.hidden {
            return Err(ForwardError::OutputLen {
                expected: n_tokens * self.hidden,
                actual: x.len(),
            });
        }
        let (n_head, n_kv, head_dim) = (
            self.attention.n_head(),
            self.attention.n_head_kv(),
            self.attention.head_dim(),
        );

        let mut attn_norm = vec![0.0f32; x.len()];
        rms_norm_rows(x, &w.attn_norm, self.eps, self.hidden, &mut attn_norm)?;

        let mut q_pre = vec![0.0f32; n_tokens * n_head * head_dim];
        let mut k_pre = vec![0.0f32; n_tokens * n_kv * head_dim];
        let mut v = vec![0.0f32; n_tokens * n_kv * head_dim];
        linear::project_rows(&w.attn_q, &attn_norm, self.hidden, n_head * head_dim, &mut q_pre)?;
        linear::project_rows(&w.attn_k, &attn_norm, self.hidden, n_kv * head_dim, &mut k_pre)?;
        linear::project_rows(&w.attn_v, &attn_norm, self.hidden, n_kv * head_dim, &mut v)?;

        // V is never rotated.
        let mut q_post = q_pre.clone();
        let mut k_post = k_pre.clone();
        self.rope.apply(&mut q_post, head_dim, n_head, positions)?;
        self.rope.apply(&mut k_post, head_dim, n_kv, positions)?;

        let mut kqv_out = vec![0.0f32; q_post.len()];
        self.attention
            .forward(&q_post, &k_post, &v, n_tokens, &mut kqv_out)?;

        let mut attn_out = vec![0.0f32; x.len()];
        linear::project_rows(
            &w.attn_output,
            &kqv_out,
            n_head * head_dim,
            self.hidden,
            &mut attn_out,
        )?;

        let ffn_inp: Vec<f32> = x.iter().zip(&attn_out).map(|(a, b)| a + b).collect();

        let mut ffn_norm = vec![0.0f32; ffn_inp.len()];
        rms_norm_rows(&ffn_inp, &w.ffn_norm, self.eps, self.hidden, &mut ffn_norm)?;

        let mut ffn_out = vec![0.0f32; ffn_inp.len()];
        self.ffn.forward(
            &ffn_norm,
            &w.ffn_gate,
            &w.ffn_up,
            &w.ffn_down,
            &mut ffn_out,
        )?;

        let l_out: Vec<f32> = ffn_inp.iter().zip(&ffn_out).map(|(a, b)| a + b).collect();

        Ok(LayerTrace {
            attn_norm,
            q_pre,
            k_pre,
            v,
            q_post,
            k_post,
            kqv_out,
            attn_out,
            ffn_inp,
            ffn_norm,
            ffn_out,
            l_out,
        })
    }
}
