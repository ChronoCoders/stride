//! Token-by-token generation against the paged cache.
//!
//! This composes the stages step 4 already verified. It does not reimplement
//! any of them, and in particular `attention.rs` is untouched: `attend_cached`
//! below calls that module's `scale`, `kv_head_for`, `causal_mask` and
//! `softmax`, which are the arithmetic. What differs is only that the keys and
//! values come from pages rather than from a tensor computed this step.
//!
//! The loop structure of `attend_cached` does mirror `Attention::forward`, and
//! mirrored code can drift. That is precisely what the two-pass equivalence
//! gate exists to catch: it compares the cached logits against the uncached
//! logits exactly, with no tolerance to absorb a divergence, so any drift
//! between the two loops fails the gate rather than hiding in it.
//!
//! Nothing here allocates. Every buffer is reserved in `Decoder::new`.

use crate::cache::KvCache;
use crate::ffn::FfnScratch;
use crate::{
    Attention, ForwardError, Model, ModelWeights, Unembedding, causal_mask, linear, rms_norm_rows,
    softmax,
};

/// Attention for one query token at `position` against `n_keys` cached keys.
///
/// The query is a single token, so its offset is by head alone, but the causal
/// mask is evaluated at the token's **absolute** position. Those two are the
/// same number only at position 0, which is why a decoder that is only ever
/// tested on the first token cannot see the difference.
#[allow(clippy::too_many_arguments)]
pub fn attend_cached(
    a: &Attention,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    position: usize,
    n_keys: usize,
    scores: &mut [f32],
    out: &mut [f32],
) -> Result<(), ForwardError> {
    let (n_head, n_kv, head_dim) = (a.n_head(), a.n_head_kv(), a.head_dim());
    for (what, actual, expected) in [
        ("cached q", q.len(), n_head * head_dim),
        ("cached k", k.len(), n_keys * n_kv * head_dim),
        ("cached v", v.len(), n_keys * n_kv * head_dim),
        ("cached out", out.len(), n_head * head_dim),
    ] {
        if actual != expected {
            return Err(ForwardError::AttentionLen {
                what,
                expected,
                actual,
            });
        }
    }
    if scores.len() < n_keys {
        return Err(ForwardError::AttentionLen {
            what: "cached scores",
            expected: n_keys,
            actual: scores.len(),
        });
    }
    if position >= n_keys {
        return Err(ForwardError::CachePosition {
            expected: n_keys,
            actual: position,
        });
    }

    let scale = a.scale();
    let row = &mut scores[..n_keys];
    for head in 0..n_head {
        let kv_head = a.kv_head_for(head);
        let q_at = head * head_dim;
        for (key, score) in row.iter_mut().enumerate() {
            let k_at = key * n_kv * head_dim + kv_head * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[q_at + d] * k[k_at + d];
            }
            // Redundant while `n_keys` is right, and the only thing standing
            // between this query and a future token when it is not.
            *score = dot * scale + causal_mask(position, key);
        }
        softmax(row);

        let out_at = head * head_dim;
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for (key, &p) in row.iter().enumerate() {
                let v_at = key * n_kv * head_dim + kv_head * head_dim;
                acc += p * v[v_at + d];
            }
            out[out_at + d] = acc;
        }
    }
    Ok(())
}

/// One sequence's generation state: the cache and every scratch buffer a step
/// needs.
pub struct Decoder {
    cache: KvCache,
    hidden: usize,
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k_row: Vec<f32>,
    v_row: Vec<f32>,
    k_view: Vec<f32>,
    v_view: Vec<f32>,
    scores: Vec<f32>,
    kqv: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_inp: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_out: Vec<f32>,
    ffn_scratch: FfnScratch,
    angles: Vec<f32>,
    result_norm: Vec<f32>,
    unembed_row: Vec<f32>,
    /// The most recent step's output from every layer, `n_layers * hidden`.
    /// Kept so a cache defect can be localised to a layer rather than only
    /// showing up at the logits, 32 layers downstream.
    layer_out: Vec<f32>,
    n_layers: usize,
}

impl Decoder {
    /// Reserves the cache and every scratch buffer for a sequence of at most
    /// `max_tokens`. After this, stepping allocates nothing.
    pub fn new(
        model: &Model,
        w: &ModelWeights,
        max_tokens: usize,
    ) -> Result<Self, ForwardError> {
        let layer = model.layer();
        let a = layer.attention();
        let hidden = layer.hidden();
        let (n_head, n_kv, head_dim) = (a.n_head(), a.n_head_kv(), a.head_dim());
        let kv_values = n_kv * head_dim;
        let intermediate = layer.ffn().intermediate();
        let cache = KvCache::new(w.layers.len(), n_kv, head_dim, max_tokens)?;

        Ok(Decoder {
            cache,
            hidden,
            x: vec![0.0f32; hidden],
            norm: vec![0.0f32; hidden],
            q: vec![0.0f32; n_head * head_dim],
            k_row: vec![0.0f32; kv_values],
            v_row: vec![0.0f32; kv_values],
            k_view: vec![0.0f32; max_tokens * kv_values],
            v_view: vec![0.0f32; max_tokens * kv_values],
            scores: vec![0.0f32; max_tokens],
            kqv: vec![0.0f32; n_head * head_dim],
            attn_out: vec![0.0f32; hidden],
            ffn_inp: vec![0.0f32; hidden],
            ffn_norm: vec![0.0f32; hidden],
            ffn_out: vec![0.0f32; hidden],
            ffn_scratch: FfnScratch::new(intermediate),
            angles: vec![0.0f32; layer.rope().n_dims()],
            result_norm: vec![0.0f32; hidden],
            unembed_row: vec![0.0f32; hidden],
            layer_out: vec![0.0f32; w.layers.len() * hidden],
            n_layers: w.layers.len(),
        })
    }

    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut KvCache {
        &mut self.cache
    }

    /// The most recent step's output from one layer.
    pub fn layer_output(&self, layer: usize) -> Result<&[f32], ForwardError> {
        if layer >= self.n_layers {
            return Err(ForwardError::CacheLayer {
                layer,
                n_layers: self.n_layers,
            });
        }
        let at = layer * self.hidden;
        Ok(&self.layer_out[at..at + self.hidden])
    }

    /// The final norm for the most recent step.
    pub fn result_norm(&self) -> &[f32] {
        &self.result_norm
    }

    /// Runs one token through all layers, writing its K and V into the cache.
    ///
    /// `position` is the token's absolute position in the sequence, and it is
    /// what RoPE rotates by. Passing a page-relative offset here is the defect
    /// this unit exists to prevent, and it would leave every shape intact.
    pub fn step(
        &mut self,
        model: &Model,
        w: &ModelWeights,
        embd_row: &[f32],
        position: usize,
    ) -> Result<(), ForwardError> {
        if embd_row.len() != self.hidden {
            return Err(ForwardError::OutputLen {
                expected: self.hidden,
                actual: embd_row.len(),
            });
        }
        let layer = model.layer();
        let a = layer.attention();
        let (n_head, n_kv, head_dim) = (a.n_head(), a.n_head_kv(), a.head_dim());
        let eps = layer.eps();
        let hidden = self.hidden;
        let positions = [position as u32];

        // The page must exist and the position must be published before any
        // layer gathers, because this token attends to itself.
        self.cache.reserve(position)?;
        self.cache.commit(position)?;

        self.x.copy_from_slice(embd_row);

        for (index, lw) in w.layers.iter().enumerate() {
            rms_norm_rows(&self.x, &lw.attn_norm, eps, hidden, &mut self.norm)?;
            linear::project_rows(&lw.attn_q, &self.norm, hidden, n_head * head_dim, &mut self.q)?;
            linear::project_rows(&lw.attn_k, &self.norm, hidden, n_kv * head_dim, &mut self.k_row)?;
            linear::project_rows(&lw.attn_v, &self.norm, hidden, n_kv * head_dim, &mut self.v_row)?;

            // Q and K rotate at the absolute position; V never rotates.
            layer
                .rope()
                .apply_into(&mut self.q, head_dim, n_head, &positions, &mut self.angles)?;
            layer.rope().apply_into(
                &mut self.k_row,
                head_dim,
                n_kv,
                &positions,
                &mut self.angles,
            )?;

            // Post-RoPE K is what a later position must read back.
            self.cache.write(index, position, &self.k_row, &self.v_row)?;

            let n_keys = self
                .cache
                .gather_into(index, &mut self.k_view, &mut self.v_view)?;
            let span = n_keys * n_kv * head_dim;
            attend_cached(
                a,
                &self.q,
                &self.k_view[..span],
                &self.v_view[..span],
                position,
                n_keys,
                &mut self.scores,
                &mut self.kqv,
            )?;

            linear::project_rows(
                &lw.attn_output,
                &self.kqv,
                n_head * head_dim,
                hidden,
                &mut self.attn_out,
            )?;
            for i in 0..hidden {
                self.ffn_inp[i] = self.x[i] + self.attn_out[i];
            }

            rms_norm_rows(&self.ffn_inp, &lw.ffn_norm, eps, hidden, &mut self.ffn_norm)?;
            layer.ffn().forward_into(
                &self.ffn_norm,
                &lw.ffn_gate,
                &lw.ffn_up,
                &lw.ffn_down,
                &mut self.ffn_scratch,
                &mut self.ffn_out,
            )?;
            for i in 0..hidden {
                self.x[i] = self.ffn_inp[i] + self.ffn_out[i];
            }
            let at = index * hidden;
            self.layer_out[at..at + hidden].copy_from_slice(&self.x);
        }

        rms_norm_rows(
            &self.x,
            &w.output_norm,
            eps,
            hidden,
            &mut self.result_norm,
        )?;
        Ok(())
    }

    /// Projects the most recent step's final norm into a caller-owned buffer.
    ///
    /// Takes a bound `Unembedding` rather than building one per call, so that
    /// generating a token allocates nothing at all.
    pub fn logits_into(
        &mut self,
        u: &Unembedding,
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        u.project_rows_into(&self.result_norm, &mut self.unembed_row, out)
    }
}
