//! Grouped-query attention for one layer, without a cache.
//!
//! Three things here fail while still producing plausible numbers: the mapping
//! from query heads to key/value heads, the causal mask, and the softmax. Each
//! is written as an explicit, separately testable piece rather than folded into
//! a loop bound, so each can be checked and mutated on its own.

use crate::ForwardError;

/// One layer's attention geometry.
pub struct Attention {
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
}

/// Softmax in place, with the maximum subtracted first.
///
/// The subtraction is not an optimization. Without it `exp` overflows to
/// infinity once logits exceed about 88, and the result becomes NaN. It agrees
/// with the naive form on small logits, so a prompt with modest scores cannot
/// tell the two apart.
pub fn softmax(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// The causal mask, added to a score before the softmax.
///
/// A query at `query` may read keys at `key <= query` and nothing later.
/// Returned as an additive term so that a masked position becomes zero through
/// `exp`, which is how the reference applies it.
pub fn causal_mask(query: usize, key: usize) -> f32 {
    if key <= query {
        0.0
    } else {
        f32::NEG_INFINITY
    }
}

impl Attention {
    pub fn new(n_head: usize, n_head_kv: usize, head_dim: usize) -> Result<Self, ForwardError> {
        if n_head == 0 || n_head_kv == 0 || head_dim == 0 {
            return Err(ForwardError::AttentionShape {
                n_head,
                n_head_kv,
                head_dim,
            });
        }
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(ForwardError::AttentionShape {
                n_head,
                n_head_kv,
                head_dim,
            });
        }
        Ok(Attention {
            n_head,
            n_head_kv,
            head_dim,
        })
    }

    pub fn n_head(&self) -> usize {
        self.n_head
    }

    pub fn n_head_kv(&self) -> usize {
        self.n_head_kv
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Query heads sharing one key/value head.
    pub fn gqa_ratio(&self) -> usize {
        self.n_head / self.n_head_kv
    }

    /// The key/value head a query head reads.
    ///
    /// With 32 query heads over 8 key/value heads, heads 0 to 3 read key/value
    /// head 0, heads 4 to 7 read 1, and so on. An off-by-one here still
    /// produces a full output of the right shape.
    pub fn kv_head_for(&self, q_head: usize) -> usize {
        q_head / self.gqa_ratio()
    }

    /// Score scaling, `1/sqrt(head_dim)`, from the model's head width rather
    /// than a constant. Applied to the scores, never folded into Q.
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Attention probabilities for one query head at one position.
    ///
    /// The returned row has one entry per key position, in key order, and sums
    /// to one.
    pub fn probabilities(
        &self,
        q: &[f32],
        k: &[f32],
        n_tokens: usize,
        head: usize,
        query: usize,
    ) -> Vec<f32> {
        let kv_head = self.kv_head_for(head);
        let scale = self.scale();
        let q_at = query * self.n_head * self.head_dim + head * self.head_dim;

        let mut scores = vec![0.0f32; n_tokens];
        for (key, score) in scores.iter_mut().enumerate() {
            let k_at = key * self.n_head_kv * self.head_dim + kv_head * self.head_dim;
            let mut dot = 0.0f32;
            for d in 0..self.head_dim {
                dot += q[q_at + d] * k[k_at + d];
            }
            *score = dot * scale + causal_mask(query, key);
        }
        softmax(&mut scores);
        scores
    }

    /// Attention for every head and position.
    ///
    /// `q` is `n_tokens * n_head * head_dim`, `k` and `v` are
    /// `n_tokens * n_head_kv * head_dim`, all with the head dimension
    /// innermost. `out` receives `n_tokens * n_head * head_dim`, the heads
    /// concatenated per token.
    pub fn forward(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        let q_len = n_tokens * self.n_head * self.head_dim;
        let kv_len = n_tokens * self.n_head_kv * self.head_dim;
        for (name, actual, expected) in [
            ("q", q.len(), q_len),
            ("k", k.len(), kv_len),
            ("v", v.len(), kv_len),
            ("out", out.len(), q_len),
        ] {
            if actual != expected {
                return Err(ForwardError::AttentionLen {
                    what: name,
                    expected,
                    actual,
                });
            }
        }

        for query in 0..n_tokens {
            for head in 0..self.n_head {
                let probs = self.probabilities(q, k, n_tokens, head, query);
                let kv_head = self.kv_head_for(head);
                let out_at = query * self.n_head * self.head_dim + head * self.head_dim;
                for d in 0..self.head_dim {
                    let mut acc = 0.0f32;
                    for (key, &p) in probs.iter().enumerate() {
                        let v_at = key * self.n_head_kv * self.head_dim + kv_head * self.head_dim;
                        acc += p * v[v_at + d];
                    }
                    out[out_at + d] = acc;
                }
            }
        }
        Ok(())
    }
}
