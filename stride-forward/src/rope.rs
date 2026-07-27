//! Rotary position embedding.
//!
//! Llama rotates **adjacent pairs**: element `2j` with element `2j + 1`. It
//! does not use the split-half convention that pairs `j` with `j + n_dims/2`.
//! llama.cpp selects this by returning `LLAMA_ROPE_TYPE_NORM` for
//! `LLM_ARCH_LLAMA`, which dispatches with a pair offset of 1 rather than
//! `n_dims/2`, and the GGUF conversion permutes the Q and K weights to suit.
//!
//! Both conventions yield a tensor of the right shape and the right magnitude,
//! so the wrong one is quietly meaningless rather than obviously broken.

use crate::ForwardError;

/// GGUF keys for the rotation, read from the file rather than hardcoded.
pub const FREQ_BASE_KEY: &str = "llama.rope.freq_base";
pub const DIM_COUNT_KEY: &str = "llama.rope.dimension_count";

/// The rotation parameters for one model.
pub struct Rope {
    freq_base: f32,
    /// Elements of each head that rotate. Any tail beyond this is copied
    /// through unchanged, as ggml does.
    n_dims: usize,
}

impl Rope {
    pub fn new(freq_base: f32, n_dims: usize) -> Result<Self, ForwardError> {
        if n_dims == 0 || !n_dims.is_multiple_of(2) {
            return Err(ForwardError::RopeDims { n_dims });
        }
        if !(freq_base.is_finite() && freq_base > 0.0) {
            return Err(ForwardError::RopeFreqBase { freq_base });
        }
        Ok(Rope { freq_base, n_dims })
    }

    pub fn freq_base(&self) -> f32 {
        self.freq_base
    }

    pub fn n_dims(&self) -> usize {
        self.n_dims
    }

    /// Ratio between successive pair angles, `freq_base^(-2/n_dims)`.
    pub fn theta_scale(&self) -> f32 {
        self.freq_base.powf(-2.0 / self.n_dims as f32)
    }

    /// Cosine and sine for each pair at `position`, interleaved as
    /// `[cos0, sin0, cos1, sin1, ...]`.
    ///
    /// The angle advances by repeated multiplication rather than a power per
    /// index, matching the reference, so the two agree on the sequence of
    /// rounded angles and not merely on the closed form.
    pub fn angles(&self, position: u32) -> Vec<f32> {
        let mut cache = vec![0.0f32; self.n_dims];
        self.angles_into(position, &mut cache);
        cache
    }

    /// `angles` into a caller-owned buffer, for the generation path where no
    /// allocation is permitted. Identical arithmetic in an identical order.
    pub fn angles_into(&self, position: u32, cache: &mut [f32]) {
        let scale = self.theta_scale();
        let mut theta = position as f32;
        for j in 0..self.n_dims / 2 {
            cache[2 * j] = theta.cos();
            cache[2 * j + 1] = theta.sin();
            theta *= scale;
        }
    }

    /// Rotates in place.
    ///
    /// `x` is `positions.len()` tokens, each of `n_heads` heads, each of
    /// `head_dim` elements, in that nesting order. Rotation happens strictly
    /// within one head: the pair offset never crosses a head boundary.
    pub fn apply(
        &self,
        x: &mut [f32],
        head_dim: usize,
        n_heads: usize,
        positions: &[u32],
    ) -> Result<(), ForwardError> {
        if head_dim < self.n_dims {
            return Err(ForwardError::RopeHeadDim {
                head_dim,
                n_dims: self.n_dims,
            });
        }
        let expected = positions.len() * n_heads * head_dim;
        if x.len() != expected {
            return Err(ForwardError::OutputLen {
                expected,
                actual: x.len(),
            });
        }

        let mut cache = vec![0.0f32; self.n_dims];
        self.rotate(x, head_dim, n_heads, positions, &mut cache);
        Ok(())
    }

    /// `apply` with a caller-owned angle buffer, for the generation path.
    ///
    /// The buffer must hold `n_dims` values. Splitting this out rather than
    /// changing `apply` keeps the uncached path's signature, and therefore its
    /// step 4 gate, exactly as it was.
    pub fn apply_into(
        &self,
        x: &mut [f32],
        head_dim: usize,
        n_heads: usize,
        positions: &[u32],
        cache: &mut [f32],
    ) -> Result<(), ForwardError> {
        if head_dim < self.n_dims {
            return Err(ForwardError::RopeHeadDim {
                head_dim,
                n_dims: self.n_dims,
            });
        }
        let expected = positions.len() * n_heads * head_dim;
        if x.len() != expected {
            return Err(ForwardError::OutputLen {
                expected,
                actual: x.len(),
            });
        }
        if cache.len() < self.n_dims {
            return Err(ForwardError::OutputLen {
                expected: self.n_dims,
                actual: cache.len(),
            });
        }
        self.rotate(x, head_dim, n_heads, positions, cache);
        Ok(())
    }

    fn rotate(
        &self,
        x: &mut [f32],
        head_dim: usize,
        n_heads: usize,
        positions: &[u32],
        cache: &mut [f32],
    ) {
        let token_stride = n_heads * head_dim;
        for (t, &position) in positions.iter().enumerate() {
            // One angle table per token, shared by every head of that token.
            self.angles_into(position, cache);
            for h in 0..n_heads {
                let base = t * token_stride + h * head_dim;
                for j in 0..self.n_dims / 2 {
                    let (cos, sin) = (cache[2 * j], cache[2 * j + 1]);
                    let (lo, hi) = (base + 2 * j, base + 2 * j + 1);
                    let (x0, x1) = (x[lo], x[hi]);
                    x[lo] = x0 * cos - x1 * sin;
                    x[hi] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}
