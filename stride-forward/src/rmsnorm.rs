//! Root-mean-square normalization.
//!
//! `y = x / sqrt(mean(x^2) + eps) * w`, elementwise in `w`.
//!
//! Two orderings produce plausible output and only one is correct: `eps` is
//! added to the mean **inside** the square root, not to the root afterwards.
//! The mean is over the hidden dimension of a single row, never across tokens.

use crate::ForwardError;

/// The GGUF key holding the epsilon. Read from the file, never hardcoded,
/// because a model with a different epsilon would otherwise be normalized with
/// this one's and still produce plausible values.
pub const EPS_KEY: &str = "llama.attention.layer_norm_rms_epsilon";

/// Reciprocal of the root mean square of `x`, with `eps` inside the root.
///
/// The sum of squares accumulates in `f64`. Each product is formed in `f32` and
/// widened, matching ggml, so the reduction does not lose the low bits of a
/// 4096-term sum. Storage stays `f32`; this is an accumulator, not a value.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mut sum = 0.0f64;
    for &v in x {
        sum += f64::from(v * v);
    }
    let mean = (sum / x.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

/// Normalizes one row and applies the per-element weight.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), ForwardError> {
    if x.is_empty() {
        return Err(ForwardError::EmptyRow);
    }
    if weight.len() != x.len() {
        return Err(ForwardError::WeightLen {
            expected: x.len(),
            actual: weight.len(),
        });
    }
    if out.len() != x.len() {
        return Err(ForwardError::OutputLen {
            expected: x.len(),
            actual: out.len(),
        });
    }

    let scale = rms_scale(x, eps);
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
    Ok(())
}

/// Normalizes `rows` consecutive rows of `dim`, each independently.
///
/// Each row is normalized by its own statistics: the reduction runs along the
/// hidden dimension, so tokens never mix.
pub fn rms_norm_rows(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    dim: usize,
    out: &mut [f32],
) -> Result<(), ForwardError> {
    if dim == 0 {
        return Err(ForwardError::EmptyRow);
    }
    if !x.len().is_multiple_of(dim) {
        return Err(ForwardError::RaggedRows {
            len: x.len(),
            dim,
        });
    }
    if out.len() != x.len() {
        return Err(ForwardError::OutputLen {
            expected: x.len(),
            actual: out.len(),
        });
    }
    for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        rms_norm(xr, weight, eps, or)?;
    }
    Ok(())
}
