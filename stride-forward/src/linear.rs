//! Projection by a q4_0 weight matrix.
//!
//! Dequantization happens inside the GEMV kernel, per block, as SPEC-FORWARD.md
//! requires. No weight matrix is expanded to f32 first.

use stride::{scalar, simd};
use stride_gguf::QTensor;

use crate::ForwardError;

/// Computes `out = w * x` for one row vector, `w` being `{k, m}` in ggml order.
///
/// Uses the vector kernel where the CPU allows and the scalar reference
/// otherwise. The two are bit-identical by the step 1 gate, so the choice
/// cannot change the result, only the speed.
pub fn project(w: &QTensor, x: &[f32], out: &mut [f32]) -> Result<(), ForwardError> {
    let [k, m] = w.dims[..] else {
        return Err(ForwardError::ProjectionRank { rank: w.dims.len() });
    };
    let (k, m) = (k as usize, m as usize);
    if x.len() != k {
        return Err(ForwardError::AttentionLen {
            what: "projection input",
            expected: k,
            actual: x.len(),
        });
    }
    if out.len() != m {
        return Err(ForwardError::AttentionLen {
            what: "projection output",
            expected: m,
            actual: out.len(),
        });
    }

    let run = if simd::available() { simd::gemv } else { scalar::gemv };
    run(w.blocks, x, out, m, k).map_err(ForwardError::Gemv)
}

/// Applies `project` to each of `rows` consecutive input rows.
pub fn project_rows(
    w: &QTensor,
    x: &[f32],
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) -> Result<(), ForwardError> {
    for (xr, or) in x.chunks_exact(in_dim).zip(out.chunks_exact_mut(out_dim)) {
        project(w, xr, or)?;
    }
    Ok(())
}
