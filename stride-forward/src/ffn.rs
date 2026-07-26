//! SwiGLU feed forward for one layer.
//!
//! `down(silu(gate(x)) * up(x))`. Two things here fail while still producing a
//! full, plausible tensor: the gate and up weights have identical shapes, so
//! binding them the wrong way round is invisible to any shape check, and the
//! activation is `x * sigmoid(x)`, which is close enough to its neighbours that
//! a wrong choice looks reasonable.

use stride_gguf::QTensor;

use crate::{ForwardError, linear};

/// Sigmoid linear unit, `x * sigmoid(x)`, written as ggml does.
///
/// Not plain `sigmoid`, which is bounded and always positive, and not GELU.
/// SiLU is non-monotonic: it dips below zero around `x = -1.28` before
/// returning toward zero, and that dip is what separates it from the others.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `out = silu(gate) * up`, elementwise.
///
/// The activation applies to the gate, and the product is elementwise against
/// up. Reversing the two computes `silu(up) * gate`, a different function.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), ForwardError> {
    if up.len() != gate.len() {
        return Err(ForwardError::AttentionLen {
            what: "swiglu up",
            expected: gate.len(),
            actual: up.len(),
        });
    }
    if out.len() != gate.len() {
        return Err(ForwardError::OutputLen {
            expected: gate.len(),
            actual: out.len(),
        });
    }
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = silu(g) * u;
    }
    Ok(())
}

/// One layer's feed-forward geometry.
pub struct FeedForward {
    hidden: usize,
    intermediate: usize,
}

impl FeedForward {
    pub fn new(hidden: usize, intermediate: usize) -> Result<Self, ForwardError> {
        if hidden == 0 || intermediate == 0 {
            return Err(ForwardError::FfnShape {
                hidden,
                intermediate,
            });
        }
        Ok(FeedForward {
            hidden,
            intermediate,
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn intermediate(&self) -> usize {
        self.intermediate
    }

    /// Runs the feed forward over `rows` consecutive rows of `hidden`.
    ///
    /// `w_gate` and `w_up` are `{hidden, intermediate}`; `w_down` is
    /// `{intermediate, hidden}`, which is what carries the width back down.
    pub fn forward(
        &self,
        x: &[f32],
        w_gate: &QTensor,
        w_up: &QTensor,
        w_down: &QTensor,
        out: &mut [f32],
    ) -> Result<(), ForwardError> {
        if !x.len().is_multiple_of(self.hidden) {
            return Err(ForwardError::RaggedRows {
                len: x.len(),
                dim: self.hidden,
            });
        }
        let rows = x.len() / self.hidden;
        if out.len() != rows * self.hidden {
            return Err(ForwardError::OutputLen {
                expected: rows * self.hidden,
                actual: out.len(),
            });
        }

        let mut gate = vec![0.0f32; self.intermediate];
        let mut up = vec![0.0f32; self.intermediate];
        let mut act = vec![0.0f32; self.intermediate];
        for (xr, or) in x
            .chunks_exact(self.hidden)
            .zip(out.chunks_exact_mut(self.hidden))
        {
            linear::project(w_gate, xr, &mut gate)?;
            linear::project(w_up, xr, &mut up)?;
            swiglu(&gate, &up, &mut act)?;
            linear::project(w_down, &act, or)?;
        }
        Ok(())
    }
}
