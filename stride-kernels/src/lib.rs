//! q4_0 GEMV kernels.
//!
//! Every kernel here accumulates in the order fixed by SPEC.md: weight index
//! `k` accumulates into lane `k % 8`, and the eight lanes reduce in a fixed
//! tree. That order is part of the contract between the scalar reference and
//! the vector kernel, not an implementation detail either one may change.

use std::fmt;

pub mod q4_0;
pub mod scalar;

/// Lane count of the fixed accumulation order.
pub const LANES: usize = 8;

/// Why a GEMV call was rejected before any arithmetic ran.
#[derive(Debug, PartialEq, Eq)]
pub enum GemvError {
    /// `m` or `k` was zero. An empty product is not a valid request.
    ZeroDim { m: usize, k: usize },
    /// Weight buffer is not `m * k.div_ceil(32) * 18` bytes.
    WeightLen { expected: usize, actual: usize },
    /// `x` is not `k` elements.
    InputLen { expected: usize, actual: usize },
    /// `y` is not `m` elements.
    OutputLen { expected: usize, actual: usize },
}

impl fmt::Display for GemvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDim { m, k } => {
                write!(f, "dimensions must be non-zero, got m={m} k={k}")
            }
            Self::WeightLen { expected, actual } => {
                write!(f, "weight buffer must be {expected} bytes, got {actual}")
            }
            Self::InputLen { expected, actual } => {
                write!(f, "x must have {expected} elements, got {actual}")
            }
            Self::OutputLen { expected, actual } => {
                write!(f, "y must have {expected} elements, got {actual}")
            }
        }
    }
}

/// Collapses the eight lane accumulators to one value.
///
/// The tree matches what a 256-bit accumulator produces when reduced by
/// adding its two 128-bit halves, then folding the result twice. Changing the
/// association here breaks bit-identity with the vector kernel.
pub fn reduce_lanes(acc: [f32; LANES]) -> f32 {
    let b0 = acc[0] + acc[4];
    let b1 = acc[1] + acc[5];
    let b2 = acc[2] + acc[6];
    let b3 = acc[3] + acc[7];
    (b0 + b2) + (b1 + b3)
}
