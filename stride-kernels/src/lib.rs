//! q4_0 GEMV kernels.
//!
//! Every kernel here accumulates in the order fixed by SPEC.md: weight index
//! `k` accumulates into lane `k % 8`, and the eight lanes reduce in a fixed
//! tree. That order is part of the contract between the scalar reference and
//! the vector kernel, not an implementation detail either one may change.

use std::fmt;

pub mod q4_0;
pub mod q6_k;
pub mod scalar;
pub mod simd;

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
    /// A CPU feature the kernel is compiled around is absent at runtime. The
    /// kernel refuses rather than dispatching to a different one.
    Unsupported { feature: &'static str },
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
            Self::Unsupported { feature } => {
                write!(f, "cpu feature {feature} required but not detected")
            }
        }
    }
}

/// Validated row geometry: how a q4_0 GEMV of these dimensions is laid out.
pub struct Layout {
    /// Blocks per row, `k.div_ceil(32)`.
    pub blocks: usize,
    /// Bytes per row, `blocks * 18`.
    pub row_bytes: usize,
}

/// Checks the dimensions and buffer lengths shared by every kernel, so no
/// kernel invents its own idea of the layout.
pub fn validate(
    w: &[u8],
    x: &[f32],
    y: &[f32],
    m: usize,
    k: usize,
) -> Result<Layout, GemvError> {
    if m == 0 || k == 0 {
        return Err(GemvError::ZeroDim { m, k });
    }
    let blocks = k.div_ceil(q4_0::QK);
    let row_bytes = blocks * q4_0::BLOCK_BYTES;
    if w.len() != m * row_bytes {
        return Err(GemvError::WeightLen {
            expected: m * row_bytes,
            actual: w.len(),
        });
    }
    if x.len() != k {
        return Err(GemvError::InputLen {
            expected: k,
            actual: x.len(),
        });
    }
    if y.len() != m {
        return Err(GemvError::OutputLen {
            expected: m,
            actual: y.len(),
        });
    }
    Ok(Layout { blocks, row_bytes })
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
