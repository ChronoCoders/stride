//! The Llama 3 forward pass, verified per stage against a llama.cpp oracle.
//!
//! See SPEC-FORWARD.md for the pass, the oracle patch, and the tolerance and
//! drift policy.

use std::fmt;

pub mod embed;
pub mod rmsnorm;

pub use embed::Embedding;
pub use rmsnorm::{rms_norm, rms_norm_rows, rms_scale};

/// Why a forward-pass operation was rejected.
#[derive(Debug, PartialEq, Eq)]
pub enum ForwardError {
    /// The embedding tensor did not have two dimensions.
    EmbeddingRank { rank: usize },
    /// The embedding width is not a whole number of q4_0 blocks.
    EmbeddingDim { dim: usize },
    /// The tensor's block count disagrees with `vocab * dim / 32`.
    EmbeddingBlocks { expected: usize, actual: usize },
    /// A token id is not below the vocabulary size.
    TokenOutOfRange { id: u32, vocab: usize },
    /// A row's bytes run past the end of the tensor.
    RowOutOfRange { id: u32, offset: usize },
    /// The destination slice is not the expected length.
    OutputLen { expected: usize, actual: usize },
    /// A norm was asked for over a zero-width row.
    EmptyRow,
    /// The norm weight length does not match the row width.
    WeightLen { expected: usize, actual: usize },
    /// The input is not a whole number of rows of `dim`.
    RaggedRows { len: usize, dim: usize },
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmbeddingRank { rank } => {
                write!(f, "embedding tensor has rank {rank}, expected 2")
            }
            Self::EmbeddingDim { dim } => {
                write!(f, "embedding width {dim} is not a multiple of 32")
            }
            Self::EmbeddingBlocks { expected, actual } => {
                write!(f, "embedding has {actual} blocks, expected {expected}")
            }
            Self::TokenOutOfRange { id, vocab } => {
                write!(f, "token id {id} is not below the vocabulary size {vocab}")
            }
            Self::RowOutOfRange { id, offset } => {
                write!(f, "row for token {id} at byte {offset} runs past the tensor")
            }
            Self::OutputLen { expected, actual } => {
                write!(f, "output must hold {expected} values, got {actual}")
            }
            Self::EmptyRow => write!(f, "cannot normalize a zero-width row"),
            Self::WeightLen { expected, actual } => {
                write!(f, "norm weight must hold {expected} values, got {actual}")
            }
            Self::RaggedRows { len, dim } => {
                write!(f, "input of {len} values is not a whole number of {dim}-wide rows")
            }
        }
    }
}
