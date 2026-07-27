//! The Llama 3 forward pass, verified per stage against a llama.cpp oracle.
//!
//! See SPEC-FORWARD.md for the pass, the oracle patch, and the tolerance and
//! drift policy.

use std::fmt;

pub mod attention;
pub mod cache;
pub mod decode;
pub mod embed;
pub mod ffn;
pub mod layer;
pub mod model;
pub mod linear;
pub mod rmsnorm;
pub mod rope;
pub mod sample;
pub mod unembed;

pub use attention::{Attention, causal_mask, softmax};
pub use cache::{KvCache, PAGE_LEN, POISON};
pub use decode::{Decoder, attend_cached};
pub use embed::Embedding;
pub use ffn::{FeedForward, FfnScratch, silu, swiglu};
pub use layer::{Layer, LayerTrace, LayerWeights};
pub use model::{Model, ModelTrace, ModelWeights};
pub use linear::{project, project_rows};
pub use rmsnorm::{rms_norm, rms_norm_rows, rms_scale};
pub use rope::Rope;
pub use sample::{Config as SampleConfig, Rng, SampleError, Sampler, argmax};
pub use unembed::Unembedding;
pub use stride_gguf::Q6KTensor;

/// Why a forward-pass operation was rejected.
#[derive(Debug, PartialEq)]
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
    /// The rotary dimension count is zero or odd.
    RopeDims { n_dims: usize },
    /// The rotary base is not a positive finite number.
    RopeFreqBase { freq_base: f32 },
    /// A head is narrower than the rotary dimension count.
    RopeHeadDim { head_dim: usize, n_dims: usize },
    /// Attention head counts or head width are unusable.
    AttentionShape { n_head: usize, n_head_kv: usize, head_dim: usize },
    /// An attention buffer is not the length its shape implies.
    AttentionLen { what: &'static str, expected: usize, actual: usize },
    /// A projection weight did not have two dimensions.
    ProjectionRank { rank: usize },
    /// Feed-forward widths are unusable.
    FfnShape { hidden: usize, intermediate: usize },
    /// A weight neither quantised reader can decode.
    UnsupportedWeight { name: &'static str, ggml_type: u32 },
    /// The unembedding's reduction width is zero or not a whole number of
    /// Q6_K super-blocks.
    UnembeddingWidth { hidden: usize },
    /// The unembedding's byte length disagrees with its dims.
    UnembeddingBytes { expected: usize, actual: usize },
    /// A vocabulary row's bytes run past the end of the unembedding.
    UnembeddingRange { row: usize },
    /// The Q6_K expansion rejected the call.
    Q6K(stride::q6_k::Q6KError),
    /// Cache geometry is unusable.
    CacheShape { n_layers: usize, n_kv_heads: usize, head_dim: usize, max_tokens: usize },
    /// A layer index is not below the cache's layer count.
    CacheLayer { layer: usize, n_layers: usize },
    /// A position is at or past the reserved capacity. The cache does not grow
    /// and does not drop the oldest tokens to make room.
    CacheFull { position: usize, max_tokens: usize },
    /// A position's page was never mapped, so nothing has been written there.
    CacheUnmapped { layer: usize, position: usize },
    /// The free list is empty, which means the reservation was too small.
    CacheExhausted,
    /// Positions were committed out of order or with a gap.
    CachePosition { expected: usize, actual: usize },
    /// Sampling rejected the call.
    Sample(sample::SampleError),
    /// The GEMV kernel rejected the call.
    Gemv(stride::GemvError),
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
            Self::RopeDims { n_dims } => {
                write!(f, "rotary dimension count {n_dims} must be even and non-zero")
            }
            Self::RopeFreqBase { freq_base } => {
                write!(f, "rotary base {freq_base} must be positive and finite")
            }
            Self::RopeHeadDim { head_dim, n_dims } => {
                write!(f, "head width {head_dim} is narrower than the rotary count {n_dims}")
            }
            Self::AttentionShape { n_head, n_head_kv, head_dim } => write!(
                f,
                "attention shape is unusable: {n_head} heads, {n_head_kv} kv heads, width {head_dim}"
            ),
            Self::AttentionLen { what, expected, actual } => {
                write!(f, "{what} must hold {expected} values, got {actual}")
            }
            Self::ProjectionRank { rank } => {
                write!(f, "projection weight has rank {rank}, expected 2")
            }
            Self::FfnShape { hidden, intermediate } => {
                write!(f, "feed-forward widths are unusable: {hidden} and {intermediate}")
            }
            Self::UnsupportedWeight { name, ggml_type } => write!(
                f,
                "{name} is ggml type {ggml_type}, which no reader here can decode"
            ),
            Self::UnembeddingWidth { hidden } => write!(
                f,
                "unembedding width {hidden} is zero or not a multiple of 256"
            ),
            Self::UnembeddingBytes { expected, actual } => {
                write!(f, "unembedding must hold {expected} bytes, got {actual}")
            }
            Self::UnembeddingRange { row } => {
                write!(f, "unembedding row {row} runs past the tensor")
            }
            Self::Q6K(e) => write!(f, "{e}"),
            Self::CacheShape { n_layers, n_kv_heads, head_dim, max_tokens } => write!(
                f,
                "cache geometry is unusable: {n_layers} layers, {n_kv_heads} kv heads, \
                 width {head_dim}, {max_tokens} tokens"
            ),
            Self::CacheLayer { layer, n_layers } => {
                write!(f, "layer {layer} is not below the cache's {n_layers} layers")
            }
            Self::CacheFull { position, max_tokens } => write!(
                f,
                "position {position} is past the {max_tokens} tokens reserved; the cache does \
                 not grow and does not evict to make room"
            ),
            Self::CacheUnmapped { layer, position } => {
                write!(f, "layer {layer} position {position} has no mapped page")
            }
            Self::CacheExhausted => write!(f, "no free cache pages remain"),
            Self::CachePosition { expected, actual } => {
                write!(f, "positions must be committed in order: expected {expected}, got {actual}")
            }
            Self::Sample(e) => write!(f, "{e}"),
            Self::Gemv(e) => write!(f, "{e}"),
        }
    }
}
