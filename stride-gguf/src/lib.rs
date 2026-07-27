//! A reader for GGUF v3 files holding ggml q4_0 tensors.
//!
//! Exposes q4_0 tensor bytes in the block layout `stride::q4_0` defines, so the
//! reader and the kernel agree on the format by construction. See SPEC-GGUF.md.
//!
//! One tensor in a q4_0 Llama 3 file is not q4_0: `output.weight` is Q6_K, and
//! it is exposed separately, in the layout `stride::q6_k` defines, through a
//! distinct type. The two are not interchangeable at the type level, because
//! handing either block layout to the other's reader produces a full buffer of
//! plausible numbers.

use std::fmt;
use std::io;
use std::path::PathBuf;

mod mmap;
mod reader;

pub use reader::{Gguf, I32Array, LlamaDims, Q6KTensor, QTensor, StrArray};

/// ggml tensor type tags this reader distinguishes.
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_Q4_0: u32 = 2;
/// The unembedding's type. See SPEC-GGUF.md: this file is q4_0 throughout
/// except for `output.weight`, which llama.cpp quantises to Q6_K.
pub const GGML_TYPE_Q6_K: u32 = 14;

/// The `general.file_type` value for a mostly-q4_0 file.
pub const FILE_TYPE_Q4_0: u32 = 2;

/// Why a GGUF file was rejected. Every variant names the condition; none
/// substitutes a guessed value for a bad one.
#[derive(Debug)]
pub enum GgufError {
    Open { path: PathBuf, source: io::Error },
    Empty { path: PathBuf },
    Mmap { path: PathBuf, source: io::Error },
    /// A read of `need` bytes at `offset` ran past the `have`-byte mapping.
    Truncated { offset: usize, need: usize, have: usize },
    BadMagic { found: u32 },
    BadVersion { found: u32 },
    /// A metadata value carried an unknown type tag.
    BadValueType { tag: u32 },
    /// An array declared its elements to be arrays, which this reader rejects.
    NestedArray,
    /// A string field was not valid UTF-8.
    BadUtf8 { field: &'static str },
    Architecture { found: String },
    FileType { found: u32 },
    /// A required metadata key was absent.
    MissingKey { key: &'static str },
    /// A key was present with the wrong value type.
    KeyType { key: &'static str, tag: u32 },
    MissingTensor { name: String },
    /// A tensor was asked for as one ggml type and stored as another.
    TensorType { name: String, ggml_type: u32, expected: u32 },
    /// A quantised tensor's element count is not a whole number of blocks.
    TensorShape { name: String, elements: u64 },
    /// A tensor's bytes run past the end of the tensor-data blob.
    TensorRange { name: String, end: usize, have: usize },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open { path, source } => write!(f, "cannot open {}: {source}", path.display()),
            Self::Empty { path } => write!(f, "{} is empty", path.display()),
            Self::Mmap { path, source } => write!(f, "cannot mmap {}: {source}", path.display()),
            Self::Truncated { offset, need, have } => {
                write!(f, "read of {need} bytes at {offset} runs past the {have}-byte file")
            }
            Self::BadMagic { found } => write!(f, "not a GGUF file: magic {found:#010x}"),
            Self::BadVersion { found } => write!(f, "unsupported GGUF version {found}, expected 3"),
            Self::BadValueType { tag } => write!(f, "unknown metadata value type {tag}"),
            Self::NestedArray => write!(f, "nested array metadata is not supported"),
            Self::BadUtf8 { field } => write!(f, "{field} is not valid UTF-8"),
            Self::Architecture { found } => write!(f, "architecture {found:?} is not llama"),
            Self::FileType { found } => write!(f, "file type {found} is not q4_0"),
            Self::MissingKey { key } => write!(f, "required metadata key {key} is absent"),
            Self::KeyType { key, tag } => write!(f, "metadata key {key} has wrong type tag {tag}"),
            Self::MissingTensor { name } => write!(f, "tensor {name:?} is not in the file"),
            Self::TensorType { name, ggml_type, expected } => {
                write!(f, "tensor {name:?} is ggml type {ggml_type}, expected {expected}")
            }
            Self::TensorShape { name, elements } => {
                write!(
                    f,
                    "tensor {name:?} has {elements} elements, not a whole number of blocks"
                )
            }
            Self::TensorRange { name, end, have } => {
                write!(f, "tensor {name:?} ends at {end}, past the {have}-byte file")
            }
        }
    }
}
