//! GGUF v3 header, metadata, and tensor parsing.

use std::collections::BTreeMap;
use std::path::Path;

use stride::q4_0::{BLOCK_BYTES, QK};

use crate::mmap::Mmap;
use crate::{FILE_TYPE_Q4_0, GGML_TYPE_Q4_0, GgufError};

const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;

/// A bounds-checked forward reader over the mapped bytes. Every read is checked
/// against the mapping length before it touches memory.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated {
            offset: self.pos,
            need: n,
            have: self.buf.len(),
        })?;
        if end > self.buf.len() {
            return Err(GgufError::Truncated {
                offset: self.pos,
                need: n,
                have: self.buf.len(),
            });
        }
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    /// A GGUF string: a `u64` byte length then that many UTF-8 bytes.
    fn string(&mut self, field: &'static str) -> Result<String, GgufError> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| GgufError::BadUtf8 { field })
    }

    /// Advances past a metadata value of the given type tag without decoding it,
    /// so unconsumed keys cost only their length.
    fn skip_value(&mut self, tag: u32) -> Result<(), GgufError> {
        match tag {
            0 | 1 | 7 => self.take(1).map(drop),
            2 | 3 => self.take(2).map(drop),
            4..=6 => self.take(4).map(drop),
            10..=12 => self.take(8).map(drop),
            8 => self.string("skipped string").map(drop),
            9 => {
                let elem = self.u32()?;
                if elem == 9 {
                    return Err(GgufError::NestedArray);
                }
                let count = self.u64()?;
                for _ in 0..count {
                    self.skip_value(elem)?;
                }
                Ok(())
            }
            other => Err(GgufError::BadValueType { tag: other }),
        }
    }
}

/// Metadata scalars this reader keeps, captured during the metadata walk.
#[derive(Default)]
struct Meta {
    architecture: Option<String>,
    file_type: Option<u32>,
    alignment: Option<u32>,
    block_count: Option<u32>,
    embedding_length: Option<u32>,
    feed_forward_length: Option<u32>,
    head_count: Option<u32>,
    head_count_kv: Option<u32>,
    context_length: Option<u32>,
}

/// The Llama 3 8B dimensions the reader surfaces.
pub struct LlamaDims {
    pub block_count: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub context_length: u32,
}

struct TensorInfo {
    dims: Vec<u64>,
    ggml_type: u32,
    offset: u64,
}

/// A parsed GGUF file. Owns the mapping; tensor accessors borrow from it.
pub struct Gguf {
    map: Mmap,
    tensors: BTreeMap<String, TensorInfo>,
    data_offset: usize,
    pub architecture: String,
    pub dims: LlamaDims,
}

/// A q4_0 tensor's blocks, in the exact `stride::q4_0` layout.
pub struct QTensor<'a> {
    pub dims: Vec<u64>,
    /// `block_count() * 18` bytes, contiguous 18-byte blocks.
    pub blocks: &'a [u8],
}

impl QTensor<'_> {
    pub fn block_count(&self) -> usize {
        self.blocks.len() / BLOCK_BYTES
    }

    /// The `i`th 18-byte block, or `None` if out of range.
    pub fn block(&self, i: usize) -> Option<&[u8; BLOCK_BYTES]> {
        let start = i.checked_mul(BLOCK_BYTES)?;
        self.blocks.get(start..start + BLOCK_BYTES)?.try_into().ok()
    }
}

impl Gguf {
    /// Maps and parses a GGUF v3 q4_0 file.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let map = Mmap::open(path)?;
        let parsed = parse(map.bytes())?;
        Ok(Gguf {
            map,
            tensors: parsed.tensors,
            data_offset: parsed.data_offset,
            architecture: parsed.architecture,
            dims: parsed.dims,
        })
    }

    /// Returns a tensor's q4_0 blocks by ggml name.
    pub fn q4_0(&self, name: &str) -> Result<QTensor<'_>, GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor { name: name.to_owned() })?;
        if info.ggml_type != GGML_TYPE_Q4_0 {
            return Err(GgufError::TensorType {
                name: name.to_owned(),
                ggml_type: info.ggml_type,
            });
        }
        let elements: u64 = info.dims.iter().product();
        if !elements.is_multiple_of(QK as u64) {
            return Err(GgufError::TensorShape {
                name: name.to_owned(),
                elements,
            });
        }
        let byte_len = (elements / QK as u64) * BLOCK_BYTES as u64;
        let start = self.data_offset + info.offset as usize;
        let end = start
            .checked_add(byte_len as usize)
            .filter(|&e| e <= self.map.bytes().len())
            .ok_or_else(|| GgufError::TensorRange {
                name: name.to_owned(),
                end: start.saturating_add(byte_len as usize),
                have: self.map.bytes().len(),
            })?;
        Ok(QTensor {
            dims: info.dims.clone(),
            blocks: &self.map.bytes()[start..end],
        })
    }

    /// Tensor names present, sorted.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}

struct Parsed {
    tensors: BTreeMap<String, TensorInfo>,
    data_offset: usize,
    architecture: String,
    dims: LlamaDims,
}

fn parse(buf: &[u8]) -> Result<Parsed, GgufError> {
    let mut c = Cursor::new(buf);

    let magic = c.u32()?;
    if magic != MAGIC {
        return Err(GgufError::BadMagic { found: magic });
    }
    let version = c.u32()?;
    if version != VERSION {
        return Err(GgufError::BadVersion { found: version });
    }
    let tensor_count = c.u64()?;
    let metadata_count = c.u64()?;

    let meta = read_metadata(&mut c, metadata_count)?;
    let alignment = meta.alignment.map_or(DEFAULT_ALIGNMENT, u64::from).max(1);
    let architecture = match &meta.architecture {
        Some(a) if a == "llama" => a.clone(),
        Some(a) => return Err(GgufError::Architecture { found: a.clone() }),
        None => return Err(GgufError::MissingKey { key: "general.architecture" }),
    };
    let file_type = meta.file_type.ok_or(GgufError::MissingKey {
        key: "general.file_type",
    })?;
    if file_type != FILE_TYPE_Q4_0 {
        return Err(GgufError::FileType { found: file_type });
    }
    let dims = require_dims(&meta)?;

    let tensors = read_tensor_infos(&mut c, tensor_count)?;
    let data_offset = c.pos.next_multiple_of(alignment as usize);

    Ok(Parsed {
        tensors,
        data_offset,
        architecture,
        dims,
    })
}

fn read_metadata(c: &mut Cursor, count: u64) -> Result<Meta, GgufError> {
    let mut meta = Meta::default();
    for _ in 0..count {
        let key = c.string("metadata key")?;
        let tag = c.u32()?;
        match key.as_str() {
            "general.architecture" => meta.architecture = Some(read_string_value(c, tag, "general.architecture")?),
            "general.file_type" => meta.file_type = Some(read_u32_value(c, tag, "general.file_type")?),
            "general.alignment" => meta.alignment = Some(read_u32_value(c, tag, "general.alignment")?),
            "llama.block_count" => meta.block_count = Some(read_u32_value(c, tag, "llama.block_count")?),
            "llama.embedding_length" => meta.embedding_length = Some(read_u32_value(c, tag, "llama.embedding_length")?),
            "llama.feed_forward_length" => meta.feed_forward_length = Some(read_u32_value(c, tag, "llama.feed_forward_length")?),
            "llama.attention.head_count" => meta.head_count = Some(read_u32_value(c, tag, "llama.attention.head_count")?),
            "llama.attention.head_count_kv" => meta.head_count_kv = Some(read_u32_value(c, tag, "llama.attention.head_count_kv")?),
            "llama.context_length" => meta.context_length = Some(read_u32_value(c, tag, "llama.context_length")?),
            _ => c.skip_value(tag)?,
        }
    }
    Ok(meta)
}

fn read_u32_value(c: &mut Cursor, tag: u32, key: &'static str) -> Result<u32, GgufError> {
    if tag != 4 {
        return Err(GgufError::KeyType { key, tag });
    }
    c.u32()
}

fn read_string_value(c: &mut Cursor, tag: u32, key: &'static str) -> Result<String, GgufError> {
    if tag != 8 {
        return Err(GgufError::KeyType { key, tag });
    }
    c.string(key)
}

fn require_dims(meta: &Meta) -> Result<LlamaDims, GgufError> {
    Ok(LlamaDims {
        block_count: meta.block_count.ok_or(GgufError::MissingKey { key: "llama.block_count" })?,
        embedding_length: meta.embedding_length.ok_or(GgufError::MissingKey { key: "llama.embedding_length" })?,
        feed_forward_length: meta.feed_forward_length.ok_or(GgufError::MissingKey { key: "llama.feed_forward_length" })?,
        head_count: meta.head_count.ok_or(GgufError::MissingKey { key: "llama.attention.head_count" })?,
        head_count_kv: meta.head_count_kv.ok_or(GgufError::MissingKey { key: "llama.attention.head_count_kv" })?,
        context_length: meta.context_length.ok_or(GgufError::MissingKey { key: "llama.context_length" })?,
    })
}

fn read_tensor_infos(c: &mut Cursor, count: u64) -> Result<BTreeMap<String, TensorInfo>, GgufError> {
    let mut tensors = BTreeMap::new();
    for _ in 0..count {
        let name = c.string("tensor name")?;
        let n_dims = c.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.insert(name, TensorInfo { dims, ggml_type, offset });
    }
    Ok(tensors)
}
