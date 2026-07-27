//! GGUF v3 header, metadata, and tensor parsing.

use std::collections::BTreeMap;
use std::path::Path;

use stride::q4_0::{BLOCK_BYTES, QK};
use stride::q6_k::{BLOCK_BYTES as Q6K_BLOCK_BYTES, QK_K};

use crate::mmap::Mmap;
use crate::{FILE_TYPE_Q4_0, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GgufError};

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

    /// A GGUF string returned as `(content offset, byte length)` into the
    /// buffer, so large strings and string arrays are recorded rather than
    /// copied.
    fn str_span(&mut self) -> Result<(usize, usize), GgufError> {
        let len = self.u64()? as usize;
        let at = self.pos;
        self.take(len)?;
        Ok((at, len))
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

/// A metadata value captured during the walk. Scalars are materialized; strings
/// and arrays are recorded as spans into the mapped buffer and read on demand.
enum MetaValue {
    U32(u32),
    F32(f32),
    Str { at: usize, len: usize },
    StrArray { count: usize, at: usize },
    I32Array { count: usize, at: usize },
    Other,
}

fn kind_tag(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U32(_) => 4,
        MetaValue::F32(_) => 6,
        MetaValue::Str { .. } => 8,
        MetaValue::StrArray { .. } | MetaValue::I32Array { .. } => 9,
        MetaValue::Other => 0,
    }
}

/// A borrowed view of a `string[]` metadata value.
pub struct StrArray<'a> {
    buf: &'a [u8],
    at: usize,
    count: usize,
}

impl<'a> StrArray<'a> {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Yields each element as `&str`, or a `Truncated`/`BadUtf8` error if a
    /// length or the bytes run past the mapping.
    pub fn iter(&self) -> impl Iterator<Item = Result<&'a str, GgufError>> {
        let mut cur = Cursor {
            buf: self.buf,
            pos: self.at,
        };
        (0..self.count).map(move |_| {
            let (at, len) = cur.str_span()?;
            std::str::from_utf8(&cur.buf[at..at + len]).map_err(|_| GgufError::BadUtf8 {
                field: "string array element",
            })
        })
    }
}

/// A borrowed view of an `i32[]` metadata value.
pub struct I32Array<'a> {
    buf: &'a [u8],
    at: usize,
    count: usize,
}

impl I32Array<'_> {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn get(&self, i: usize) -> Option<i32> {
        let start = self.at.checked_add(i.checked_mul(4)?)?;
        let bytes = self.buf.get(start..start + 4)?;
        Some(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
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

/// A parsed GGUF file. Owns the mapping; tensor and metadata accessors borrow
/// from it.
pub struct Gguf {
    map: Mmap,
    tensors: BTreeMap<String, TensorInfo>,
    data_offset: usize,
    meta: MetaMap,
    pub architecture: String,
    pub dims: LlamaDims,
}

/// A q4_0 tensor's blocks, in the exact `stride::q4_0` layout.
pub struct QTensor<'a> {
    pub dims: Vec<u64>,
    /// `block_count() * 18` bytes, contiguous 18-byte blocks.
    pub blocks: &'a [u8],
}

/// A Q6_K tensor's bytes, in the layout `stride::q6_k` defines.
///
/// Deliberately a different type from `QTensor` rather than the same one with
/// a type tag. Both are dims plus a byte slice, and both block layouts decode
/// to numbers of a plausible magnitude under the wrong reader, so the only
/// place the confusion can be made impossible is the type.
pub struct Q6KTensor<'a> {
    pub dims: Vec<u64>,
    /// A whole number of 210-byte super-blocks of 256 weights.
    pub blocks: &'a [u8],
}

impl Q6KTensor<'_> {
    pub fn block_count(&self) -> usize {
        self.blocks.len() / Q6K_BLOCK_BYTES
    }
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
            meta: parsed.meta,
            architecture: parsed.architecture,
            dims: parsed.dims,
        })
    }

    /// A `u32` metadata value, or `None` if absent or another type.
    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.meta.get(key) {
            Some(MetaValue::U32(v)) => Some(*v),
            _ => None,
        }
    }

    /// An `f32` metadata value, or `None` if absent or another type.
    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.meta.get(key) {
            Some(MetaValue::F32(v)) => Some(*v),
            _ => None,
        }
    }

    /// A string metadata value.
    pub fn meta_str(&self, key: &'static str) -> Result<&str, GgufError> {
        map_str(&self.meta, self.map.bytes(), key)
    }

    /// A `string[]` metadata value.
    pub fn str_array(&self, key: &'static str) -> Result<StrArray<'_>, GgufError> {
        match self.meta.get(key) {
            Some(MetaValue::StrArray { count, at }) => Ok(StrArray {
                buf: self.map.bytes(),
                at: *at,
                count: *count,
            }),
            Some(v) => Err(GgufError::KeyType { key, tag: kind_tag(v) }),
            None => Err(GgufError::MissingKey { key }),
        }
    }

    /// An `i32[]` metadata value.
    pub fn i32_array(&self, key: &'static str) -> Result<I32Array<'_>, GgufError> {
        match self.meta.get(key) {
            Some(MetaValue::I32Array { count, at }) => Ok(I32Array {
                buf: self.map.bytes(),
                at: *at,
                count: *count,
            }),
            Some(v) => Err(GgufError::KeyType { key, tag: kind_tag(v) }),
            None => Err(GgufError::MissingKey { key }),
        }
    }

    /// Locates a quantised tensor of an expected ggml type.
    ///
    /// The type tag, the block multiple and the bounds are the same three
    /// checks for every quantised layout; only the block geometry differs. It
    /// is written once so a second layout cannot arrive with a weaker version
    /// of the bounds check.
    fn quantised(
        &self,
        name: &str,
        expected: u32,
        per_block: u64,
        block_bytes: u64,
    ) -> Result<(Vec<u64>, &[u8]), GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor { name: name.to_owned() })?;
        if info.ggml_type != expected {
            return Err(GgufError::TensorType {
                name: name.to_owned(),
                ggml_type: info.ggml_type,
                expected,
            });
        }
        let elements: u64 = info.dims.iter().product();
        if !elements.is_multiple_of(per_block) {
            return Err(GgufError::TensorShape {
                name: name.to_owned(),
                elements,
            });
        }
        let byte_len = (elements / per_block) * block_bytes;
        let start = self.data_offset + info.offset as usize;
        let end = start
            .checked_add(byte_len as usize)
            .filter(|&e| e <= self.map.bytes().len())
            .ok_or_else(|| GgufError::TensorRange {
                name: name.to_owned(),
                end: start.saturating_add(byte_len as usize),
                have: self.map.bytes().len(),
            })?;
        Ok((info.dims.clone(), &self.map.bytes()[start..end]))
    }

    /// Returns a tensor's q4_0 blocks by ggml name.
    pub fn q4_0(&self, name: &str) -> Result<QTensor<'_>, GgufError> {
        let (dims, blocks) =
            self.quantised(name, GGML_TYPE_Q4_0, QK as u64, BLOCK_BYTES as u64)?;
        Ok(QTensor { dims, blocks })
    }

    /// Returns a tensor's Q6_K super-blocks by ggml name.
    ///
    /// In a q4_0 Llama 3 file this resolves for `output.weight` and nothing
    /// else. See SPEC-GGUF.md.
    pub fn q6_k(&self, name: &str) -> Result<Q6KTensor<'_>, GgufError> {
        let (dims, blocks) =
            self.quantised(name, GGML_TYPE_Q6_K, QK_K as u64, Q6K_BLOCK_BYTES as u64)?;
        Ok(Q6KTensor { dims, blocks })
    }

    /// Reads an f32 tensor by ggml name, decoding from little-endian bytes.
    ///
    /// Decoded elementwise rather than cast, because a tensor's data offset
    /// carries no alignment guarantee for f32.
    pub fn f32_tensor(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor { name: name.to_owned() })?;
        if info.ggml_type != GGML_TYPE_F32 {
            return Err(GgufError::TensorType {
                name: name.to_owned(),
                ggml_type: info.ggml_type,
                expected: GGML_TYPE_F32,
            });
        }
        let elements: u64 = info.dims.iter().product();
        let byte_len = elements as usize * 4;
        let start = self.data_offset + info.offset as usize;
        let end = start
            .checked_add(byte_len)
            .filter(|&e| e <= self.map.bytes().len())
            .ok_or_else(|| GgufError::TensorRange {
                name: name.to_owned(),
                end: start.saturating_add(byte_len),
                have: self.map.bytes().len(),
            })?;
        let values = self.map.bytes()[start..end]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok((info.dims.clone(), values))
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
    meta: MetaMap,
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
    let alignment = match meta.get("general.alignment") {
        Some(MetaValue::U32(v)) => u64::from(*v).max(1),
        _ => DEFAULT_ALIGNMENT,
    };
    let architecture = map_str(&meta, buf, "general.architecture")?.to_owned();
    if architecture != "llama" {
        return Err(GgufError::Architecture { found: architecture });
    }
    let file_type = map_u32(&meta, "general.file_type")?;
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
        meta,
    })
}

type MetaMap = BTreeMap<String, MetaValue>;

fn read_metadata(c: &mut Cursor, count: u64) -> Result<MetaMap, GgufError> {
    let mut map = BTreeMap::new();
    for _ in 0..count {
        let key = c.string("metadata key")?;
        let tag = c.u32()?;
        map.insert(key, capture_value(c, tag)?);
    }
    Ok(map)
}

/// Reads one metadata value, recording strings and arrays as spans and
/// advancing the cursor past every type, so unconsumed keys still parse.
fn capture_value(c: &mut Cursor, tag: u32) -> Result<MetaValue, GgufError> {
    Ok(match tag {
        4 => MetaValue::U32(c.u32()?),
        6 => MetaValue::F32(f32::from_bits(c.u32()?)),
        8 => {
            let (at, len) = c.str_span()?;
            MetaValue::Str { at, len }
        }
        9 => {
            let elem = c.u32()?;
            if elem == 9 {
                return Err(GgufError::NestedArray);
            }
            let count = c.u64()? as usize;
            let at = c.pos;
            for _ in 0..count {
                c.skip_value(elem)?;
            }
            match elem {
                8 => MetaValue::StrArray { count, at },
                5 => MetaValue::I32Array { count, at },
                _ => MetaValue::Other,
            }
        }
        0 | 1 | 7 => {
            c.take(1)?;
            MetaValue::Other
        }
        2 | 3 => {
            c.take(2)?;
            MetaValue::Other
        }
        5 => {
            c.take(4)?;
            MetaValue::Other
        }
        10..=12 => {
            c.take(8)?;
            MetaValue::Other
        }
        other => return Err(GgufError::BadValueType { tag: other }),
    })
}

fn map_u32(map: &MetaMap, key: &'static str) -> Result<u32, GgufError> {
    match map.get(key) {
        Some(MetaValue::U32(v)) => Ok(*v),
        Some(v) => Err(GgufError::KeyType { key, tag: kind_tag(v) }),
        None => Err(GgufError::MissingKey { key }),
    }
}

fn map_str<'a>(map: &MetaMap, buf: &'a [u8], key: &'static str) -> Result<&'a str, GgufError> {
    match map.get(key) {
        Some(MetaValue::Str { at, len }) => {
            let bytes = buf.get(*at..*at + *len).ok_or(GgufError::Truncated {
                offset: *at,
                need: *len,
                have: buf.len(),
            })?;
            std::str::from_utf8(bytes).map_err(|_| GgufError::BadUtf8 { field: key })
        }
        Some(v) => Err(GgufError::KeyType { key, tag: kind_tag(v) }),
        None => Err(GgufError::MissingKey { key }),
    }
}

fn require_dims(map: &MetaMap) -> Result<LlamaDims, GgufError> {
    Ok(LlamaDims {
        block_count: map_u32(map, "llama.block_count")?,
        embedding_length: map_u32(map, "llama.embedding_length")?,
        feed_forward_length: map_u32(map, "llama.feed_forward_length")?,
        head_count: map_u32(map, "llama.attention.head_count")?,
        head_count_kv: map_u32(map, "llama.attention.head_count_kv")?,
        context_length: map_u32(map, "llama.context_length")?,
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
