//! GGUF reader tests.
//!
//! Synthetic files, crafted in memory and written to a temp path, verify the
//! parser and the malformed-input rejections. The defining test reads the real
//! file named by `STRIDE_GGUF` and checks its metadata, a tensor's shape, and
//! that a slice of real q4_0 bytes decodes correctly against an independent
//! expansion; it fails loudly if the variable is unset.

use std::fs;
use std::path::{Path, PathBuf};

use stride::q4_0::{BLOCK_BYTES, QK, dequant_block};
use stride_gguf::{Gguf, GgufError, QTensor};

// ---------- GGUF builder ----------

const MAGIC: u32 = 0x4655_4747;

struct Builder {
    b: Vec<u8>,
}

impl Builder {
    fn new() -> Self {
        Builder { b: Vec::new() }
    }
    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.b.extend_from_slice(s.as_bytes());
    }
    fn raw(&mut self, bytes: &[u8]) {
        self.b.extend_from_slice(bytes);
    }
    /// key, then a u32-typed value (tag 4).
    fn kv_u32(&mut self, key: &str, v: u32) {
        self.str(key);
        self.u32(4);
        self.u32(v);
    }
    /// key, then a string-typed value (tag 8).
    fn kv_str(&mut self, key: &str, v: &str) {
        self.str(key);
        self.u32(8);
        self.str(v);
    }
    fn tensor_info(&mut self, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
        self.str(name);
        self.u32(dims.len() as u32);
        for d in dims {
            self.u64(*d);
        }
        self.u32(ggml_type);
        self.u64(offset);
    }
    fn pad_to(&mut self, align: usize) {
        while !self.b.len().is_multiple_of(align) {
            self.b.push(0);
        }
    }
}

/// Packs a q4_0 block, ggml order: byte `2 + i` holds weight `i` low and `i+16`
/// high.
fn pack_block(scale_bits: u16, nibbles: &[u8; QK]) -> [u8; BLOCK_BYTES] {
    let mut block = [0u8; BLOCK_BYTES];
    block[0..2].copy_from_slice(&scale_bits.to_le_bytes());
    for i in 0..QK / 2 {
        block[2 + i] = (nibbles[i] & 0x0f) | (nibbles[i + QK / 2] & 0x0f) << 4;
    }
    block
}

/// Independent f16 decode, from arithmetic rather than bit assembly.
fn f16_obvious(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0f32 } else { -1.0 };
    let exp = (bits >> 10) as i32 & 0x1f;
    let mant = (bits & 0x03ff) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 if mant == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Independent slow expansion of a q4_0 block.
fn expand_block(block: &[u8; BLOCK_BYTES]) -> [f32; QK] {
    let scale = f16_obvious(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0f32; QK];
    for (w, slot) in out.iter_mut().enumerate() {
        let packed = block[2 + w % (QK / 2)];
        let nibble = if w < QK / 2 { packed & 0x0f } else { packed >> 4 };
        *slot = (nibble as i32 - 8) as f32 * scale;
    }
    out
}

/// A valid small GGUF with one q4_0 tensor (2 blocks) and one f32 tensor.
/// `q_blocks` are the exact 36 bytes of the q4_0 tensor's data.
fn valid_file(q_blocks: &[u8; 2 * BLOCK_BYTES]) -> Vec<u8> {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3); // version
    h.u64(2); // tensor_count
    h.u64(10); // metadata_kv_count

    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    h.kv_u32("general.alignment", 32);
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", 32);
    h.kv_u32("llama.feed_forward_length", 64);
    h.kv_u32("llama.attention.head_count", 4);
    h.kv_u32("llama.attention.head_count_kv", 2);
    h.kv_u32("llama.context_length", 128);
    // An unconsumed key, to exercise skipping.
    h.kv_str("general.name", "test");

    // q4_0 tensor: dims [32, 2] -> 64 elements -> 2 blocks -> 36 bytes at offset 0.
    h.tensor_info("blk.0.attn_q.weight", &[32, 2], 2, 0);
    // f32 norm: dims [32] -> 128 bytes at offset 36.
    h.tensor_info("blk.0.attn_norm.weight", &[32], 0, 36);

    h.pad_to(32);
    h.raw(q_blocks);
    h.raw(&[0u8; 128]);
    h.b
}

fn two_known_blocks() -> ([u8; 2 * BLOCK_BYTES], [u8; BLOCK_BYTES], [u8; BLOCK_BYTES]) {
    let n0: [u8; QK] = std::array::from_fn(|i| (i % 16) as u8);
    let n1: [u8; QK] = std::array::from_fn(|i| ((i * 3 + 1) % 16) as u8);
    let b0 = pack_block(0x3c00, &n0); // scale 1.0
    let b1 = pack_block(0x4000, &n1); // scale 2.0
    let mut both = [0u8; 2 * BLOCK_BYTES];
    both[..BLOCK_BYTES].copy_from_slice(&b0);
    both[BLOCK_BYTES..].copy_from_slice(&b1);
    (both, b0, b1)
}

fn write_temp(name: &str, bytes: &[u8]) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::write(&path, bytes).unwrap();
    path
}

fn open_bytes(name: &str, bytes: &[u8]) -> Result<Gguf, GgufError> {
    Gguf::open(&write_temp(name, bytes))
}

/// Unwraps to the error without printing the `Ok` value, so `Gguf` needs no
/// `Debug`.
fn err_of(name: &str, bytes: &[u8]) -> GgufError {
    match open_bytes(name, bytes) {
        Ok(_) => panic!("{name}: expected an error, got a valid file"),
        Err(e) => e,
    }
}

/// Same for a tensor lookup, so `QTensor` needs no `Debug`.
fn qerr(r: Result<QTensor, GgufError>) -> GgufError {
    match r {
        Ok(_) => panic!("expected an error, got a tensor"),
        Err(e) => e,
    }
}

// ---------- synthetic parsing ----------

#[test]
fn parses_metadata_and_decodes_a_known_q4_0_tensor() {
    let (both, b0, b1) = two_known_blocks();
    let g = open_bytes("valid.gguf", &valid_file(&both)).expect("valid file");

    assert_eq!(g.architecture, "llama");
    assert_eq!(g.dims.block_count, 1);
    assert_eq!(g.dims.embedding_length, 32);
    assert_eq!(g.dims.feed_forward_length, 64);
    assert_eq!(g.dims.head_count, 4);
    assert_eq!(g.dims.head_count_kv, 2);
    assert_eq!(g.dims.context_length, 128);

    let t = g.q4_0("blk.0.attn_q.weight").expect("q4_0 tensor");
    assert_eq!(t.dims, vec![32, 2]);
    assert_eq!(t.block_count(), 2);

    // Expected values come from the bytes we wrote, expanded independently, so a
    // wrong offset or layout in the reader produces a mismatch here.
    for (i, known) in [b0, b1].iter().enumerate() {
        let block = t.block(i).expect("block in range");
        let got = dequant_block(block);
        let want = expand_block(known);
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "block {i} weight {j}");
        }
    }
}

#[test]
fn empty_file_is_named() {
    match err_of("empty.gguf", &[]) {
        GgufError::Empty { .. } => {}
        e => panic!("expected Empty, got {e:?}"),
    }
}

#[test]
fn short_file_is_truncated_not_a_guess() {
    match err_of("short.gguf", &[0x47, 0x47, 0x55]) {
        GgufError::Truncated { .. } => {}
        e => panic!("expected Truncated, got {e:?}"),
    }
}

#[test]
fn bad_magic_is_rejected() {
    let mut bytes = valid_file(&two_known_blocks().0);
    bytes[0] = 0;
    match err_of("badmagic.gguf", &bytes) {
        GgufError::BadMagic { .. } => {}
        e => panic!("expected BadMagic, got {e:?}"),
    }
}

#[test]
fn wrong_version_is_rejected() {
    let mut bytes = valid_file(&two_known_blocks().0);
    bytes[4] = 2; // version 2
    match err_of("v2.gguf", &bytes) {
        GgufError::BadVersion { found: 2 } => {}
        e => panic!("expected BadVersion(2), got {e:?}"),
    }
}

#[test]
fn count_running_past_the_file_is_truncated() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0); // tensors
    h.u64(9999); // metadata count far past the file
    h.kv_str("general.architecture", "llama");
    match err_of("overcount.gguf", &h.b) {
        GgufError::Truncated { .. } => {}
        e => panic!("expected Truncated, got {e:?}"),
    }
}

#[test]
fn unknown_value_type_is_rejected() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(1);
    h.str("weird.key");
    h.u32(4242); // no such value type
    match err_of("badtype.gguf", &h.b) {
        GgufError::BadValueType { tag: 4242 } => {}
        e => panic!("expected BadValueType, got {e:?}"),
    }
}

#[test]
fn nested_array_is_rejected() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(1);
    h.str("arr.key");
    h.u32(9); // array
    h.u32(9); // ...of arrays
    h.u64(1);
    match err_of("nested.gguf", &h.b) {
        GgufError::NestedArray => {}
        e => panic!("expected NestedArray, got {e:?}"),
    }
}

#[test]
fn wrong_architecture_is_rejected() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(1);
    h.kv_str("general.architecture", "gpt2");
    match err_of("gpt2.gguf", &h.b) {
        GgufError::Architecture { found } => assert_eq!(found, "gpt2"),
        e => panic!("expected Architecture, got {e:?}"),
    }
}

#[test]
fn non_q4_0_file_type_is_rejected() {
    let mut bytes = valid_file(&two_known_blocks().0);
    // general.file_type is the second KV; flip its value to 15 by rebuilding.
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(2);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 15);
    bytes.clear();
    bytes.extend_from_slice(&h.b);
    match err_of("ftype.gguf", &bytes) {
        GgufError::FileType { found: 15 } => {}
        e => panic!("expected FileType(15), got {e:?}"),
    }
}

#[test]
fn missing_required_key_is_named() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(2);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    // No llama.* dims.
    match err_of("nodims.gguf", &h.b) {
        GgufError::MissingKey { key } => assert!(key.starts_with("llama.")),
        e => panic!("expected MissingKey, got {e:?}"),
    }
}

#[test]
fn key_with_wrong_type_is_named() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(2);
    h.kv_str("general.architecture", "llama");
    h.kv_str("general.file_type", "not a u32"); // wrong type for this key
    match err_of("wrongkeytype.gguf", &h.b) {
        GgufError::KeyType { key: "general.file_type", .. } => {}
        e => panic!("expected KeyType, got {e:?}"),
    }
}

#[test]
fn missing_tensor_is_named() {
    let g = open_bytes("valid2.gguf", &valid_file(&two_known_blocks().0)).unwrap();
    match qerr(g.q4_0("blk.9.attn_q.weight")) {
        GgufError::MissingTensor { name } => assert_eq!(name, "blk.9.attn_q.weight"),
        e => panic!("expected MissingTensor, got {e:?}"),
    }
}

#[test]
fn q4_0_on_an_f32_tensor_is_rejected() {
    let g = open_bytes("valid3.gguf", &valid_file(&two_known_blocks().0)).unwrap();
    match qerr(g.q4_0("blk.0.attn_norm.weight")) {
        GgufError::TensorType { ggml_type: 0, .. } => {}
        e => panic!("expected TensorType(f32), got {e:?}"),
    }
}

#[test]
fn tensor_shape_not_a_block_multiple_is_rejected() {
    // dims [30] -> 30 elements, not a multiple of 32.
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(1);
    h.u64(8);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", 32);
    h.kv_u32("llama.feed_forward_length", 64);
    h.kv_u32("llama.attention.head_count", 4);
    h.kv_u32("llama.attention.head_count_kv", 2);
    h.kv_u32("llama.context_length", 128);
    h.tensor_info("odd.weight", &[30], 2, 0);
    h.pad_to(32);
    h.raw(&[0u8; 18]);
    let g = open_bytes("oddshape.gguf", &h.b).unwrap();
    match qerr(g.q4_0("odd.weight")) {
        GgufError::TensorShape { elements: 30, .. } => {}
        e => panic!("expected TensorShape(30), got {e:?}"),
    }
}

#[test]
fn tensor_running_past_the_data_blob_is_rejected() {
    // dims [32,2] -> 36 bytes, but the data blob is only 18 bytes.
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(1);
    h.u64(8);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", 32);
    h.kv_u32("llama.feed_forward_length", 64);
    h.kv_u32("llama.attention.head_count", 4);
    h.kv_u32("llama.attention.head_count_kv", 2);
    h.kv_u32("llama.context_length", 128);
    h.tensor_info("blk.0.attn_q.weight", &[32, 2], 2, 0);
    h.pad_to(32);
    h.raw(&[0u8; 18]); // one block short
    let g = open_bytes("pastend.gguf", &h.b).unwrap();
    match qerr(g.q4_0("blk.0.attn_q.weight")) {
        GgufError::TensorRange { .. } => {}
        e => panic!("expected TensorRange, got {e:?}"),
    }
}

// ---------- the defining test: the real file ----------

/// Independently locate a tensor's absolute byte range by re-parsing the file
/// header the slow, generic way, so the reader's mapping is checked against a
/// second parse rather than against itself.
fn independent_locate(bytes: &[u8], want: &str) -> (Vec<u64>, u32, usize, usize) {
    let mut p = 0usize;
    let rd_u32 = |p: &mut usize| {
        let v = u32::from_le_bytes(bytes[*p..*p + 4].try_into().unwrap());
        *p += 4;
        v
    };
    let rd_u64 = |p: &mut usize| {
        let v = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v
    };
    assert_eq!(rd_u32(&mut p), MAGIC);
    assert_eq!(rd_u32(&mut p), 3);
    let n_tensors = rd_u64(&mut p);
    let n_meta = rd_u64(&mut p);

    let mut alignment = 32u64;
    let skip_value = |p: &mut usize, tag: u32| {
        // Recursion via an explicit stack to keep the closure non-recursive.
        let mut stack = vec![tag];
        while let Some(t) = stack.pop() {
            match t {
                0 | 1 | 7 => *p += 1,
                2 | 3 => *p += 2,
                4..=6 => *p += 4,
                10..=12 => *p += 8,
                8 => {
                    let len = rd_u64(p) as usize;
                    *p += len;
                }
                9 => {
                    let elem = rd_u32(p);
                    let count = rd_u64(p);
                    for _ in 0..count {
                        stack.push(elem);
                    }
                }
                _ => panic!("bad tag {t}"),
            }
        }
    };
    for _ in 0..n_meta {
        let klen = rd_u64(&mut p) as usize;
        let key = std::str::from_utf8(&bytes[p..p + klen]).unwrap().to_owned();
        p += klen;
        let tag = rd_u32(&mut p);
        if key == "general.alignment" {
            assert_eq!(tag, 4);
            alignment = rd_u32(&mut p) as u64;
        } else {
            skip_value(&mut p, tag);
        }
    }

    let mut found = None;
    for _ in 0..n_tensors {
        let nlen = rd_u64(&mut p) as usize;
        let name = std::str::from_utf8(&bytes[p..p + nlen]).unwrap().to_owned();
        p += nlen;
        let ndims = rd_u32(&mut p) as usize;
        let dims: Vec<u64> = (0..ndims).map(|_| rd_u64(&mut p)).collect();
        let ggml_type = rd_u32(&mut p);
        let offset = rd_u64(&mut p);
        if name == want {
            found = Some((dims, ggml_type, offset));
        }
    }
    let (dims, ggml_type, offset) = found.unwrap_or_else(|| panic!("{want} not found"));
    let data_start = p.next_multiple_of(alignment as usize);
    (dims, ggml_type, data_start, offset as usize)
}

#[test]
fn decodes_a_real_tensor_from_the_target_file() {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This test decodes a tensor from the real model file and is mandatory: the\n\
             synthetic files exercise the parser, but only real bytes prove the reader\n\
             and the kernel agree on the q4_0 layout. Its absence is a failure, never a\n\
             skip, because a run that quietly omits it looks identical to one that\n\
             passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    let raw = fs::read(&path).expect("read STRIDE_GGUF file");
    let g = Gguf::open(Path::new(&path)).expect("open real gguf");

    // Real metadata: the known Llama 3 8B dimensions. A metadata parse error on
    // the real file's variable-length keys shows up here.
    assert_eq!(g.architecture, "llama");
    assert_eq!(g.dims.block_count, 32, "block_count");
    assert_eq!(g.dims.embedding_length, 4096, "embedding_length");
    assert_eq!(g.dims.feed_forward_length, 14336, "feed_forward_length");
    assert_eq!(g.dims.head_count, 32, "head_count");
    assert_eq!(g.dims.head_count_kv, 8, "head_count_kv");

    let name = "blk.0.attn_q.weight";
    let t = g.q4_0(name).expect("attn_q is q4_0");
    // [4096, 4096] -> 4096*4096/32 = 524288 blocks. Wrong shape math fails here.
    assert_eq!(t.dims, vec![4096, 4096], "attn_q dims");
    assert_eq!(t.block_count(), 4096 * 4096 / QK, "attn_q block count");

    // The reader's bytes must equal the bytes an independent parse locates.
    let (dims, ggml_type, data_start, offset) = independent_locate(&raw, name);
    assert_eq!(dims, t.dims);
    assert_eq!(ggml_type, 2);
    let abs = data_start + offset;
    assert_eq!(
        t.blocks,
        &raw[abs..abs + t.blocks.len()],
        "reader tensor bytes differ from an independent locate"
    );

    // A slice of real blocks decodes correctly and stays in the q4_0 range.
    for i in 0..64usize {
        let block = t.block(i).expect("block in range");
        let got = dequant_block(block);
        let want = expand_block(block);
        let scale = f16_obvious(u16::from_le_bytes([block[0], block[1]]));
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "block {i} weight {j}");
            assert!(g.is_finite(), "block {i} weight {j} not finite");
            assert!(
                *g >= -8.0 * scale.abs() - 0.0 && *g <= 7.0 * scale.abs() + 0.0
                    || scale < 0.0,
                "block {i} weight {j} out of q4_0 range"
            );
        }
    }
}
