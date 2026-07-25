//! Tokenizer behaviour against a tiny hand-built vocabulary.
//!
//! The gate test proves agreement with the real Llama 3 tokenizer; these prove
//! the individual rules in isolation, on a vocabulary small enough to reason
//! about by hand. They need no model file, so they stay fast and are what the
//! mutation campaign runs against.

use std::fs;
use std::path::{Path, PathBuf};

use stride_gguf::Gguf;
use stride_tokenizer::{Tokenizer, TokenizerError};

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
    fn kv_u32(&mut self, key: &str, v: u32) {
        self.str(key);
        self.u32(4);
        self.u32(v);
    }
    fn kv_str(&mut self, key: &str, v: &str) {
        self.str(key);
        self.u32(8);
        self.str(v);
    }
    fn kv_str_array(&mut self, key: &str, items: &[&str]) {
        self.str(key);
        self.u32(9);
        self.u32(8);
        self.u64(items.len() as u64);
        for it in items {
            self.str(it);
        }
    }
    fn kv_i32_array(&mut self, key: &str, items: &[i32]) {
        self.str(key);
        self.u32(9);
        self.u32(5);
        self.u64(items.len() as u64);
        for it in items {
            self.b.extend_from_slice(&it.to_le_bytes());
        }
    }
}

/// The synthetic vocabulary.
///
/// Chosen so each rule has a case that distinguishes it:
/// `abc` is a whole token whose plain merge would differ (ignore_merges);
/// `b c` outranks `a b` so merge order is observable; `<|s|>` is a prefix of
/// `<|s|>!` so special-token tie-breaking is observable.
const TOKENS: [&str; 11] = [
    "a",       // 0
    "b",       // 1
    "c",       // 2
    "Ġ",      // 3
    "ab",      // 4
    "bc",      // 5
    "abc",     // 6
    "!",       // 7
    "<|s|>",   // 8
    "<|s|>!",  // 9
    "<|end|>", // 10
];

const TYPES: [i32; 11] = [1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3];

/// Rank 0 beats rank 1, so `b c` merges before `a b`.
const MERGES: [&str; 2] = ["b c", "a b"];

fn write_gguf(name: &str, tokens: &[&str], types: &[i32], merges: &[&str]) -> PathBuf {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0); // no tensors
    h.u64(15);

    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", 32);
    h.kv_u32("llama.feed_forward_length", 64);
    h.kv_u32("llama.attention.head_count", 4);
    h.kv_u32("llama.attention.head_count_kv", 2);
    h.kv_u32("llama.context_length", 128);
    h.kv_str("tokenizer.ggml.model", "gpt2");
    h.kv_str("tokenizer.ggml.pre", "llama-bpe");
    h.kv_str_array("tokenizer.ggml.tokens", tokens);
    h.kv_i32_array("tokenizer.ggml.token_type", types);
    h.kv_str_array("tokenizer.ggml.merges", merges);
    h.kv_u32("tokenizer.ggml.bos_token_id", 10);
    h.kv_u32("tokenizer.ggml.eos_token_id", 10);

    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::write(&path, &h.b).unwrap();
    path
}

fn tokenizer(name: &str) -> Tokenizer {
    let path = write_gguf(name, &TOKENS, &TYPES, &MERGES);
    let gguf = Gguf::open(&path).expect("open synthetic gguf");
    Tokenizer::load(&gguf).expect("load synthetic tokenizer")
}

#[test]
fn merges_apply_in_rank_order() {
    // "abcc" is not a vocab token, so it merges. `b c` is rank 0 and `a b` is
    // rank 1, so bc forms first: [a][bc][c]. Merging by highest rank instead
    // would give [ab][c][c].
    let tok = tokenizer("rank.gguf");
    assert_eq!(tok.encode("abcc", false).expect("encode"), vec![0, 5, 2]);
}

#[test]
fn ignore_merges_returns_a_whole_piece_untouched() {
    // "abc" is itself a token, so it is emitted whole. Merging from its bytes
    // would instead produce [a][bc], a different and wrong split.
    let tok = tokenizer("ignore.gguf");
    assert_eq!(tok.encode("abc", false).expect("encode"), vec![6]);
}

#[test]
fn special_tokens_are_emitted_atomically() {
    let tok = tokenizer("special.gguf");
    assert_eq!(tok.encode("a<|s|>b", false).expect("encode"), vec![0, 8, 1]);
    assert_eq!(tok.encode("<|end|>", false).expect("encode"), vec![10]);
}

#[test]
fn specials_are_consumed_in_the_order_they_appear() {
    // Two specials in one string: the earlier one must be taken first, so the
    // text between them is encoded in order rather than skipped.
    let tok = tokenizer("order.gguf");
    assert_eq!(
        tok.encode("a<|s|>b<|end|>c", false).expect("encode"),
        vec![0, 8, 1, 10, 2]
    );
}

#[test]
fn the_longest_special_surface_wins_a_tie() {
    // "<|s|>" is a prefix of "<|s|>!". At the same position the longer surface
    // must win, or the text splits into [<|s|>][!] instead.
    let tok = tokenizer("tie.gguf");
    assert_eq!(tok.encode("<|s|>!", false).expect("encode"), vec![9]);
}

#[test]
fn bos_is_prepended_only_when_asked() {
    let tok = tokenizer("bos.gguf");
    assert_eq!(tok.bos_id(), 10);
    assert_eq!(tok.encode("abc", false).expect("encode"), vec![6]);
    assert_eq!(tok.encode("abc", true).expect("encode"), vec![10, 6]);
}

#[test]
fn decode_inverts_encode() {
    let tok = tokenizer("decode.gguf");
    for text in ["abc", "abcc", "a<|s|>b", "<|s|>!"] {
        let ids = tok.encode(text, false).expect("encode");
        assert_eq!(tok.decode(&ids).expect("decode"), text);
    }
}

#[test]
fn a_wrong_tokenizer_model_is_rejected() {
    let mut h = Builder::new();
    h.u32(MAGIC);
    h.u32(3);
    h.u64(0);
    h.u64(9);
    h.kv_str("general.architecture", "llama");
    h.kv_u32("general.file_type", 2);
    h.kv_u32("llama.block_count", 1);
    h.kv_u32("llama.embedding_length", 32);
    h.kv_u32("llama.feed_forward_length", 64);
    h.kv_u32("llama.attention.head_count", 4);
    h.kv_u32("llama.attention.head_count_kv", 2);
    h.kv_u32("llama.context_length", 128);
    h.kv_str("tokenizer.ggml.model", "spm");
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("wrongmodel.gguf");
    fs::write(&path, &h.b).unwrap();

    let gguf = Gguf::open(&path).expect("open");
    match Tokenizer::load(&gguf) {
        Err(TokenizerError::WrongModel { found }) => assert_eq!(found, "spm"),
        Ok(_) => panic!("expected WrongModel, got a tokenizer"),
        Err(e) => panic!("expected WrongModel, got {e:?}"),
    }
}

#[test]
fn a_merge_naming_an_unknown_symbol_is_rejected() {
    let path = write_gguf("badmerge.gguf", &TOKENS, &TYPES, &["a zzz"]);
    let gguf = Gguf::open(&path).expect("open");
    match Tokenizer::load(&gguf) {
        Err(TokenizerError::UnknownMergeSymbol { symbol, .. }) => assert_eq!(symbol, "zzz"),
        Ok(_) => panic!("expected UnknownMergeSymbol, got a tokenizer"),
        Err(e) => panic!("expected UnknownMergeSymbol, got {e:?}"),
    }
}

#[test]
fn a_malformed_merge_rule_is_rejected() {
    let path = write_gguf("nospace.gguf", &TOKENS, &TYPES, &["abnospace"]);
    let gguf = Gguf::open(&path).expect("open");
    match Tokenizer::load(&gguf) {
        Err(TokenizerError::MalformedMerge { rank: 0 }) => {}
        Ok(_) => panic!("expected MalformedMerge, got a tokenizer"),
        Err(e) => panic!("expected MalformedMerge, got {e:?}"),
    }
}

#[test]
fn token_and_type_length_mismatch_is_rejected() {
    let path = write_gguf("lenmismatch.gguf", &TOKENS, &TYPES[..10], &MERGES);
    let gguf = Gguf::open(&path).expect("open");
    match Tokenizer::load(&gguf) {
        Err(TokenizerError::LengthMismatch { tokens: 11, types: 10 }) => {}
        Ok(_) => panic!("expected LengthMismatch, got a tokenizer"),
        Err(e) => panic!("expected LengthMismatch, got {e:?}"),
    }
}

#[test]
fn an_id_past_the_vocabulary_is_rejected() {
    let tok = tokenizer("oob.gguf");
    match tok.decode(&[999]) {
        Err(TokenizerError::IdOutOfRange { id: 999 }) => {}
        Ok(s) => panic!("expected IdOutOfRange, decoded {s:?}"),
        Err(e) => panic!("expected IdOutOfRange, got {e:?}"),
    }
}
