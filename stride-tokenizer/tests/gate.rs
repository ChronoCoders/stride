//! The gate: byte-exact agreement with the real Llama 3 tokenizer.
//!
//! `data/reference_pairs.rs` was frozen from llama.cpp's llama-tokenize against
//! the target GGUF. These tests load the tokenizer from the real file named by
//! `STRIDE_GGUF` and assert exact id-vector equality and a lossless round trip.
//! They fail loudly if the variable is unset.

#[path = "data/reference_pairs.rs"]
mod reference_pairs;

use std::path::Path;
use std::sync::OnceLock;

use reference_pairs::PAIRS;
use stride_gguf::Gguf;
use stride_tokenizer::Tokenizer;

/// The vocabulary is 128k tokens and 280k merges; loading it per test would
/// parse it once per test in parallel. Built once and shared read-only.
fn shared() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let path = match std::env::var("STRIDE_GGUF") {
            Ok(p) => p,
            Err(_) => panic!(
                "STRIDE_GGUF is not set.\n\
                 \n\
                 This gate checks the tokenizer against the real Llama 3 vocabulary and is\n\
                 mandatory: it is the only test that proves byte-exact agreement with the\n\
                 reference tokenizer. Its absence is a failure, never a skip, because a run\n\
                 that quietly omits it looks identical to one that passed it.\n\
                 \n\
                 Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
            ),
        };
        let gguf = Gguf::open(Path::new(&path)).expect("open the real gguf");
        Tokenizer::load(&gguf).expect("load the tokenizer from gguf")
    })
}

#[test]
fn encodes_every_reference_pair_exactly() {
    let tok = shared();
    for (text, ids) in PAIRS {
        let got = tok.encode(text, false).expect("encode");
        assert_eq!(
            &got, ids,
            "id vector mismatch\n  text: {text:?}\n  got:  {got:?}\n  want: {ids:?}"
        );
    }
}

#[test]
fn decode_round_trips_every_pair() {
    let tok = shared();
    for (text, _) in PAIRS {
        let ids = tok.encode(text, false).expect("encode");
        let back = tok.decode(&ids).expect("decode");
        assert_eq!(&back, text, "round trip is not byte-identical for {text:?}");
    }
}

#[test]
fn bos_is_prepended_only_when_asked() {
    let tok = shared();
    assert_eq!(tok.bos_id(), 128000);
    assert_eq!(tok.eos_id(), 128009);

    let plain = tok.encode("hello world", false).expect("encode");
    let with_bos = tok.encode("hello world", true).expect("encode");
    assert_eq!(with_bos[0], tok.bos_id());
    assert_eq!(&with_bos[1..], plain.as_slice());
}

#[test]
fn ignore_merges_takes_a_whole_piece_token_directly() {
    // " hello" is a single vocabulary token (24748). ignore_merges must return
    // it whole; a plain merge from its bytes would be a different, wrong split.
    let tok = shared();
    assert_eq!(tok.encode(" hello", false).expect("encode"), vec![24748]);
}

#[test]
fn special_ids_decode_to_their_surfaces() {
    let tok = shared();
    assert_eq!(tok.decode(&[128000]).expect("decode"), "<|begin_of_text|>");
    assert_eq!(tok.decode(&[128009]).expect("decode"), "<|eot_id|>");
}
