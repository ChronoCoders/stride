//! The embedding gate: exact agreement with the llama.cpp oracle.
//!
//! Zero tolerance. No accumulation happens in a lookup, so both sides decode
//! the same q4_0 bytes with the same block layout and must agree bit for bit.
//! A difference here means the layout or the dequant is wrong, not rounding.
//!
//! Every element of every row is compared. A sampled comparison would hide a
//! transposition, which is the whole reason the oracle dump was patched to
//! print full rows.

#[path = "data/embed_reference.rs"]
mod embed_reference;

use std::path::Path;

use embed_reference::{DIM, EMBEDDING, PROMPT, TOKENS};
use stride_forward::{Embedding, ForwardError};
use stride_gguf::Gguf;

/// The mapping holds a raw pointer, so it is not shareable across threads.
/// Opening is a mmap plus a metadata scan that records spans rather than
/// materializing them, so per-test opens stay cheap.
fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
            Ok(p) => p,
            Err(_) => panic!(
                "STRIDE_GGUF is not set.\n\
                 \n\
                 This gate checks the embedding lookup against a llama.cpp oracle dump and\n\
                 is mandatory: its absence is a failure, never a skip, because a run that\n\
                 quietly omits it looks identical to one that passed it.\n\
                 \n\
                 Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
            ),
        };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

fn embedding(g: &Gguf) -> Embedding<'_> {
    let tensor = g.q4_0("token_embd.weight").expect("token_embd.weight");
    Embedding::new(&tensor).expect("wrap the embedding tensor")
}

#[test]
fn matches_the_oracle_exactly_on_every_element() {
    let g = gguf();
    let embed = embedding(&g);

    assert_eq!(embed.dim(), DIM, "embedding width");
    assert_eq!(EMBEDDING.len(), TOKENS.len(), "reference row count");

    let got = embed.lookup_sequence(TOKENS).expect("lookup the prompt");
    assert_eq!(got.len(), TOKENS.len() * DIM, "flat length");

    for (t, (&id, want)) in TOKENS.iter().zip(EMBEDDING).enumerate() {
        assert_eq!(want.len(), DIM, "reference row {t} width");
        let row = &got[t * DIM..(t + 1) * DIM];
        let offset = embed.row_offset(id).expect("row offset for a valid id");

        for (i, (g, w)) in row.iter().zip(*want).enumerate() {
            // Compared as bit patterns so that a mismatch cannot be masked by a
            // formatted print, and so -0.0 and 0.0 are told apart.
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "embedding mismatch\n  prompt: {PROMPT:?}\n  token index: {t}\n  \
                 token id: {id}\n  row byte offset: {offset}\n  element index: {i}\n  \
                 got:  {g:e} ({:#010x})\n  want: {w:e} ({:#010x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
}

#[test]
fn row_offset_is_derived_from_the_id_and_the_layout() {
    let g = gguf();
    let embed = embedding(&g);

    // 4096 weights per row is 128 blocks of 18 bytes: 2304 bytes per row. A
    // correct-looking vector read from the wrong row is the failure mode here,
    // so the address is checked independently of the lookup that uses it.
    let row_bytes = (DIM / 32) * 18;
    assert_eq!(row_bytes, 2304);

    for &id in &[0u32, 1, 9906, 128000, 128255] {
        assert_eq!(
            embed.row_offset(id),
            Some(id as usize * row_bytes),
            "row offset for token {id}"
        );
    }
    assert_eq!(embed.row_offset(embed.vocab() as u32), None, "past the vocab");
}

#[test]
fn a_token_past_the_vocabulary_is_rejected() {
    let g = gguf();
    let embed = embedding(&g);
    let vocab = embed.vocab();
    let mut out = vec![0.0f32; DIM];

    assert_eq!(
        embed.lookup(vocab as u32, &mut out),
        Err(ForwardError::TokenOutOfRange {
            id: vocab as u32,
            vocab
        })
    );
}

#[test]
fn a_wrong_length_destination_is_rejected() {
    let g = gguf();
    let embed = embedding(&g);
    let mut out = vec![0.0f32; DIM - 1];

    assert_eq!(
        embed.lookup(0, &mut out),
        Err(ForwardError::OutputLen {
            expected: DIM,
            actual: DIM - 1
        })
    );
}

#[test]
fn distinct_tokens_read_distinct_rows() {
    // A row-addressing defect that ignores the id would return the same vector
    // for every token, which every per-token comparison above would still catch
    // only if the reference rows differ. This asserts the difference directly.
    let g = gguf();
    let embed = embedding(&g);

    let a = embed.lookup_sequence(&[9906]).expect("lookup");
    let b = embed.lookup_sequence(&[9907]).expect("lookup");
    assert_ne!(a, b, "two different tokens returned identical embeddings");
}
