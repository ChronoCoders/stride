//! The generation gate. See SPEC-GENERATE.md.
//!
//! The headline check is exact id-sequence equality against llama.cpp greedy
//! decoding. "Looks like English" is not a check: every bookkeeping error this
//! unit admits produces fluent text, including taking the position as the count
//! of generated tokens, which restarts the rotary angles at zero.

#[path = "data/generate_reference.rs"]
mod generate_reference;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::OnceLock;

use generate_reference::{EOS_ID, GREEDY_IDS, GREEDY_TEXT, PROMPT};
use stride_forward::SampleConfig;
use stride_generate::{Detokenizer, Generator, capacity_for};
use stride_gguf::Gguf;
use stride_tokenizer::Tokenizer;

struct Counting;

// Per thread, not global: cargo runs tests in parallel and a global counter
// measures the schedule rather than the code.
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn count_allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOCS.set(0);
    COUNTING.set(true);
    let out = f();
    COUNTING.set(false);
    (out, ALLOCS.get())
}

// SAFETY: every method forwards to the system allocator with the layout it was
// given, unchanged, adding only a thread-local counter increment. No pointer is
// created, adjusted or freed here.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // `try_with`: during thread teardown the thread-local is gone, and
        // panicking inside the allocator would abort.
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
            }
        });
        // SAFETY: `layout` is forwarded exactly as received.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` are forwarded exactly as received, and
        // `ptr` came from `System.alloc` with that same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Opened per caller: `Gguf` owns a raw mapping pointer, so it is neither
/// `Send` nor `Sync`. Only the expensive results are shared.
fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate compares generation against a frozen llama.cpp id sequence and is\n\
             mandatory: its absence is a failure, never a skip, because a run that quietly\n\
             omits it looks identical to one that passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

/// The greedy run, done once. Prefill plus 16 tokens is the slow part of this
/// gate, so every test that needs it shares one run.
struct Run {
    prompt_ids: Vec<u32>,
    generated: Vec<u32>,
    /// Text emitted incrementally, one chunk per token, concatenated.
    incremental: String,
    /// Cache length the first generated token attended over.
    keys_for_first: usize,
    /// Absolute position of the first generated token.
    first_position: usize,
    decode_allocations: usize,
    control_allocations: usize,
    eos: u32,
}

fn run() -> &'static Run {
    static R: OnceLock<Run> = OnceLock::new();
    R.get_or_init(|| {
        let g = gguf();
        let tokenizer = Tokenizer::load(&g).expect("tokenizer");
        let prompt_ids = tokenizer.encode(PROMPT, true).expect("encode");
        let capacity =
            capacity_for(prompt_ids.len(), GREEDY_IDS.len() + 1, usize::MAX).expect("capacity");
        let mut g_ = Generator::new(&g, &tokenizer, capacity, 0).expect("generator");

        g_.prefill(&prompt_ids).expect("prefill");
        let first_position = g_.position();
        let keys_for_first = g_.cached_positions();

        let cfg = SampleConfig::greedy();
        let mut detok = Detokenizer::new();
        let mut chunk = String::with_capacity(64);
        let mut incremental = String::with_capacity(256);
        let mut generated = Vec::with_capacity(GREEDY_IDS.len());

        // Measure the steady-state loop, after the first token so any one-off
        // lazy initialisation is outside the window.
        let id0 = g_.step(&cfg).expect("first step");
        generated.push(id0);
        detok.push(&tokenizer, id0, &mut chunk).expect("detok");
        incremental.push_str(&chunk);

        let ((), decode_allocations) = count_allocations(|| {
            for _ in 1..GREEDY_IDS.len() {
                let id = g_.step(&cfg).expect("step");
                if id == g_.eos() {
                    break;
                }
                generated.push(id);
                detok.push(&tokenizer, id, &mut chunk).expect("detok");
                incremental.push_str(&chunk);
            }
        });

        // The counter must be able to see an allocation on this thread, or the
        // zero above proves nothing.
        let (_, control_allocations) =
            count_allocations(|| std::hint::black_box(vec![0u8; 128]));

        detok.finish().expect("no trailing bytes");

        Run {
            prompt_ids,
            generated,
            incremental,
            keys_for_first,
            first_position,
            decode_allocations,
            control_allocations,
            eos: g_.eos(),
        }
    })
}

#[test]
fn greedy_matches_the_llama_cpp_id_sequence_exactly() {
    let r = run();
    assert_eq!(
        r.generated.len(),
        GREEDY_IDS.len(),
        "generated {} ids, oracle has {}",
        r.generated.len(),
        GREEDY_IDS.len()
    );
    if r.generated != GREEDY_IDS {
        let first = r
            .generated
            .iter()
            .zip(GREEDY_IDS)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "greedy diverges from llama.cpp at generated token {first}: \
             stride {:?}, oracle {:?}\n  prompt: {PROMPT:?}\n  stride:  {:?}\n  oracle: {GREEDY_IDS:?}",
            r.generated[first], GREEDY_IDS[first], r.generated
        );
    }
}

#[test]
fn positions_are_absolute_and_include_the_prompt() {
    // Taking the position as the generated-token count restarts the rotary
    // angles at zero. The text stays fluent, so only this can catch it.
    let r = run();
    assert_eq!(
        r.first_position,
        r.prompt_ids.len(),
        "the first generated token must sit at absolute position prompt_len"
    );
    assert_ne!(r.first_position, 0, "prompt length must be non-zero here");
}

#[test]
fn the_first_generated_token_attends_to_the_whole_prompt() {
    // Not prompt_len - 1, which drops the last prompt word and still reads
    // fluently, and not prompt_len + 1, which would read an unwritten slot.
    let r = run();
    assert_eq!(
        r.keys_for_first,
        r.prompt_ids.len(),
        "the first generated token attended over {} keys, prompt is {} tokens",
        r.keys_for_first,
        r.prompt_ids.len()
    );
}

#[test]
fn incremental_detokenisation_equals_whole_sequence_decoding() {
    // The only check that catches a dropped pending byte, which otherwise
    // loses one character somewhere long and reads as a typo.
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let r = run();

    let whole = tokenizer.decode(&r.generated).expect("decode");
    assert_eq!(
        r.incremental.as_bytes(),
        whole.as_bytes(),
        "incremental output differs from whole-sequence decoding"
    );
    assert_eq!(whole, GREEDY_TEXT, "text differs from the oracle's");
}

#[test]
fn a_multi_byte_character_spanning_two_tokens_emits_once_and_correctly() {
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");

    // Text whose characters are multi-byte and which the BPE splits across
    // token boundaries mid-character.
    for text in ["héllo wörld", "日本語のテキスト", "emoji: 🦀🚀", "Ω≈ç√∫"] {
        let ids = tokenizer.encode(text, false).expect("encode");
        let whole = tokenizer.decode(&ids).expect("decode");

        let mut detok = Detokenizer::new();
        let mut chunk = String::new();
        let mut out = String::new();
        for &id in &ids {
            detok.push(&tokenizer, id, &mut chunk).expect("push");
            out.push_str(&chunk);
        }
        detok.finish().expect("no trailing bytes");

        assert_eq!(out, whole, "incremental differs for {text:?}");
        assert_eq!(out, text, "round trip differs for {text:?}");
    }
}

#[test]
fn a_partial_character_is_held_back_rather_than_emitted_broken() {
    // Directly: feed the bytes of a multi-byte character split across two
    // pushes and check nothing is emitted until it completes.
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let ids = tokenizer.encode("🦀", false).expect("encode");
    assert!(ids.len() > 1, "the crab must span more than one token here");

    let mut detok = Detokenizer::new();
    let mut chunk = String::new();
    let mut out = String::new();
    for (n, &id) in ids.iter().enumerate() {
        detok.push(&tokenizer, id, &mut chunk).expect("push");
        out.push_str(&chunk);
        if n + 1 < ids.len() {
            assert!(
                detok.pending() > 0 || out.is_empty() || out.chars().all(|c| c != '\u{FFFD}'),
                "a partial character escaped as replacement bytes"
            );
        }
    }
    detok.finish().expect("no trailing bytes");
    assert_eq!(out, "🦀");
}

#[test]
fn eos_comes_from_metadata_and_is_never_emitted() {
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let r = run();

    // From metadata, not a literal. For this file it is <|eot_id|> and not the
    // <|end_of_text|> a hardcode would reach for.
    assert_eq!(r.eos, tokenizer.eos_id(), "EOS must come from the tokenizer");
    assert_eq!(r.eos, EOS_ID, "EOS id changed; the reference must be re-cut");
    assert_ne!(r.eos, 128001, "128001 is the id a hardcode would pick");

    // Never emitted as text.
    assert!(
        !r.generated.contains(&r.eos),
        "EOS appears in the emitted id sequence"
    );
    let eos_text = tokenizer.decode(&[r.eos]).expect("decode eos");
    assert!(
        !r.incremental.contains(&eos_text),
        "the EOS surface {eos_text:?} was emitted as text"
    );
}

#[test]
fn generation_stops_at_a_real_eos_without_feeding_or_emitting_it() {
    // The greedy run above never samples EOS, so every EOS assertion made
    // against it passes vacuously. This drives generation to an actual EOS by
    // wrapping the prompt in Llama 3's chat markers, which the tokenizer emits
    // atomically, and which makes the model answer and stop.
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let framed = "<|start_header_id|>user<|end_header_id|>\n\n\
                  The capital of France is<|eot_id|>\
                  <|start_header_id|>assistant<|end_header_id|>\n\n";
    let ids = tokenizer.encode(framed, true).expect("encode");
    let mut g_ = Generator::new(
        &g,
        &tokenizer,
        capacity_for(ids.len(), 12, usize::MAX).expect("capacity"),
        0,
    )
    .expect("generator");
    g_.prefill(&ids).expect("prefill");

    let cfg = SampleConfig::greedy();
    let mut detok = Detokenizer::new();
    let mut chunk = String::new();
    let mut text = String::new();
    let mut generated = Vec::new();
    let mut hit_eos = false;

    for _ in 0..12 {
        let before = g_.position();
        let id = g_.step(&cfg).expect("step");
        if id == g_.eos() {
            hit_eos = true;
            // EOS must not advance the sequence: it is not fed back.
            assert_eq!(
                g_.position(),
                before,
                "EOS advanced the position, so it was fed into the cache"
            );
            break;
        }
        generated.push(id);
        detok.push(&tokenizer, id, &mut chunk).expect("detok");
        text.push_str(&chunk);
    }
    detok.finish().expect("no trailing bytes");

    eprintln!("framed prompt produced {generated:?} then EOS={hit_eos}, text {text:?}");
    assert!(
        hit_eos,
        "generation never reached EOS in 12 tokens, so this test proves nothing \
         about EOS handling; text was {text:?}"
    );
    assert!(
        !generated.contains(&g_.eos()),
        "EOS appears in the emitted ids"
    );
    let eos_surface = tokenizer.decode(&[g_.eos()]).expect("decode eos");
    assert!(
        !text.contains(&eos_surface),
        "the EOS surface {eos_surface:?} was emitted as text: {text:?}"
    );
    assert!(!text.is_empty(), "nothing was generated before EOS");
}

#[test]
fn the_decode_loop_allocates_nothing() {
    let r = run();
    assert_eq!(
        r.decode_allocations, 0,
        "the decode loop performed {} allocations; every buffer is reserved up front",
        r.decode_allocations
    );
    assert!(
        r.control_allocations > 0,
        "the allocation counter never fires, so the zero above proves nothing"
    );
}

#[test]
fn generation_is_reproducible_from_a_seed() {
    // Sampled, not greedy, so the generator is actually exercised. Short, since
    // each token is a full forward pass.
    const SEED: u64 = 0x51DE_5EED;
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let ids = tokenizer.encode(PROMPT, true).expect("encode");
    let cfg = SampleConfig {
        temperature: 0.9,
        top_k: 40,
        top_p: 0.95,
    };

    let mut out = Vec::new();
    for _ in 0..2 {
        let mut g_ = Generator::new(
            &g,
            &tokenizer,
            capacity_for(ids.len(), 4, usize::MAX).expect("capacity"),
            SEED,
        )
        .expect("generator");
        g_.prefill(&ids).expect("prefill");
        let mut got = Vec::new();
        for _ in 0..3 {
            let id = g_.step(&cfg).expect("step");
            if id == g_.eos() {
                break;
            }
            got.push(id);
        }
        out.push(got);
    }
    eprintln!("seed {SEED:#x}, ids {:?}", out[0]);
    assert_eq!(out[0], out[1], "same seed produced a different sequence");
}
