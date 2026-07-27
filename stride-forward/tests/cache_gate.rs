//! The paged cache gate. See SPEC-CACHE.md.
//!
//! Two comparisons, and they answer different questions. **Two-pass
//! equivalence** runs the fixed prompt through the uncached path and then
//! token by token through the cache and compares the logits with no tolerance
//! at all: both sides are stride doing the same arithmetic in the same order,
//! so any difference is the cache being wrong. **Oracle agreement** then checks
//! the cached path against llama.cpp under the cumulative bound, because
//! equivalence alone cannot notice that both paths have drifted together.
//!
//! The prompt is 40 tokens so it crosses two page boundaries. A cache that
//! works inside one page and fails at the second is the expected failure mode,
//! and the two-token prompt step 4 uses cannot see it.

#[path = "data/cache_reference.rs"]
mod cache_reference;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::OnceLock;
use std::cell::Cell;

use cache_reference::{
    BOUNDARIES_CROSSED, LAYER_LAST_ROW, LOGITS, LOGITS_WIDTH, N_LAYERS, N_TOKENS, PROMPT,
    RESULT_NORM, RESULT_NORM_WIDTH, TOKENS,
};
use stride_forward::rmsnorm::EPS_KEY;
use stride_forward::rope::{DIM_COUNT_KEY, FREQ_BASE_KEY};
use stride_forward::{
    Attention, Decoder, FeedForward, KvCache, Layer, Model, ModelWeights, PAGE_LEN, POISON, Rope,
    Unembedding, attend_cached,
};
use stride_gguf::{Gguf, Q6KTensor};

/// SPEC-FORWARD.md, the accumulating pass at depth `n`.
const TOLERANCE_Q4_0: f32 = 1.4e-2;

fn cumulative_bound(n: usize) -> f32 {
    TOLERANCE_Q4_0 * ((n + 1) as f32).sqrt()
}

/// Counts allocations so "no allocation during generation" is measured rather
/// than asserted in a comment.
struct Counting;

// Per thread, not global. cargo runs tests in parallel, so a global counter
// enabled here would also count allocations made by the other tests on their
// own threads, and the measurement would depend on the schedule rather than on
// the code. A global version of this counter did exactly that in the sampling
// gate, reporting an allocation for code that makes none.
//
// `const`-initialised `Cell`s with no destructor, so touching the thread-local
// cannot itself allocate and cannot recurse into this allocator.
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every method forwards to the system allocator with the layout it was
// given, unchanged, and only adds a thread-local counter increment. No pointer
// is created, adjusted or freed here.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // `try_with` rather than `with`: during thread teardown the
        // thread-local is gone, and panicking inside the allocator would abort.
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

/// Opened per caller rather than shared: `Gguf` owns a raw mapping pointer and
/// so is neither `Send` nor `Sync`. Only the expensive *results* are cached,
/// in `runs`, and those are plain data.
fn gguf() -> Gguf {
    {
        let path = match std::env::var("STRIDE_GGUF") {
            Ok(p) => p,
            Err(_) => panic!(
                "STRIDE_GGUF is not set.\n\
                 \n\
                 This gate checks the paged cache against both the uncached path and a\n\
                 llama.cpp oracle dump, and is mandatory: its absence is a failure, never a\n\
                 skip, because a run that quietly omits it looks identical to one that\n\
                 passed it.\n\
                 \n\
                 Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
            ),
        };
        Gguf::open(Path::new(&path)).expect("open the real gguf")
    }
}

fn model(g: &Gguf) -> Model {
    let n_head = g.dims.head_count as usize;
    let hidden = g.dims.embedding_length as usize;
    let head_dim = hidden / n_head;
    let eps = g.meta_f32(EPS_KEY).expect("eps");
    let layer = Layer::new(
        hidden,
        eps,
        Attention::new(n_head, g.dims.head_count_kv as usize, head_dim).expect("attention"),
        Rope::new(
            g.meta_f32(FREQ_BASE_KEY).expect("freq_base"),
            g.meta_u32(DIM_COUNT_KEY).expect("rope dims") as usize,
        )
        .expect("rope"),
        FeedForward::new(hidden, g.dims.feed_forward_length as usize).expect("ffn"),
    );
    Model::new(layer, hidden, eps, g.meta_u32("llama.vocab_size").expect("vocab") as usize)
}

fn hexrow(s: &str) -> Vec<f32> {
    s.split_whitespace()
        .map(|w| f32::from_bits(u32::from_str_radix(w, 16).expect("hex word")))
        .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch in comparison");
    let n = want.len() as f64;
    let rms_w = (want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / n).sqrt();
    let rms_e = (got
        .iter()
        .zip(want)
        .map(|(a, b)| {
            let d = f64::from(*a) - f64::from(*b);
            d * d
        })
        .sum::<f64>()
        / n)
        .sqrt();
    (rms_e / rms_w) as f32
}

fn embedding(g: &Gguf) -> Vec<f32> {
    let tensor = g.q4_0("token_embd.weight").expect("token_embd.weight");
    stride_forward::Embedding::new(&tensor)
        .expect("embedding")
        .lookup_sequence(TOKENS)
        .expect("lookup")
}

fn unembedding<'a>(w: &'a ModelWeights<'a>) -> Unembedding<'a> {
    let t = w.output.as_ref().expect("the Q6_K unembedding loaded");
    Unembedding::new(Q6KTensor {
        dims: t.dims.clone(),
        blocks: t.blocks,
    })
    .expect("unembedding")
}

/// Both passes, computed once. Each is a full 40-token run and the whole gate
/// needs them, so running them per test would multiply the cost by the number
/// of tests rather than by the number of passes.
struct Runs {
    uncached_logits: Vec<f32>,
    cached_logits: Vec<f32>,
    cached_result_norm: Vec<f32>,
    cached_layer_last: Vec<Vec<f32>>,
    step_allocations: usize,
    control_allocations: usize,
}

fn runs() -> &'static Runs {
    static R: OnceLock<Runs> = OnceLock::new();
    R.get_or_init(|| {
        let g = gguf();
        let m = model(&g);
        let w = ModelWeights::load(&g).expect("weights");
        let u = unembedding(&w);
        let hidden = g.dims.embedding_length as usize;
        let embd = embedding(&g);
        let positions: Vec<u32> = (0..N_TOKENS as u32).collect();

        // Uncached: the whole prompt in one pass, as step 4 runs it.
        let trace = m.forward(&embd, &w, &positions).expect("uncached forward");
        let last = &trace.result_norm[trace.result_norm.len() - hidden..];
        let uncached_logits = m.logits(last, &w).expect("uncached logits");

        // Cached: one token at a time, each step reading every earlier token
        // from the pages rather than recomputing it.
        let mut d = Decoder::new(&m, &w, N_TOKENS).expect("decoder");
        let mut cached_logits = vec![0.0f32; LOGITS_WIDTH];
        let mut step_allocations = 0usize;
        let mut control_allocations = 0usize;
        for (position, row) in embd.chunks_exact(hidden).enumerate() {
            // Measure one steady-state step, after the first page boundary so
            // the page table is already warm and any growth would show.
            let measure = position == N_TOKENS - 1;
            if measure {
                ALLOCS.set(0);
                COUNTING.set(true);
            }
            d.step(&m, &w, row, position).expect("cached step");
            if measure {
                d.logits_into(&u, &mut cached_logits).expect("cached logits");
                COUNTING.set(false);
                step_allocations = ALLOCS.get();

                // The counter must be able to see an allocation on this
                // thread, or the zero above is vacuous.
                ALLOCS.set(0);
                COUNTING.set(true);
                std::hint::black_box(vec![0u8; 64]);
                COUNTING.set(false);
                control_allocations = ALLOCS.get();
            }
        }

        let cached_layer_last = (0..N_LAYERS)
            .map(|n| d.layer_output(n).expect("layer output").to_vec())
            .collect();

        Runs {
            uncached_logits,
            cached_logits,
            cached_result_norm: d.result_norm().to_vec(),
            cached_layer_last,
            step_allocations,
            control_allocations,
        }
    })
}

#[test]
fn the_prompt_crosses_at_least_two_page_boundaries() {
    // The whole point of the prompt length. A cache that works inside one page
    // and fails at the second passes every shorter test.
    assert_eq!(PAGE_LEN, 16, "page length changed; the prompt must be re-checked");
    assert_eq!(TOKENS.len(), N_TOKENS, "token count");
    // Derived from the token slice itself, not from the recorded constant, so
    // this cannot fold to a compile-time truth about a number the generator
    // wrote down.
    let crossed = (TOKENS.len() - 1) / PAGE_LEN;
    assert_eq!(BOUNDARIES_CROSSED, crossed, "recorded boundary count");
    assert!(
        crossed >= 2,
        "prompt of {} tokens crosses only {crossed} page boundaries",
        TOKENS.len()
    );
}

#[test]
fn the_cached_and_uncached_logits_are_identical() {
    let r = runs();
    assert_eq!(r.cached_logits.len(), r.uncached_logits.len(), "logit width");

    // No tolerance. Both sides are stride, same weights, same arithmetic, same
    // order. A tolerance here would be somewhere for a real defect to live.
    let mut worst: Option<(usize, f32, f32)> = None;
    let mut differing = 0usize;
    for (i, (c, u)) in r.cached_logits.iter().zip(&r.uncached_logits).enumerate() {
        if c.to_bits() != u.to_bits() {
            differing += 1;
            let d = (f64::from(*c) - f64::from(*u)).abs() as f32;
            if worst.is_none_or(|(_, _, w)| d > w) {
                worst = Some((i, d, d));
            }
        }
    }
    if let Some((i, _, _)) = worst {
        panic!(
            "cached and uncached logits differ in {differing} of {} entries; \
             first-worst at token id {i}: cached {:e}, uncached {:e}\n  prompt: {PROMPT:?}",
            r.cached_logits.len(),
            r.cached_logits[i],
            r.uncached_logits[i]
        );
    }
}

#[test]
fn the_cached_pass_matches_the_oracle_under_the_cumulative_bound() {
    let r = runs();
    let g = gguf();
    let hidden = g.dims.embedding_length as usize;

    assert_eq!(RESULT_NORM_WIDTH, hidden, "final norm width");
    let bound = cumulative_bound(N_LAYERS - 1);

    for (n, row) in LAYER_LAST_ROW.iter().enumerate() {
        let rel = relative(&r.cached_layer_last[n], &hexrow(row));
        let b = cumulative_bound(n);
        assert!(
            rel <= b,
            "cached layer {n} exceeds the cumulative bound: {rel:e} > {b:e}"
        );
    }

    let rel = relative(&r.cached_result_norm, &hexrow(RESULT_NORM));
    eprintln!("cached result_norm: {rel:e}, permitted {bound:e}");
    assert!(rel <= bound, "cached result_norm exceeds the bound: {rel:e}");

    let logit_bound = (bound * bound + (7.35 / 439.9) * (7.35 / 439.9)).sqrt();
    let rel = relative(&r.cached_logits, &hexrow(LOGITS));
    eprintln!("cached logits: {rel:e}, permitted {logit_bound:e}");
    assert!(rel <= logit_bound, "cached logits exceed the bound: {rel:e}");
}

#[test]
fn a_generation_step_allocates_nothing() {
    // Measured with a counting global allocator, not asserted in a comment.
    let r = runs();
    assert_eq!(
        r.step_allocations, 0,
        "a steady-state step plus its logit projection performed {} allocations; \
         every buffer is supposed to be reserved in Decoder::new",
        r.step_allocations
    );
    assert!(
        r.control_allocations > 0,
        "the allocation counter never fires, so the zero above proves nothing"
    );
}

// ---------------------------------------------------------------------------
// The parts that fail silently, each demonstrated rather than argued.
// ---------------------------------------------------------------------------

#[test]
fn rope_at_a_page_relative_position_differs_from_the_absolute_one() {
    // The defining silent failure. Position 17 sits in page 1 at slot 1, and
    // rotating by 1 instead of 17 leaves every shape and magnitude intact.
    let g = gguf();
    let rope = Rope::new(
        g.meta_f32(FREQ_BASE_KEY).expect("freq_base"),
        g.meta_u32(DIM_COUNT_KEY).expect("rope dims") as usize,
    )
    .expect("rope");
    let head_dim = 128;
    let n_kv = g.dims.head_count_kv as usize;

    let base: Vec<f32> = (0..n_kv * head_dim)
        .map(|i| ((i % 37) as f32 - 18.0) / 19.0)
        .collect();
    let absolute = 17u32;
    let page_relative = absolute % PAGE_LEN as u32;
    assert_ne!(absolute, page_relative, "the two must differ for this to test anything");

    let mut a = base.clone();
    let mut b = base.clone();
    rope.apply(&mut a, head_dim, n_kv, &[absolute]).expect("absolute");
    rope.apply(&mut b, head_dim, n_kv, &[page_relative]).expect("relative");

    let rel = relative(&a, &b);
    eprintln!("rope at position {absolute} versus {page_relative}: relative rms {rel:e}");
    assert!(
        rel > TOLERANCE_Q4_0,
        "a page-relative position produced nearly the same K ({rel:e}), so the gate \
         could not distinguish it"
    );

    // And at position 0 the two coincide exactly, which is why a decoder tested
    // only on the first token cannot see this defect at all.
    let (mut z0, mut z1) = (base.clone(), base.clone());
    rope.apply(&mut z0, head_dim, n_kv, &[0]).expect("zero");
    rope.apply(&mut z1, head_dim, n_kv, &[0 % PAGE_LEN as u32]).expect("zero relative");
    assert_eq!(z0, z1, "position 0 must be the one case where the defect hides");
}

#[test]
fn each_layer_reads_only_its_own_pages() {
    // Every page has identical shape, so a wrong layer stride reads a real page
    // and produces a full, plausible tensor.
    let g = gguf();
    let n_kv = g.dims.head_count_kv as usize;
    let head_dim = 128;
    let n_layers = g.dims.block_count as usize;
    let mut c = KvCache::new(n_layers, n_kv, head_dim, 40).expect("cache");
    let tv = c.token_values();

    for position in 0..3 {
        c.reserve(position).expect("reserve");
        c.commit(position).expect("commit");
        for layer in 0..n_layers {
            // A value unique to (layer, position), so a cross-layer read is
            // arithmetically visible and not merely different by luck.
            let k: Vec<f32> = (0..tv).map(|i| (layer * 1000 + position) as f32 + i as f32).collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            c.write(layer, position, &k, &v).expect("write");
        }
    }

    let mut kb = vec![0.0f32; 40 * tv];
    let mut vb = vec![0.0f32; 40 * tv];
    for layer in 0..n_layers {
        let n = c.gather_into(layer, &mut kb, &mut vb).expect("gather");
        assert_eq!(n, 3, "committed length");
        for position in 0..3 {
            let at = position * tv;
            let want = (layer * 1000 + position) as f32;
            assert_eq!(kb[at], want, "layer {layer} position {position} read another layer's K");
            assert_eq!(vb[at], -want, "layer {layer} position {position} read another layer's V");
        }
    }
}

#[test]
fn the_page_layout_is_keyed_on_key_value_heads_not_query_heads() {
    // 8 key/value heads, not 32. A layout sized for query heads would work,
    // waste four times the memory, and agree with every test that did not
    // check the head count.
    let g = gguf();
    let n_kv = g.dims.head_count_kv as usize;
    let n_head = g.dims.head_count as usize;
    let head_dim = 128;
    let c = KvCache::new(2, n_kv, head_dim, 40).expect("cache");

    assert_eq!(c.n_kv_heads(), n_kv, "cache is keyed on the kv head count");
    assert_eq!(c.token_values(), n_kv * head_dim);
    assert_ne!(
        c.token_values(),
        n_head * head_dim,
        "kv and query head counts coincide, so this check proves nothing"
    );

    // Head stride: writing a marker into head h must land only in head h.
    let mut c = c;
    c.reserve(0).expect("reserve");
    c.commit(0).expect("commit");
    let mut k = vec![0.0f32; c.token_values()];
    let mut v = vec![0.0f32; c.token_values()];
    for h in 0..n_kv {
        k[h * head_dim] = (h + 1) as f32;
        v[h * head_dim] = -((h + 1) as f32);
    }
    c.write(0, 0, &k, &v).expect("write");
    let mut kb = vec![0.0f32; c.token_values()];
    let mut vb = vec![0.0f32; c.token_values()];
    c.gather_into(0, &mut kb, &mut vb).expect("gather");
    for h in 0..n_kv {
        assert_eq!(kb[h * head_dim], (h + 1) as f32, "K head {h} moved");
        assert_eq!(vb[h * head_dim], -((h + 1) as f32), "V head {h} moved");
    }
}

#[test]
fn a_freed_page_is_poisoned_and_the_poison_is_detectable() {
    let g = gguf();
    let n_kv = g.dims.head_count_kv as usize;
    let head_dim = 128;
    let mut c = KvCache::new(1, n_kv, head_dim, 40).expect("cache");
    let tv = c.token_values();

    c.reserve(0).expect("reserve");
    c.commit(0).expect("commit");
    c.write(0, 0, &vec![1.0f32; tv], &vec![2.0f32; tv]).expect("write");
    assert!(c.mapped_pages() > 0, "a page was mapped");

    c.clear();
    assert_eq!(c.len(), 0, "cleared");
    assert_eq!(c.mapped_pages(), 0, "every page returned to the free list");

    // Reuse the page. Nothing written, so every slot still holds poison, and
    // the poison must be reachable or the defence is untested.
    c.reserve(0).expect("re-reserve");
    c.commit(0).expect("re-commit");
    let mut kb = vec![0.0f32; tv];
    let mut vb = vec![0.0f32; tv];
    c.gather_into(0, &mut kb, &mut vb).expect("gather");
    assert!(POISON.is_nan(), "poison must be a NaN, not a plausible activation");
    assert!(
        kb.iter().all(|x| x.is_nan()) && vb.iter().all(|x| x.is_nan()),
        "a reused page did not hold poison, so a stale read would be invisible"
    );

    // And it propagates: poison reaching attention produces NaN rather than a
    // plausible number, which is the whole reason poison is NaN and not zero.
    let a = Attention::new(g.dims.head_count as usize, n_kv, head_dim).expect("attention");
    let q = vec![0.5f32; a.n_head() * head_dim];
    let mut scores = vec![0.0f32; 1];
    let mut out = vec![0.0f32; a.n_head() * head_dim];
    attend_cached(&a, &q, &kb, &vb, 0, 1, &mut scores, &mut out).expect("attend");
    assert!(
        out.iter().any(|x| x.is_nan()),
        "poison reached attention without producing a NaN, so a stale read could pass"
    );
}

#[test]
fn the_real_cached_run_never_lets_poison_reach_the_output() {
    // The other half of the poison check: on the real path it never arrives.
    let r = runs();
    assert!(
        r.cached_logits.iter().all(|x| x.is_finite()),
        "a NaN or infinity reached the logits, which is what poison looks like \
         when a page is read before it is written"
    );
    assert!(r.cached_result_norm.iter().all(|x| x.is_finite()));
    for (n, row) in r.cached_layer_last.iter().enumerate() {
        assert!(row.iter().all(|x| x.is_finite()), "layer {n} produced a non-finite value");
    }
}

#[test]
fn a_query_cannot_attend_to_a_later_position_in_the_same_page() {
    // Slots after the sequence end hold poison or, later, a future token. Two
    // independent things keep that safe and both are checked here.
    let g = gguf();
    let n_kv = g.dims.head_count_kv as usize;
    let head_dim = 128;
    let a = Attention::new(g.dims.head_count as usize, n_kv, head_dim).expect("attention");
    let mut c = KvCache::new(1, n_kv, head_dim, 40).expect("cache");
    let tv = c.token_values();

    // Six real positions, all inside one page.
    for position in 0..6 {
        c.reserve(position).expect("reserve");
        c.commit(position).expect("commit");
        let k: Vec<f32> = (0..tv).map(|i| ((position + i) % 11) as f32 / 7.0).collect();
        let v: Vec<f32> = k.iter().map(|x| x * 0.5).collect();
        c.write(0, position, &k, &v).expect("write");
    }

    let mut kb = vec![0.0f32; 40 * tv];
    let mut vb = vec![0.0f32; 40 * tv];
    let n_keys = c.gather_into(0, &mut kb, &mut vb).expect("gather");
    assert_eq!(n_keys, 6, "the gather span is the committed length, not the page size");

    // The gather stopped at the sequence end even though the page holds 16
    // slots, so the poison in slots 6..16 was never visited.
    let q = vec![0.25f32; a.n_head() * head_dim];
    let mut scores = vec![0.0f32; 40];
    let mut early = vec![0.0f32; a.n_head() * head_dim];
    let span = n_keys * tv;
    attend_cached(&a, &q, &kb[..span], &vb[..span], 3, n_keys, &mut scores, &mut early)
        .expect("attend");
    assert!(early.iter().all(|x| x.is_finite()), "poison was visited");

    // A query at position 3 must ignore keys 4 and 5 entirely. Changing them
    // must not change its output.
    let mut kb2 = kb.clone();
    let mut vb2 = vb.clone();
    for position in 4..6 {
        for i in 0..tv {
            kb2[position * tv + i] = 99.0;
            vb2[position * tv + i] = -99.0;
        }
    }
    let mut after = vec![0.0f32; a.n_head() * head_dim];
    attend_cached(&a, &q, &kb2[..span], &vb2[..span], 3, n_keys, &mut scores, &mut after)
        .expect("attend");
    assert_eq!(
        early, after,
        "a query at position 3 changed when positions 4 and 5 changed, so the causal \
         mask is not holding and a later token in the same page is visible"
    );
}

#[test]
fn the_cache_refuses_to_grow_or_to_evict_silently() {
    let g = gguf();
    let n_kv = g.dims.head_count_kv as usize;
    let mut c = KvCache::new(1, n_kv, 128, 4).expect("cache");
    let tv = c.token_values();
    for position in 0..4 {
        c.reserve(position).expect("reserve");
        c.commit(position).expect("commit");
        c.write(0, position, &vec![1.0f32; tv], &vec![1.0f32; tv]).expect("write");
    }
    // Past capacity: a named error, not a wrap and not a dropped oldest token.
    assert_eq!(
        c.reserve(4),
        Err(stride_forward::ForwardError::CacheFull {
            position: 4,
            max_tokens: 4
        })
    );
    assert_eq!(c.len(), 4, "the failed reserve did not disturb the sequence");
}

#[test]
fn positions_must_be_committed_in_order_and_without_gaps() {
    let g = gguf();
    let mut c = KvCache::new(1, g.dims.head_count_kv as usize, 128, 40).expect("cache");
    c.reserve(0).expect("reserve");
    c.commit(0).expect("commit");
    c.reserve(2).expect("reserve");
    assert_eq!(
        c.commit(2),
        Err(stride_forward::ForwardError::CachePosition {
            expected: 1,
            actual: 2
        }),
        "a gap in the positions would make the rotary angles mean the wrong thing"
    );
}
