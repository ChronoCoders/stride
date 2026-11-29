//! The latency instrumentation gate. See SPEC-SERVE.md.
//!
//! The instrument is verified before any figure from it is trusted. Two
//! controls are required and both are here: that the timer measures the region
//! it claims, and that the recorder can fire at all. Without the first the
//! recorder could be timing nothing and every figure would be a plausible small
//! number; without the second a summary of zeros could pass for a fast engine.
//!
//! No absolute figure from this box is a result. It is WSL2 on a two-core part
//! and SPEC.md says figures from it are ratios and sanity checks only.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::{Duration, Instant};

use stride_generate::{Latency, LatencyError};

struct Counting;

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

/// A stand-in for one unit of "model work", so the boundary tests do not need
/// to run a forward pass to establish where the timer sits.
fn timed_region(sleep: Duration) -> u64 {
    let started = Instant::now();
    if !sleep.is_zero() {
        std::thread::sleep(sleep);
    }
    started.elapsed().as_nanos() as u64
}

#[test]
fn the_timer_measures_the_region_it_claims() {
    // Without this the recorder could be timing nothing, and every figure it
    // produced would be a plausible small number.
    const SLEEP: Duration = Duration::from_millis(50);
    let mut l = Latency::with_capacity(8);
    for _ in 0..4 {
        l.push_decode_ns(timed_region(SLEEP)).expect("record");
    }
    let s = l.summary().expect("summary");

    let floor = SLEEP.as_nanos() as u64;
    assert!(
        s.min_ns >= floor,
        "recorded minimum {} ns is below the {} ns actually slept, so the timer \
         is not covering the region",
        s.min_ns,
        floor
    );
    // A generous ceiling: this box is shared and a sleep can overshoot, but an
    // order of magnitude would mean the timer is measuring something else.
    assert!(
        s.max_ns < floor * 10,
        "recorded maximum {} ns is more than ten times the {} ns slept",
        s.max_ns,
        floor
    );
}

#[test]
fn work_outside_the_timed_region_is_not_counted() {
    // The boundary that matters: serialisation and socket writes must not
    // inflate the per-token figure. Paired with a control that puts the same
    // delay INSIDE the region, so the negative assertion is not vacuous.
    const SLEEP: Duration = Duration::from_millis(50);

    // Outside: the sleep happens after the timed region closes.
    let mut outside = Latency::with_capacity(4);
    for _ in 0..3 {
        let ns = timed_region(Duration::ZERO);
        std::thread::sleep(SLEEP);
        outside.push_decode_ns(ns).expect("record");
    }
    let out = outside.summary().expect("summary");

    // Inside: the identical sleep, inside the region.
    let mut inside = Latency::with_capacity(4);
    for _ in 0..3 {
        inside.push_decode_ns(timed_region(SLEEP)).expect("record");
    }
    let ins = inside.summary().expect("summary");

    let floor = SLEEP.as_nanos() as u64;
    assert!(
        ins.min_ns >= floor,
        "the control failed: a delay inside the region was not recorded ({} ns), \
         so the assertion below proves nothing",
        ins.min_ns
    );
    assert!(
        out.max_ns < floor / 2,
        "a delay outside the timed region was counted: {} ns recorded for work \
         that slept only outside it",
        out.max_ns
    );
}

#[test]
fn the_recorder_can_fire_and_reports_real_samples() {
    // A summary of an empty or all-zero recorder must not pass for a fast
    // engine, so this establishes that samples arrive and are non-zero.
    let mut l = Latency::with_capacity(16);
    assert_eq!(l.summary(), Err(LatencyError::Empty), "empty is an error");

    for _ in 0..8 {
        l.push_decode_ns(timed_region(Duration::from_micros(200)))
            .expect("record");
    }
    let s = l.summary().expect("summary");
    assert_eq!(s.count, 8);
    assert!(s.min_ns > 0, "every sample was zero, so nothing was measured");
    assert!(l.decode_samples().iter().all(|ns| *ns > 0));
}

#[test]
fn prefill_and_decode_are_kept_apart() {
    // Averaging them describes neither: prefill is one figure for the whole
    // prompt, decode is one per token.
    let mut l = Latency::with_capacity(4);
    l.set_prefill_ns(9_000_000);
    for ns in [1_000_000u64, 2_000_000, 3_000_000] {
        l.push_decode_ns(ns).expect("record");
    }
    assert_eq!(l.prefill_ns(), 9_000_000);
    assert_eq!(l.decode_samples(), &[1_000_000, 2_000_000, 3_000_000]);

    let s = l.summary().expect("summary");
    assert_eq!(s.count, 3, "prefill must not appear as a decode sample");
    assert_eq!(s.max_ns, 3_000_000, "prefill leaked into the decode maximum");
}

#[test]
fn percentiles_use_nearest_rank_as_specified() {
    // Off by one here returns a real observed sample, just the wrong one, so
    // only exact expected values catch it.
    let mut l = Latency::with_capacity(100);
    for i in 1..=100u64 {
        l.push_decode_ns(i).expect("record");
    }
    let s = l.summary().expect("summary");
    assert_eq!(s.count, 100);
    assert_eq!(s.min_ns, 1);
    assert_eq!(s.max_ns, 100);
    // rank = ceil(p/100 * n); index = rank - 1.
    assert_eq!(s.median_ns, 50, "median of 1..=100 is the 50th sample");
    assert_eq!(s.p95_ns, 95);
    assert_eq!(s.p99_ns, 99);
    assert_eq!(s.spread_ns, 49, "spread is p99 - median");

    // Small n, where an off-by-one is most likely to run off the end.
    let mut one = Latency::with_capacity(1);
    one.push_decode_ns(7).expect("record");
    let s = one.summary().expect("summary");
    assert_eq!((s.min_ns, s.median_ns, s.p95_ns, s.p99_ns, s.max_ns), (7, 7, 7, 7, 7));

    let mut three = Latency::with_capacity(3);
    for ns in [10u64, 20, 30] {
        three.push_decode_ns(ns).expect("record");
    }
    let s = three.summary().expect("summary");
    assert_eq!(s.median_ns, 20, "ceil(0.5*3) = 2, index 1");
    assert_eq!(s.p99_ns, 30, "ceil(0.99*3) = 3, index 2");
}

#[test]
fn samples_are_sorted_before_percentiles_are_taken() {
    // Arriving out of order must not change the answer.
    let mut ascending = Latency::with_capacity(8);
    let mut shuffled = Latency::with_capacity(8);
    for ns in [1u64, 2, 3, 4, 5, 6, 7, 8] {
        ascending.push_decode_ns(ns).expect("record");
    }
    for ns in [5u64, 1, 8, 3, 7, 2, 6, 4] {
        shuffled.push_decode_ns(ns).expect("record");
    }
    assert_eq!(
        ascending.summary().expect("a"),
        shuffled.summary().expect("b"),
        "percentiles depend on arrival order, so the samples are not sorted"
    );
}

#[test]
fn recording_past_capacity_is_named_not_dropped() {
    let mut l = Latency::with_capacity(2);
    l.push_decode_ns(1).expect("first");
    l.push_decode_ns(2).expect("second");
    assert_eq!(
        l.push_decode_ns(3),
        Err(LatencyError::Full { capacity: 2 }),
        "a full recorder must name the condition, not drop the sample"
    );
    assert_eq!(l.decode_samples().len(), 2, "the rejected sample was not stored");
}

#[test]
fn recording_and_summarising_allocate_nothing() {
    let mut l = Latency::with_capacity(256);
    // Warm the path once so any first-call laziness is outside the window.
    l.push_decode_ns(1).expect("warm");
    let _ = l.summary().expect("warm summary");
    l.clear();

    let (_, n) = count_allocations(|| {
        for i in 0..256u64 {
            l.push_decode_ns(i + 1).expect("record");
        }
        l.summary().expect("summary")
    });
    assert_eq!(n, 0, "recording and summarising performed {n} allocations");

    // The counter must be able to see an allocation, or the zero above proves
    // nothing.
    let (_, control) = count_allocations(|| std::hint::black_box(vec![0u8; 128]));
    assert!(control > 0, "the allocation counter never fires");
}

#[test]
fn clear_keeps_the_reservation() {
    let mut l = Latency::with_capacity(64);
    for i in 0..64u64 {
        l.push_decode_ns(i + 1).expect("record");
    }
    l.set_prefill_ns(123);
    l.clear();
    assert_eq!(l.prefill_ns(), 0);
    assert!(l.decode_samples().is_empty());
    assert_eq!(l.capacity(), 64);

    // Refilling after a clear must not allocate, which is what proves the
    // reservation survived rather than the vector merely being emptied.
    let (_, n) = count_allocations(|| {
        for i in 0..64u64 {
            l.push_decode_ns(i + 1).expect("record");
        }
    });
    assert_eq!(n, 0, "refilling after clear allocated {n} times");
}

// ---------------------------------------------------------------------------
// The boundaries as the generator actually wires them.
//
// Everything above tests `Latency` against a synthetic region. That proves the
// type and the percentile rule, and proves nothing about where `Generator`
// starts and stops its timer, which is where the boundary can actually drift.
// ---------------------------------------------------------------------------

use std::path::Path;
use stride_forward::SampleConfig;
use stride_generate::{Generator, capacity_for};
use stride_gguf::Gguf;
use stride_tokenizer::Tokenizer;

const PROMPT: &str = "The capital of France is";
const DECODE_TOKENS: usize = 3;

fn gguf() -> Gguf {
    let path = match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             The boundary tests drive the real generator and are mandatory: their\n\
             absence is a failure, never a skip, because a run that quietly omits them\n\
             looks identical to one that passed them.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    };
    Gguf::open(Path::new(&path)).expect("open the real gguf")
}

/// One short generation, with the wall time of each `step` measured from
/// outside so the recorded figure can be compared against it.
struct Measured {
    prompt_len: usize,
    outer_step_ns: Vec<u64>,
    recorded_decode_ns: Vec<u64>,
    recorded_prefill_ns: u64,
    outer_prefill_ns: u64,
}

fn measure() -> Measured {
    let g = gguf();
    let tokenizer = Tokenizer::load(&g).expect("tokenizer");
    let ids = tokenizer.encode(PROMPT, true).expect("encode");
    let mut generator = Generator::new(
        &g,
        &tokenizer,
        capacity_for(ids.len(), DECODE_TOKENS + 1, usize::MAX).expect("capacity"),
        0,
    )
    .expect("generator");

    let t = Instant::now();
    generator.prefill(&ids).expect("prefill");
    let outer_prefill_ns = t.elapsed().as_nanos() as u64;

    let cfg = SampleConfig::greedy();
    let mut outer_step_ns = Vec::new();
    for _ in 0..DECODE_TOKENS {
        let t = Instant::now();
        let id = generator.step(&cfg).expect("step");
        outer_step_ns.push(t.elapsed().as_nanos() as u64);
        assert_ne!(id, generator.eos(), "the prompt must not stop this early");
    }

    Measured {
        prompt_len: ids.len(),
        outer_step_ns,
        recorded_decode_ns: generator.latency().decode_samples().to_vec(),
        recorded_prefill_ns: generator.latency().prefill_ns(),
        outer_prefill_ns,
    }
}

#[test]
fn the_generator_records_one_decode_sample_per_generated_token() {
    // Prefill runs `prompt_len` forward passes. If any of them is recorded as a
    // decode sample the count is wrong, and the distribution is polluted with
    // work from a different regime.
    let m = measure();
    assert_eq!(
        m.recorded_decode_ns.len(),
        DECODE_TOKENS,
        "recorded {} decode samples for {DECODE_TOKENS} generated tokens; prefill \
         ran {} forward passes and must not appear among them",
        m.recorded_decode_ns.len(),
        m.prompt_len
    );
    assert!(m.prompt_len > DECODE_TOKENS, "prompt must be longer than the decode run, \
         or a prefill leak would not change the count");
}

#[test]
fn the_generator_timer_covers_the_whole_step() {
    // Stopping the timer before the forward pass records only the sampling
    // cost, which is a tiny fraction of a step and reads as a very fast engine.
    let m = measure();
    assert_eq!(m.recorded_decode_ns.len(), m.outer_step_ns.len());

    for (n, (recorded, outer)) in m
        .recorded_decode_ns
        .iter()
        .zip(&m.outer_step_ns)
        .enumerate()
    {
        assert!(
            *recorded <= *outer,
            "step {n}: recorded {recorded} ns exceeds the {outer} ns measured from \
             outside the call, which is impossible unless the timer spans more than \
             the step"
        );
        // The step is dominated by the forward pass. Anything the timer omits
        // from it shows up as a large shortfall against the outer measurement.
        assert!(
            *recorded * 2 >= *outer,
            "step {n}: recorded {recorded} ns is less than half the {outer} ns the \
             call actually took, so the timer is not covering the forward pass"
        );
    }
}

#[test]
fn prefill_is_recorded_as_prefill_and_dwarfs_a_single_decode_step() {
    // Two regimes: prefill runs the whole prompt, decode runs one token.
    let m = measure();
    assert!(
        m.recorded_prefill_ns > 0,
        "prefill was never recorded, so the assertions below prove nothing"
    );
    assert!(
        m.recorded_prefill_ns <= m.outer_prefill_ns,
        "recorded prefill {} ns exceeds the {} ns measured from outside",
        m.recorded_prefill_ns,
        m.outer_prefill_ns
    );

    let median_decode = {
        let mut v = m.recorded_decode_ns.clone();
        v.sort_unstable();
        v[v.len() / 2]
    };
    assert!(
        m.recorded_prefill_ns > median_decode,
        "prefill {} ns is not larger than a single decode step {median_decode} ns, \
         though it ran {} forward passes to the step's one",
        m.recorded_prefill_ns,
        m.prompt_len
    );
    eprintln!(
        "prefill {} ns over {} tokens, decode median {} ns over {} tokens",
        m.recorded_prefill_ns,
        m.prompt_len,
        median_decode,
        m.recorded_decode_ns.len()
    );
}

#[test]
fn the_sampling_cost_the_timer_could_omit_is_below_this_box_s_noise_floor() {
    // Justification by demonstration for a surviving mutant. Starting the timer
    // after `sample` rather than before excludes exactly the sampling cost from
    // the recorded figure. That is a real change to the measurement, so the
    // mutant is NOT equivalent, but on this hardware the omission is far below
    // any timing bound a test on this box can hold.
    //
    // This test measures the omission rather than arguing about it, and it
    // guards the claim: if sampling ever becomes a significant fraction of a
    // step, this fails and the surviving mutant must be re-examined.
    let g = gguf();
    let vocab = g.meta_u32("llama.vocab_size").expect("vocab") as usize;
    let mut sampler = stride_forward::Sampler::new(vocab, 0).expect("sampler");

    // Logits of a realistic shape, so the argmax scan and the sort see the
    // work they would really see.
    let logits: Vec<f32> = (0..vocab)
        .map(|i| ((i % 977) as f32 - 488.0) / 61.0)
        .collect();

    let mut sample_ns = |cfg: &SampleConfig| -> u64 {
        // Warm, then take the median of a handful.
        let _ = sampler.sample(&logits, cfg).expect("warm");
        let mut runs: Vec<u64> = (0..7)
            .map(|_| {
                let t = Instant::now();
                let _ = sampler.sample(&logits, cfg).expect("sample");
                t.elapsed().as_nanos() as u64
            })
            .collect();
        runs.sort_unstable();
        runs[runs.len() / 2]
    };

    let greedy_ns = sample_ns(&SampleConfig::greedy());
    let sampled_ns = sample_ns(&SampleConfig {
        temperature: 0.9,
        top_k: 40,
        top_p: 0.95,
    });
    assert!(greedy_ns > 0 && sampled_ns > 0, "sampling was not measured at all");

    let m = measure();
    let median_decode = {
        let mut v = m.recorded_decode_ns.clone();
        v.sort_unstable();
        v[v.len() / 2]
    };

    let worst_sample_ns = greedy_ns.max(sampled_ns);
    eprintln!(
        "sampling: greedy {greedy_ns} ns, temperature+top-k+top-p {sampled_ns} ns; \
         decode step median {median_decode} ns"
    );
    eprintln!(
        "the timer could omit at most {worst_sample_ns} ns of a {median_decode} ns step"
    );

    // Under one percent. A timing assertion on this box cannot resolve that:
    // run-to-run variance here is several percent.
    assert!(
        worst_sample_ns * 100 < median_decode,
        "sampling is {worst_sample_ns} ns against a {median_decode} ns step, more than \
         one percent; the 'timer started after the region' mutant may now be \
         catchable and the SPEC note recording it as unresolvable must be revisited"
    );
}
