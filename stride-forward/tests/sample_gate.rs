//! The sampling gate. See SPEC-SAMPLING.md.
//!
//! Almost every defect here yields a valid probability distribution over a
//! plausible set of tokens, so nothing downstream reports it. The distribution
//! test is therefore against the softmax computed independently in f64, not
//! against the sampler's own probabilities, and the ordering and boundary tests
//! use inputs whose value order deliberately differs from their index order.

// The generated reference carries the whole step 4 chain; this gate needs only
// the logits, so the rest is unused here and that is not a defect.
#[allow(dead_code)]
#[path = "data/model_reference.rs"]
mod model_reference;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use model_reference::{LOGITS, LOGITS_WIDTH};
use stride_forward::{Rng, SampleConfig, SampleError, Sampler, argmax};

/// The seed every reproducibility check uses, printed with any result so a
/// failure can be reproduced from the output alone.
const SEED: u64 = 0x5DE_C0DE_5EED;

/// Draws for the distribution check. The bound below is derived from this.
const DRAWS: usize = 200_000;

struct Counting;

// Per thread, not global. cargo runs tests in parallel, so a global counter
// enabled by one test also counts every allocation the other tests make on
// their own threads. That is not a hypothetical: a global version of this
// counter reported one allocation for a sampler that makes none, and did so
// only on some schedules, which is the worst way for a gate to be wrong.
//
// `const`-initialised `Cell`s with no destructor, so touching the thread-local
// cannot itself allocate and cannot recurse into this allocator.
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
// given, unchanged, and only adds a thread-local counter increment. No pointer
// is created, adjusted or freed here.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // `try_with` rather than `with`: during thread teardown the
        // thread-local is gone, and panicking inside the allocator would
        // abort.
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

fn oracle_logits() -> Vec<f32> {
    let mut out = Vec::with_capacity(LOGITS_WIDTH);
    for row in LOGITS {
        for w in row.split_whitespace() {
            out.push(f32::from_bits(u32::from_str_radix(w, 16).expect("hex word")));
        }
    }
    out
}

/// The softmax, computed independently in f64. The distribution check compares
/// against this and not against the sampler's own f32 probabilities, which
/// would be circular.
fn reference_softmax(logits: &[f32], temperature: f64) -> Vec<f64> {
    let scaled: Vec<f64> = logits.iter().map(|l| f64::from(*l) / temperature).collect();
    let max = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = scaled.iter().map(|s| (s - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// Ids with non-zero probability after the most recent call, ascending.
fn survivors(s: &Sampler) -> Vec<u32> {
    s.probabilities()
        .iter()
        .enumerate()
        .filter(|(_, p)| **p > 0.0)
        .map(|(i, _)| i as u32)
        .collect()
}

#[test]
fn greedy_is_exactly_deterministic() {
    let logits = oracle_logits();
    let mut a = Sampler::new(LOGITS_WIDTH, SEED).expect("sampler");
    let cfg = SampleConfig::greedy();

    let first = a.sample(&logits, &cfg).expect("greedy");
    for _ in 0..16 {
        assert_eq!(a.sample(&logits, &cfg).expect("greedy"), first, "seed {SEED:#x}");
    }

    // A different seed must not change greedy at all: no randomness is used.
    let mut b = Sampler::new(LOGITS_WIDTH, SEED ^ 0xFFFF_FFFF).expect("sampler");
    assert_eq!(b.sample(&logits, &cfg).expect("greedy"), first);
}

#[test]
fn greedy_matches_the_oracle_top_token() {
    // Hard equality on a token id. Step 4 established that the top five ids
    // agree with llama.cpp in identity and order, so there is nothing here to
    // absorb into a tolerance.
    let logits = oracle_logits();
    assert_eq!(logits.len(), LOGITS_WIDTH, "frozen logits are complete");

    let want = argmax(&logits).expect("oracle argmax");
    let mut s = Sampler::new(LOGITS_WIDTH, SEED).expect("sampler");
    let got = s.sample(&logits, &SampleConfig::greedy()).expect("greedy");
    eprintln!("oracle top token id {want}, logit {:e}", logits[want as usize]);
    assert_eq!(got, want, "greedy disagrees with the oracle's top token");

    // And it is a genuine maximum, not an artefact of the scan.
    for (i, v) in logits.iter().enumerate() {
        assert!(
            *v <= logits[want as usize],
            "token {i} has a larger logit than the reported argmax"
        );
    }
}

#[test]
fn argmax_ties_resolve_to_the_lowest_id() {
    // Ties are reachable in a 128256-wide Q6_K logit vector, and without a
    // stated rule the greedy path stops being reproducible exactly there.
    let logits = [1.0f32, 5.0, 3.0, 5.0, 5.0, 2.0];
    assert_eq!(argmax(&logits), Some(1), "the lowest id must win a tie");

    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");
    assert_eq!(s.sample(&logits, &SampleConfig::greedy()).expect("greedy"), 1);

    // All equal: id 0.
    let flat = [2.0f32; 8];
    assert_eq!(argmax(&flat), Some(0));
}

#[test]
fn temperature_zero_takes_argmax_and_does_not_consume_randomness() {
    let logits = [0.5f32, 2.0, 1.0, -1.0];
    let hot = SampleConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
    };

    // One sampler runs greedy several times first; the other goes straight to
    // sampling. If temperature 0 advanced the generator they would diverge.
    let mut warmed = Sampler::new(logits.len(), SEED).expect("sampler");
    for _ in 0..5 {
        assert_eq!(
            warmed.sample(&logits, &SampleConfig::greedy()).expect("greedy"),
            1
        );
    }
    let mut fresh = Sampler::new(logits.len(), SEED).expect("sampler");

    for draw in 0..32 {
        let a = warmed.sample(&logits, &hot).expect("sample");
        let b = fresh.sample(&logits, &hot).expect("sample");
        assert_eq!(a, b, "draw {draw} diverged; seed {SEED:#x}");
    }
}

#[test]
fn temperature_scales_the_logits_before_the_softmax() {
    // Applied after the softmax instead, the constant factor cancels in
    // renormalisation and temperature silently does nothing. So the test is
    // that the distribution moves at all, and moves the right way.
    let logits = [3.0f32, 2.0, 1.0, 0.0];
    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");

    let peak = |s: &Sampler| s.probabilities().iter().cloned().fold(0.0f32, f32::max);

    let cold = SampleConfig { temperature: 0.5, top_k: 0, top_p: 1.0 };
    s.sample(&logits, &cold).expect("cold");
    let cold_peak = peak(&s);
    let cold_probs = s.probabilities().to_vec();

    let hot = SampleConfig { temperature: 2.0, top_k: 0, top_p: 1.0 };
    s.sample(&logits, &hot).expect("hot");
    let hot_peak = peak(&s);

    eprintln!("peak probability: T=0.5 {cold_peak:.6}, T=2.0 {hot_peak:.6}");
    assert!(
        cold_peak > hot_peak + 1e-3,
        "temperature did not change the distribution ({cold_peak:.6} vs {hot_peak:.6}), \
         which is what applying it after the softmax looks like"
    );

    // And the direction is right: dividing by T, not multiplying. An inverted
    // reciprocal swaps these two.
    let want_cold = reference_softmax(&logits, 0.5);
    for (i, w) in want_cold.iter().enumerate() {
        assert!(
            (f64::from(cold_probs[i]) - w).abs() < 1e-5,
            "token {i}: got {}, want {w} for T=0.5",
            cold_probs[i]
        );
    }
}

#[test]
fn top_k_keeps_the_highest_not_the_first_and_not_the_lowest() {
    // Value order deliberately differs from index order, so "the k highest"
    // and "the first k" cannot both pass.
    let logits = [0.1f32, 5.0, 0.2, 4.0, 0.3];
    let cfg = SampleConfig { temperature: 1.0, top_k: 2, top_p: 1.0 };
    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");
    s.sample(&logits, &cfg).expect("sample");

    assert_eq!(
        survivors(&s),
        vec![1, 3],
        "top-k kept the wrong two: highest are ids 1 and 3, first are 0 and 1, \
         lowest are 0 and 2"
    );

    // Off by one in either direction changes the count.
    let three = SampleConfig { temperature: 1.0, top_k: 3, top_p: 1.0 };
    s.sample(&logits, &three).expect("sample");
    assert_eq!(survivors(&s), vec![1, 3, 4], "top-k of 3");
}

#[test]
fn top_p_includes_the_token_that_crosses_the_threshold() {
    // Probabilities 0.5, 0.3, 0.15, 0.05 by construction. With p = 0.75 the
    // cumulative sum is 0.5 then 0.8, so the second token is the one that
    // crosses and it must be kept. Excluding it leaves only the first.
    let probs = [0.5f64, 0.3, 0.15, 0.05];
    let logits: Vec<f32> = probs.iter().map(|p| p.ln() as f32).collect();

    let cfg = SampleConfig { temperature: 1.0, top_k: 0, top_p: 0.75 };
    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");
    s.sample(&logits, &cfg).expect("sample");
    assert_eq!(
        survivors(&s),
        vec![0, 1],
        "the boundary token was excluded, silently truncating the tail"
    );

    // Sorted accumulation, not index order. Same distribution shuffled so that
    // index order and probability order disagree.
    let shuffled = [probs[2].ln() as f32, probs[0].ln() as f32, probs[3].ln() as f32, probs[1].ln() as f32];
    s.sample(&shuffled, &cfg).expect("sample");
    assert_eq!(
        survivors(&s),
        vec![1, 3],
        "top-p accumulated in index order rather than descending probability"
    );

    // At least one token always survives, even when p is below the peak.
    let tiny = SampleConfig { temperature: 1.0, top_k: 0, top_p: 0.0 };
    s.sample(&logits, &tiny).expect("sample");
    assert_eq!(survivors(&s), vec![0], "p = 0 must leave the single most probable token");
}

#[test]
fn the_filters_compose_as_the_shorter_prefix_and_renormalise_after() {
    // SPEC-SAMPLING.md: both filters are prefixes of the same descending order
    // and top-p measures un-renormalised mass, so the result is the shorter
    // prefix and the two commute. Recorded there as the reason swapping them
    // is an equivalent mutant.
    let probs = [0.5f64, 0.3, 0.15, 0.05];
    let logits: Vec<f32> = probs.iter().map(|p| p.ln() as f32).collect();
    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");

    // top-k binds: k = 2 is shorter than the p = 0.99 prefix of 4.
    s.sample(&logits, &SampleConfig { temperature: 1.0, top_k: 2, top_p: 0.99 })
        .expect("sample");
    assert_eq!(survivors(&s), vec![0, 1], "top-k should bind here");

    // top-p binds: p = 0.75 gives a prefix of 2, shorter than k = 4.
    s.sample(&logits, &SampleConfig { temperature: 1.0, top_k: 4, top_p: 0.75 })
        .expect("sample");
    assert_eq!(survivors(&s), vec![0, 1], "top-p should bind here");

    // Renormalisation happens after filtering: the survivors sum to 1, not to
    // the 0.8 they carried in the unfiltered distribution.
    let total: f32 = s.probabilities().iter().sum();
    assert!(
        (total - 1.0).abs() < 1e-5,
        "filtered probabilities sum to {total}, so renormalisation was skipped \
         or ran before the filters"
    );
    // And the ratio between survivors is preserved by renormalisation.
    let p = s.probabilities();
    let ratio = f64::from(p[0]) / f64::from(p[1]);
    assert!(
        (ratio - (0.5 / 0.3)).abs() < 1e-4,
        "survivor ratio {ratio} is not the original 0.5/0.3"
    );
}

#[test]
fn temperature_sampling_is_reproducible_from_a_seed() {
    let logits = [2.0f32, 1.0, 0.0, -1.0, -2.0];
    let cfg = SampleConfig { temperature: 1.0, top_k: 0, top_p: 1.0 };

    let mut a = Sampler::new(logits.len(), SEED).expect("sampler");
    let mut b = Sampler::new(logits.len(), SEED).expect("sampler");
    let first: Vec<u32> = (0..64).map(|_| a.sample(&logits, &cfg).expect("a")).collect();
    let again: Vec<u32> = (0..64).map(|_| b.sample(&logits, &cfg).expect("b")).collect();
    eprintln!("seed {SEED:#x}, first 16 ids: {:?}", &first[..16]);
    assert_eq!(first, again, "same seed produced a different sequence");

    // A different seed must produce a different sequence, or the seed is
    // being ignored and reproducibility is a coincidence.
    let mut c = Sampler::new(logits.len(), SEED.wrapping_add(1)).expect("sampler");
    let other: Vec<u32> = (0..64).map(|_| c.sample(&logits, &cfg).expect("c")).collect();
    assert_ne!(first, other, "the seed is being ignored");
}

#[test]
fn the_empirical_distribution_matches_the_softmax() {
    // SPEC-SAMPLING.md: the count for a token of probability p is binomial, so
    // the empirical frequency has sigma = sqrt(p(1-p)/N). The window is four
    // sigma, derived from N rather than chosen. The seed is fixed, so the
    // outcome is deterministic: a failure means the sampler or the generator is
    // wrong, never that the dice were unkind.
    let logits = [2.0f32, 1.0, 0.0, -1.0, -2.0, -3.0];
    let cfg = SampleConfig { temperature: 1.0, top_k: 0, top_p: 1.0 };
    let want = reference_softmax(&logits, 1.0);

    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");
    let mut counts = vec![0usize; logits.len()];
    for _ in 0..DRAWS {
        counts[s.sample(&logits, &cfg).expect("sample") as usize] += 1;
    }

    eprintln!("seed {SEED:#x}, {DRAWS} draws");
    eprintln!("  id   expected    observed      window");
    let mut worst = 0.0f64;
    for (i, w) in want.iter().enumerate() {
        let observed = counts[i] as f64 / DRAWS as f64;
        let sigma = (w * (1.0 - w) / DRAWS as f64).sqrt();
        let window = 4.0 * sigma;
        let delta = (observed - w).abs();
        worst = worst.max(delta / window);
        eprintln!("  {i:>2}   {w:.6}   {observed:.6}   {window:.6}");
        assert!(
            delta <= window,
            "token {i}: observed {observed:.6} against expected {w:.6}, \
             off by {delta:.6} with a 4-sigma window of {window:.6}"
        );
    }
    eprintln!("worst deviation: {:.3} of the window", worst);

    // Every token must actually have been drawn, or a zero count would sit
    // inside the window for a small enough p and prove nothing.
    for (i, c) in counts.iter().enumerate() {
        assert!(*c > 0, "token {i} was never drawn in {DRAWS} draws");
    }
}

#[test]
fn the_generator_is_uniform_and_seeded_deterministically() {
    // The distribution test above cannot separate a wrong sampler from a wrong
    // generator, so the generator is checked on its own.
    let mut r = Rng::new(SEED);
    let mut buckets = [0usize; 16];
    for _ in 0..DRAWS {
        let u = r.next_f32();
        assert!((0.0..1.0).contains(&u), "uniform out of range: {u}");
        buckets[(u * 16.0) as usize] += 1;
    }
    let expect = DRAWS as f64 / 16.0;
    let sigma = (expect * (1.0 - 1.0 / 16.0)).sqrt();
    for (i, c) in buckets.iter().enumerate() {
        let delta = (*c as f64 - expect).abs();
        assert!(
            delta <= 4.0 * sigma,
            "bucket {i} holds {c}, expected {expect} with a 4-sigma window of {:.1}",
            4.0 * sigma
        );
    }

    let mut again = Rng::new(SEED);
    let mut fresh = Rng::new(SEED);
    for _ in 0..1000 {
        assert_eq!(again.next_u64(), fresh.next_u64(), "same seed diverged");
    }

    // Seed 0 is the seed a caller is most likely to pick, and is exactly where
    // seeding xoshiro directly rather than through SplitMix64 goes wrong.
    let mut zero = Rng::new(0);
    let first: Vec<u64> = (0..8).map(|_| zero.next_u64()).collect();
    assert!(
        first.iter().all(|v| *v != 0),
        "seed 0 produced zero words: {first:?}"
    );
    assert!(
        first.iter().collect::<std::collections::BTreeSet<_>>().len() == 8,
        "seed 0 produced repeats: {first:?}"
    );
}

#[test]
fn sampling_allocates_nothing() {
    let logits = [2.0f32, 1.0, 0.0, -1.0, -2.0, -3.0];
    let cfg = SampleConfig { temperature: 0.8, top_k: 4, top_p: 0.9 };
    let mut s = Sampler::new(logits.len(), SEED).expect("sampler");
    // Warm the path once so any first-call laziness is outside the window.
    s.sample(&logits, &cfg).expect("warm");

    let (_, n) = count_allocations(|| {
        for _ in 0..64 {
            s.sample(&logits, &cfg).expect("sample");
        }
        s.sample(&logits, &SampleConfig::greedy()).expect("greedy");
    });
    assert_eq!(n, 0, "sampling performed {n} allocations");

    // The counter must be able to see an allocation, or a zero proves nothing.
    let (_, control) = count_allocations(|| std::hint::black_box(vec![0u8; 64]));
    assert!(control > 0, "the allocation counter never fires, so the zero above is vacuous");
}

#[test]
fn bad_input_is_named_rather_than_sampled() {
    let mut s = Sampler::new(4, SEED).expect("sampler");
    let good = [1.0f32, 2.0, 3.0, 4.0];
    let cfg = SampleConfig { temperature: 1.0, top_k: 0, top_p: 1.0 };

    // A NaN would win the argmax comparison chain or poison the softmax sum,
    // and a token would still come back.
    let mut nan = good;
    nan[2] = f32::NAN;
    assert_eq!(
        s.sample(&nan, &cfg),
        Err(SampleError::NonFiniteLogit { index: 2 })
    );
    let mut inf = good;
    inf[0] = f32::INFINITY;
    assert_eq!(
        s.sample(&inf, &cfg),
        Err(SampleError::NonFiniteLogit { index: 0 })
    );

    assert_eq!(
        s.sample(&good[..3], &cfg),
        Err(SampleError::Width { expected: 4, actual: 3 })
    );

    let negative = SampleConfig { temperature: -1.0, top_k: 0, top_p: 1.0 };
    assert_eq!(
        s.sample(&good, &negative),
        Err(SampleError::Temperature { temperature: -1.0 })
    );
    assert!(Sampler::new(0, SEED).is_err(), "an empty vocabulary is rejected");
}
