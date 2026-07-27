# stride sampling

Turns a logit vector into a chosen token id. Greedy (argmax), and temperature
with top-k and top-p.

Out of scope: a generation loop, a CLI, repetition penalties, mirostat, beam
search, typical or min-p sampling, and grammar constraints. This unit is a pure
function from logits to an id, plus the reusable state that keeps it
allocation-free.

## Where it lives

A module in `stride-forward`, not a new crate. Sampling depends on nothing in
the model, so a separate crate would be defensible, but the gate has to compare
against the frozen `result_output` reference that already lives in
`stride-forward/tests/data`, and splitting the crate to then reach back across
it buys nothing.

`simd.rs`, `attention.rs` and the scalar reference are not touched.

## The order of operations

Normative. Every step below is separately observable and separately mutable,
and several pairs of them commute in shape but not in meaning.

1. **Reject non-finite logits.** A NaN or infinity anywhere in the input is a
   named error, not a token. Left alone it would silently win the argmax, or
   poison the softmax sum and make every probability NaN, and the sampler would
   still return an id.
2. **Temperature `T == 0`: take the argmax of the raw logits and return.** No
   division, no softmax, no random number consumed.
3. **Temperature `T > 0`: scale the logits, `l_i / T`, before the softmax.**
4. **Softmax** over the scaled logits, maximum subtracted first.
5. **top-k**: keep the `k` highest probabilities, discard the rest.
6. **top-p**: over the surviving probabilities sorted descending, keep the
   shortest prefix whose cumulative probability reaches `p`, including the
   token that crosses it.
7. **Renormalise** the survivors to sum to 1. After filtering, never before.
8. **Draw** `u` uniform in `[0, 1)` and walk the survivors in descending
   probability order, accumulating, returning the first id whose running total
   is strictly greater than `u`.

top-k runs before top-p.

**They commute, and this was checked rather than assumed.** An earlier draft of
this document claimed they do not. That claim was wrong, and the correction is
kept here rather than quietly deleted because it is the reason one of the
mutations below is equivalent.

Both filters are prefixes of the **same** descending order, and top-p
accumulates over probabilities that have not yet been renormalised. So top-k
keeps `n_k` entries, top-p keeps `n_p`, and either application order yields
`min(n_k, n_p)`. Verified by exhaustive comparison over 20000 random
distributions, vocabulary sizes and thresholds: zero disagreements.

The order would matter if top-p accumulated over the *renormalised* top-k
subset, because then the same `p` would reach threshold after a different
count. This unit deliberately does not do that: renormalisation is step 7,
after both filters, so the mass top-p measures is always mass in the original
distribution.

Consequence for the mutation set: **swapping the two filters is an equivalent
mutant.** It is recorded as such rather than counted as a survivor, because a
survivor implies a gap in the tests and there is no gap here, only a property
of the design.

## Temperature

`T` divides the **logits**, not the probabilities:

```
p = softmax(l / T)
```

Dividing after the softmax also produces a vector that can be renormalised into
a valid distribution, which is exactly why the error is quiet. It is not the
same distribution: softmax is not homogeneous, so scaling the exponentials
rescales every entry by a constant and renormalisation cancels it, leaving the
distribution **unchanged** by `T`. A build with the operation in the wrong
place therefore ignores temperature entirely while still sampling plausibly.

`T` enters as a division `l / T`, not a multiplication `l * T`. Inverting it
turns "more random" into "less random", and both directions produce fluent
output, so no eyeball test separates them.

`T == 0` is the argmax path and never reaches the division. `T < 0` and
non-finite `T` are named errors rather than a silently reversed distribution.

## Argmax and the tie rule

Scan ascending by token id, keep a strict `>` comparison. **The lowest id
wins a tie.**

The rule has to be written down because ties are reachable: the unembedding is
Q6_K and its logits routinely repeat exact f32 values across a 128256-wide
vector. A rule of "whichever the scan happens to keep" makes greedy sampling
non-reproducible in exactly the case the caller was promised determinism.

## top-k

Keeps the `k` **highest** probabilities. `k == 0` or `k >= vocab` means no
filtering.

Three things fail here and all three return a full, valid distribution: keeping
the `k` lowest, keeping the first `k` by token id, and keeping `k - 1` or
`k + 1`. The gate uses logits whose descending order deliberately differs from
their index order, so "the k highest" and "the first k" cannot both pass.

## top-p and the boundary rule

Over probabilities sorted descending, accumulate and keep the shortest prefix
whose cumulative sum is `>= p`. **The token that crosses the threshold is
included.**

Excluding it is the classic off-by-one: it silently truncates the tail, and the
result is still a valid distribution over slightly fewer tokens. With a peaked
distribution the difference is often a single token that a smoke test would
never notice.

At least one token always survives, even when the highest probability alone is
already `>= p`. `p >= 1.0` means no filtering. `p <= 0.0` degenerates to the
single most probable token rather than to an empty set.

Accumulation is over the **sorted descending** order. Accumulating in token-id
order reaches `p` after a different, essentially arbitrary set, and that set is
still a valid distribution.

## Renormalisation

After filtering, over the survivors only. Renormalising before the filters is a
no-op on an already-normalised distribution, so the mutation that moves it
earlier leaves the probabilities untouched and only the filtered set is wrong;
skipping it entirely leaves a distribution summing to less than 1, which biases
the walk toward the tail because the draw is over `[0, 1)`.

The final walk uses `>` and not `>=` against the accumulator so that a token of
probability exactly zero can never be returned.

## The random number generator

Written here. Zero third-party runtime dependencies means no `rand`.

**xoshiro256++**, seeded through **SplitMix64**.

- xoshiro256++ has a 256-bit state, period `2^256 - 1`, a short and widely
  reproduced reference implementation, and passes BigCrush. It is chosen for
  being small enough to transcribe without error and well enough characterised
  that "is the generator or the sampler wrong" is a question the distribution
  gate can answer.
- SplitMix64 expands the caller's single `u64` seed into the four state words.
  Seeding xoshiro directly from a small integer leaves the state nearly all
  zeros, which produces a visibly poor first few thousand outputs. Seed `0` is
  the seed a caller is most likely to pick, so this is not a corner case.
- A uniform `f32` in `[0, 1)` is the **top 24 bits** of an output word divided
  by `2^24`. 24 bits is the f32 significand, so every value is exactly
  representable and the division by a power of two is exact. The conversion
  carries no rounding and no platform dependence.

Not a linear congruential generator: the low bits of an LCG have short periods,
and a sampler that walks a cumulative distribution is sensitive to exactly that.

## Determinism guarantees

Stated separately for the two regimes, because they are not the same promise.

**At `T == 0`**: fully deterministic. The same logits return the same id on
every call, every run, and every machine. No random number is drawn and **the
RNG state does not advance**, so interleaving greedy and sampled steps leaves
the sampled ones reproducible too. Ties resolve by the lowest-id rule, so even
a repeated maximum is deterministic.

**At `T > 0`**: reproducible from the seed. The same seed, the same sequence of
calls, and the same logits produce the same sequence of ids. This is a promise
about a *sequence*, not about a single call: the generator advances once per
sampled token, so a caller that samples a different number of tokens, or calls
with different logits, diverges from then on. That is the intended behaviour
and not a defect.

Both regimes are deterministic across machines: the RNG is integer arithmetic,
the uniform conversion is exact, and the comparison order is fixed by the tie
rule rather than left to an unstable sort.

## No allocation

Every buffer is owned by the sampler and reused: the probability vector, the
index vector used for ordering, and nothing else. Sorting uses
`sort_unstable_by`, which is in place; the stable `sort_by` allocates and is
not used.

The ordering comparator breaks ties on equal probability by **ascending token
id**, making the sort a total order. Without that, two runs could order equal
probabilities differently and top-k would keep a different set, which would
turn a reproducibility guarantee into a coincidence.

## The gate

- **Greedy is exactly deterministic.** The same logits return the same id
  across repeated calls, bit-identical, with no tolerance.
- **Greedy matches the oracle.** The argmax of the frozen `result_output`
  reference must be the id the sampler returns. The top five ids already agree
  with llama.cpp in identity and order from step 4, so this is a hard equality
  check on a token id, not a tolerance on a float.
- **Temperature sampling is reproducible from a seed.** The same seed and
  logits produce the same sequence of ids. The seed is printed with the
  results, so a failure can be reproduced from the output alone.
- **The distribution is correct, not merely plausible.** See below.
- **No allocation during sampling**, measured with a counting allocator rather
  than asserted.

## The distribution bound, derived

Drawing `N` times from a distribution, the count for a token of true
probability `p` is binomial, so the empirical frequency has standard deviation

```
sigma = sqrt(p * (1 - p) / N)
```

The gate uses **`N = 200_000`** draws over a small synthetic vocabulary and
requires every token to satisfy

```
|observed - p| <= 4 * sqrt(p * (1 - p) / N)
```

Four standard deviations, not a round number picked to make the test pass. For
`p = 0.25` and this `N` that is a window of `3.9e-3`, about 1.5% of `p`. A
two-sided 4-sigma bound fails by chance about once in 15800 per token, so
across the handful of tokens checked the run-level false-failure rate is a few
parts in 100000.

That figure is the design margin rather than the observed risk: the seed is
fixed, so the outcome is deterministic. The test either passes or fails
identically on every run, and a failure means the sampler or the generator is
wrong, never that the dice were unkind.

The bound tightens as `sqrt(N)`, so it is stated as a function of `N` and not
as a constant. Raising `N` without narrowing the window would weaken the gate.

## Failures that produce plausible output

Each is proved by a test that fails when the property is broken.

| failure | why nothing else catches it |
|---|---|
| temperature applied after softmax | renormalises away, so `T` silently does nothing |
| temperature reciprocal inverted | still a valid distribution, sharper instead of flatter |
| argmax returns the minimum | a valid id, and on a peaked distribution still fluent-looking |
| argmax tie rule changed | only differs when logits repeat, which is rare per call and certain over a run |
| top-k keeps the lowest | a valid distribution over `k` tokens |
| top-k off by one | a valid distribution over `k ± 1` tokens |
| top-p boundary token excluded | silently truncates the tail |
| top-p accumulated unsorted | reaches `p` over an arbitrary set |
| renormalisation skipped | biases toward the tail; totals just under 1 |
| renormalisation before filtering | a no-op, so only the filtered set is wrong |
| seed ignored | output still varies; only reproducibility is lost |

## Mutation set

Harness sanity-checked against known CAUGHT / SURVIVED / BUILDFAIL before the
campaign, sources verified pristine before the baseline, digest compared before
and after, pristine tree confirmed on restore, any BUILDFAIL re-run in a
compiling form, and every survivor justified by demonstration rather than by
reading the code. An equivalent mutant is recorded here with the property that
makes it equivalent, as the paged cache's page-index mutant is.

- temperature applied after softmax
- temperature reciprocal inverted
- argmax returning the minimum
- argmax tie rule changed
- top-k keeping the lowest
- top-k off by one
- top-p boundary token excluded
- top-p accumulating over unsorted probabilities
- renormalisation skipped
- renormalisation before filtering
- seed ignored

### Equivalent mutants, recorded rather than counted

A survivor implies a gap in the tests. Where there is no gap, only a property
of the design, saying so is more useful than a number.

**Swapping top-k and top-p.** Equivalent, for the reason given above: both are
prefixes of the same descending order and top-p measures un-renormalised mass,
so either order yields `min(n_k, n_p)`.

**Widening the renormalisation sum.** Changing the sum's range from the
survivors to the whole vocabulary is equivalent, because discarded tokens are
set to exactly zero on the line *above* the sum. Widening it therefore adds
only zeros. This one is worth recording because it looks like it tests the
"renormalise before filtering" case and does not: the zeroing is what makes it
inert, and a reader checking the mutation list would otherwise believe that
case was covered.

Moving the renormalisation genuinely before the filters **is** caught. It is
also, behaviourally, the same defect as skipping renormalisation: the
distribution reaching that point already sums to 1, so normalising it again is
the identity, and the survivors are then left summing to less than 1 either
way. Two entries in the list above, one distinguishable behaviour.

## Constraints

- Zero third-party runtime dependencies, which is why the RNG is written here.
- `simd.rs`, `attention.rs` and the scalar reference are not modified.
- No allocation during sampling.
- Zero warnings under `-D warnings`, `clippy --all-targets` included.
- No `unwrap` or `expect` outside tests. No `println!` in library code.
- `unsafe` only where genuinely required, with a SAFETY comment on every block,
  counted into the printed total. This unit is expected to need none.
- No build-order comments in the source.
