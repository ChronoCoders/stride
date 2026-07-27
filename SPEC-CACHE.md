# stride paged KV cache

Caches K and V per layer across positions so that generating token `N+1` does
not recompute the first `N`. Paged from the start.

The requirement to page rather than grow a contiguous buffer comes from the
project brief, not from an earlier SPEC in this repo; none of `SPEC.md`,
`SPEC-GGUF.md` or `SPEC-FORWARD.md` mentions a cache. It is recorded here so
the constraint has a written home rather than living only in a conversation.

## Scope

In: the cache itself, its pages, its reservation policy, and the cached
attention step that reads from it.

Out: sampling, multi-sequence scheduling, batching, cache quantisation, and
prefix sharing between sequences. One sequence, f32, greedy consumption by
whatever comes later. Paging exists here to make the layout right from the
start, not because two sequences share pages yet.

**Nothing in `attention.rs` changes.** The cache changes where K and V come
from, not how they are used. `causal_mask`, `softmax`, `scale`, `kv_head_for`
and `gqa_ratio` are already public and the cached step composes them. That file
carries its own oracle gate and its own mutation results from step 4, and
reworking it to accept pages would invalidate both for no gain.

## Geometry the model fixes

From the GGUF metadata, not from memory. See SPEC-FORWARD.md.

| quantity | value |
|---|---|
| layers | 32 |
| key/value heads | 8 |
| head dimension | 128 |
| K or V per token per layer | `8 * 128 * 4` bytes = **4 KiB** |
| K and V per token, all layers | `4 KiB * 2 * 32` = **256 KiB** |

That last figure is the cost of an f32 cache and is not a consequence of
paging: 8192 tokens of context is 2 GiB whatever the page size. Reservation is
therefore for a caller-supplied `max_tokens`, not for the model's full context
length, and the caller is told the cost per token rather than left to discover
it.

## Page size, derived

One token's K for one layer is `8 * 128 * 4` = 4096 bytes, exactly one 4 KiB
OS page. So a page of `P` tokens is `P * 4 KiB` per layer per tensor, and the
only free parameter is `P`.

**`P = 16`**, giving 64 KiB per layer per tensor per page.

The two pressures point in opposite directions and 16 sits between them:

- **Fragmentation.** A sequence wastes up to `P - 1` token slots in its last
  page, in every layer, for both K and V: `(P-1) * 4 KiB * 2 * 32`. At `P = 16`
  that is **3.75 MiB** worst case. At `P = 64` it is 15.75 MiB, and at
  `P = 256` it is 63.75 MiB, which is real memory lost to a sequence that
  happens to end just after a boundary.
- **Indirection.** Every attention step walks the page table for the positions
  it reads. At `P = 4` a 1024-token context needs 256 entries per layer and the
  contiguous run between lookups is only 16 KiB. At `P = 16` it is 64 entries
  and 64 KiB, long enough that the gather is dominated by streaming rather than
  by lookup.

`P = 16` also keeps the boundary-crossing test cheap: a prompt of 33 tokens
already crosses two boundaries, so the gate does not need a long oracle dump to
exercise the case that matters.

`P` is a named constant, not a literal, and the layout code derives every
offset from it. A page size that appears in more than one place is a page size
that can disagree with itself.

## Layout

Per layer, K and V are **separate page arrays**. They are not interleaved and
not two halves of one page. Interleaving them would make a K/V swap a
zero-length diff in the offset arithmetic; keeping them separate does not
prevent the bug but does make the mutation that introduces it visible.

Within a page, for slot `s` in `0..P`, key/value head `h` in `0..8`, and
element `d` in `0..128`:

```
offset = ((s * 8) + h) * 128 + d
```

Token-major, then key/value head, then element. This is **the same order
`Attention::forward` already expects** for its `k` and `v` arguments, so
assembling the contiguous view attention reads is a copy of whole token slices
and never a transpose.

Query heads do not appear in this layout at any level. There are 8 key/value
heads here, not 32, and the query head reaches them through
`Attention::kv_head_for`. A layout that reserved 32 head slots would work,
waste four times the memory, and agree with the uncached path on every test
that did not check memory, so the head count in the layout is asserted against
`n_head_kv` and never against `n_head`.

## Reservation policy

Everything is allocated in the constructor:

- `pages_per_layer = ceil(max_tokens / P)`, plus the free list, plus the page
  tables, plus the contiguous gather buffers the cached step reads from.
- **No allocation during generation.** Not in the step function, not in the
  gather, not in the page-table walk. The gather buffers are sized for
  `max_tokens` at construction because that is the largest span a step can read.

A step that would exceed `max_tokens` is a named error. It does not grow the
cache, and it does not silently truncate the context, because a cache that
quietly drops the oldest tokens produces fluent, confidently wrong output and
nothing downstream reports it.

## Poison and reuse

A page returned to the free list is **filled with a poison value** before it
can be handed out again, and the poison is a quiet NaN with an identifiable
payload rather than zero. Zero is indistinguishable from a legitimately zero
activation and would let a stale-read defect pass; NaN propagates through the
dot product into the score, survives the softmax, and reaches the output where
a finiteness check sees it.

The gate asserts both halves: that a reused page never yields poison to
attention, and that the poison is genuinely reachable if the bound is wrong, by
mutating the page bound and observing the failure.

## Position handling

RoPE is applied at the token's **absolute position in the sequence**, never at
its offset within a page. A page-relative position is the defining silent
failure of this unit: every tensor keeps its shape, every value stays in range,
the output is fluent, and the attention pattern is wrong in a way no shape or
finiteness check can see.

K is written to the cache **after** RoPE, never before. The cached K must be
byte-identical to what the uncached path computed for that position, which is
post-rotation. Writing pre-RoPE K and rotating on read would rotate a key by
the wrong angle every time it is read at a later position.

V is never rotated, in the cache exactly as outside it.

## Causal correctness across a partially filled page

The last page of a sequence is partially filled: slots beyond the current
position hold either poison or, after a later step, values for positions the
current query must not see.

Two independent things keep that safe and **both are required**:

1. The scan is bounded by the sequence's logical length, so slots past the end
   are never visited.
2. `causal_mask(query, key)` is applied to every score anyway.

The mask is redundant when the bound is right, and that is the point. When the
bound is wrong the mask is the only thing standing between a query and a future
token, and a test that removes either one must fail.

## What a cached run must prove against an uncached one

Three gates. The first is the one that matters.

**Two-pass equivalence, exact.** Run the full 32-layer pass over the fixed
prompt with no cache, then run the same prompt token by token through the
cache, and compare the logits. Both sides are stride, computing the same
arithmetic in the same order on the same weights, so the comparison is **bit
equality and not a tolerance**. There is no rounding budget to spend: any
difference at all means the cache is wrong. A tolerance here would be a place
for a real defect to hide.

**Oracle agreement, under the existing bound.** The cached path is also
compared against the llama.cpp oracle for the same prompt, under the cumulative
bound from SPEC-FORWARD.md, `1.4e-2 * sqrt(N+1)`. Two-pass equivalence alone
proves the cached path matches the uncached path; it cannot notice that both
have drifted. This gate is what stops the cache from moving the pass as a
whole.

**Past a page boundary.** The prompt must cross **at least two** page
boundaries, so at `P = 16` it is at least 33 tokens. A cache that works inside
one page and fails at the second is the expected failure mode, and a two-token
prompt cannot see it. The oracle reference for this prompt records the last
row per layer rather than every row, because 40 tokens of every row across 32
layers is tens of megabytes of test data to establish a fact the last row
already establishes.

## Failures that produce plausible output

Each is proved by a test that fails when the property is broken, not by
reading the code:

| failure | why nothing else catches it |
|---|---|
| position taken page-relative | shapes and ranges are unchanged; attention is simply wrong |
| layer `N` reads layer `M`'s pages | every page has identical shape |
| K and V pages swapped | identical shape, identical dtype |
| head stride wrong within a page | output is full and finite |
| page index off by one | reads a real, wrongly-dated page |
| page boundary off by one | includes one future token or drops one past one |
| stale page read after reuse | only detectable because the page was poisoned |
| K cached before RoPE | correct at position 0, wrong at every later one |

Position 0 deserves its own note: at position 0 a page-relative position and an
absolute position are the same number, and pre-RoPE and post-RoPE K differ
least. A test that only ever generates the first token passes with any of these
defects present.

## Mutation set

Run against both gates. Harness sanity-checked against known
CAUGHT / SURVIVED / BUILDFAIL before the campaign, sources verified pristine
before the baseline is taken, pristine tree confirmed after restore, any
BUILDFAIL re-run in a compiling form, and every survivor justified by
demonstration rather than by reading the code.

- position taken page-relative
- page index off by one
- layer stride wrong
- K and V pages swapped
- page boundary off by one
- stale page read after reuse
- head stride wrong within a page
- cache written before RoPE instead of after

### The page-index mutant is equivalent unless it desynchronises

Recorded because it cost a result and would cost another one later.

`reserve`, `write` and `gather_into` all resolve a position through a single
private `entry()`. Perturbing the page arithmetic **inside** `entry` therefore
relabels where every position lives, identically on the write and on the read,
and the data round-trips perfectly. `position / PAGE_LEN` changed to
`(position + 1) / PAGE_LEN` is still a bijection: page 1 then holds positions 15
through 30 at slots 15, 0, 1 ... 14, sixteen positions in sixteen distinct
slots, with no collision and nothing out of range.

So that mutation is **equivalent**, and a campaign that counts it as a survivor
is reporting a gap that does not exist while failing to test the thing it
named. The mutation that does test it perturbs the page lookup at the
`gather_into` call site alone, so that the read disagrees with the write.

The reason the naive form is equivalent is worth keeping as a property rather
than filed as an annoyance: sharing one `entry()` between read and write makes
a read/write page disagreement unreachable from inside the indexing itself.
Every remaining way to get the page wrong has to come from a caller.

## Constraints

Unchanged from the rest of the project, restated because they bind here:

- Zero third-party runtime dependencies. If one seems required, work stops and
  the case is made first.
- `simd.rs` and the scalar reference are not modified. The bit-identity gate
  stands as it is.
- No allocation during generation.
- Zero warnings under `-D warnings`, `clippy --all-targets` included.
- No `unwrap` or `expect` outside tests. No `println!` in library code.
- `unsafe` only where genuinely required, with a SAFETY comment on every block,
  counted into the printed total. This unit is expected to need none.
- No build-order comments in the source.
