# stride forward pass

Runs a Llama 3 8B prompt through the transformer to final logits, using the
q4_0 GEMV kernel from step 1 and the GGUF reader from step 2.

This is the step that fails silently. A wrong sign, a transposed axis, or a
mis-scaled attention score produces numbers that look plausible and text that
is garbage, and nothing downstream reports it. So the unit of verification is
not the final output. It is **every intermediate tensor, per layer, compared
against a reference computed from the same weights on the same prompt.**

Nothing here is verified against stride's own output.

## The oracle

llama.cpp, already built outside this repo, loading the same
`Meta-Llama-3-8B-Instruct-Q4_0.gguf`. Same file, same weights, same prompt.

Its `eval-callback` example hooks `ggml_backend_sched_eval_callback` and fires
once per graph node, so every intermediate tensor is reachable and named. The
stock build truncates each row to the first and last three elements and prints
`%12.4f`, which is unusable here: five of six visible values in the embedding
row print as `-0.0000`, and a sign error in the unseen 4090 elements passes.
The patch below removes both limits.

### Patch record

Reproducible from this record alone. The patch lives outside the stride repo,
in the llama.cpp checkout, exactly as the `llama-tokenize` oracle did in step 3.

Base: `github.com/ggml-org/llama.cpp` at commit
`555881ebc8b0fc0402b30e09258a32a7bfd13c52`.

**Edit 1** and **Edit 2**, file `common/debug.cpp`:

| line | before | after |
|---|---|---|
| 112 | `                    LOG("%12.4f", v);` | `                    LOG("%.9g", v);` |
| 186 | `        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);` | `        common_debug_print_tensor(data, t->type, t->ne, t->nb, 1000000000, pimpl->abort_on_nan);` |

`%.9g` is nine significant digits, which round-trips f32 exactly. The `3` is the
truncation depth `n`, used as `if (i0 == n && ne[0] > 2 * n)`; raising it above
any real dimension disables truncation without touching the loop.

**Edit 3**, file `examples/eval-callback/eval-callback.cpp`. The regex filter
already exists in `common_debug_cb_user_data` but the example never used it.
Remove the default-constructed `common_debug_cb_user_data cb_data;` declaration
and replace the manual callback wiring with:

```cpp
    std::vector<std::string> dump_filters;
    if (const char * f = std::getenv("STRIDE_DUMP_FILTER")) {
        dump_filters.emplace_back(f);
    }
    common_debug_cb_user_data cb_data(params, dump_filters, false);
    params.warmup = false;
```

adding `#include <cstdlib>`. The three-argument constructor sets `cb_eval` and
`cb_eval_user_data` itself, so the two manual assignments are dropped. Filter
patterns are anchored (`"^" + pattern`) and matched against the tensor name.

Build:

```
cmake --build build --target llama-eval-callback -j4
```

Run, filtered to one stage:

```
STRIDE_DUMP_FILTER='result_norm' ./build/bin/llama-eval-callback \
  -m ~/models/Meta-Llama-3-8B-Instruct-Q4_0.gguf -p "Hello" -t 2
```

### Patch verification

The instrument was verified before any measurement was taken, per the
verify-the-instrument rule. Evidence, on `result_norm` with prompt `"Hello"`:

- **Full length.** 4096 values in the row, counted by splitting the printed row
  and counting non-empty fields. Not 6.
- **No truncation.** Zero occurrences of the `...` marker in the output.
- **Full precision.** Values print as `-1.16573524`, `0.296707332`,
  `-0.00883160532`. Nine significant digits, not four decimals.
- **Computation unchanged.** The first three values agree with the pre-patch
  output (`-1.1657`, `0.2967`, `0.1757`), so the patch changed printing and not
  arithmetic.
- **Mid-vector visibility.** Element 2000 reads `2.37180376`, a value that did
  not appear in the output at all before the patch.
- **Filter works.** Filtered output is 52,554 bytes against roughly 40 MB
  unfiltered for all stages and layers.

A dump taken from an unverified build of this patch is not evidence.

### Stages the oracle exposes

Confirmed present by running it. `N` is the layer index.

| stage | tensor name |
|---|---|
| embedding lookup | `embd` |
| pre-attention norm | `norm-N`, then `attn_norm-N` after the weight multiply |
| Q, K, V projections | `Qcur-N`, `Kcur-N`, `Vcur-N` |
| post-RoPE | `Qcur-N`, `Kcur-N` again, after the `ROPE` node |
| attention output | `kqv_out-N`, then `attn_out-N` |
| residual after attention | `ffn_inp-N` |
| pre-FFN norm | `norm-N`, then `ffn_norm-N` |
| SwiGLU parts | `ffn_gate-N`, `ffn_up-N`, `ffn_swiglu-N` |
| FFN output | `ffn_out-N` |
| layer output | `l_out-N` |
| final norm | `result_norm` |
| logits | `result_output` |

`norm-N` appears twice per layer, once before attention and once before the
FFN, distinguished by graph order rather than by name.

## Model constants

Read from the GGUF metadata, not from memory.

| key | value |
|---|---|
| `llama.block_count` | 32 |
| `llama.embedding_length` | 4096 |
| `llama.feed_forward_length` | 14336 |
| `llama.attention.head_count` | 32 |
| `llama.attention.head_count_kv` | 8 |
| `llama.attention.layer_norm_rms_epsilon` | 1e-5 |
| `llama.rope.freq_base` | 500000.0 |
| `llama.rope.dimension_count` | 128 |
| `llama.context_length` | 8192 |
| `llama.vocab_size` | 128256 |

Derived: head dimension 4096 / 32 = 128; GQA ratio 32 / 8 = 4; KV projection
width 8 * 128 = 1024, which matches `blk.N.attn_k.weight` at `{4096, 1024}`.
RoPE dimension count equals the head dimension, so rotation covers the whole
head with no unrotated tail.

## The forward pass

For a prompt of `T` tokens, hidden state `x` is `T` rows of 4096 f32.

**Embedding lookup.** `x[t] = token_embd.weight[id[t]]`, a row gather. The
weight is q4_0, so the gathered row is dequantized to f32. No scaling is
applied, matching ggml's `GET_ROWS`.

**Per layer, 32 times.**

1. `h = rms_norm(x) * blk.N.attn_norm.weight`, where
   `rms_norm(v) = v / sqrt(mean(v^2) + eps)` with `eps = 1e-5`. The mean is over
   all 4096 elements of the row. The weight multiply is elementwise.
2. `q = attn_q.weight * h` giving 4096, `k = attn_k.weight * h` and
   `v = attn_v.weight * h` giving 1024 each. These are the q4_0 GEMVs.
3. Reshape `q` to 32 heads of 128, `k` and `v` to 8 heads of 128.
4. Apply RoPE to `q` and `k`, not to `v`. See the pairing note below.
5. Grouped-query attention. Query head `i` reads key/value head `i / 4`.
   `scores = (q_i . k_j) / sqrt(128)` over all positions `j <= t` (causal),
   softmax over `j`, then the output is the score-weighted sum of `v_j`.
6. Concatenate the 32 head outputs to 4096 and project:
   `attn_out = attn_output.weight * concat`.
7. Residual: `x = x + attn_out`.
8. `h2 = rms_norm(x) * blk.N.ffn_norm.weight`.
9. SwiGLU: `gate = ffn_gate.weight * h2` and `up = ffn_up.weight * h2`, both
   14336 wide; `act = silu(gate) * up` elementwise, where
   `silu(z) = z / (1 + exp(-z))`; then `ffn_out = ffn_down.weight * act` back to
   4096.
10. Residual: `x = x + ffn_out`.

**Final.** `x = rms_norm(x) * output_norm.weight`, then
`logits = output.weight * x`, giving 128256.

### RoPE pairing, a named trap

llama.cpp returns `LLAMA_ROPE_TYPE_NORM` for `LLM_ARCH_LLAMA`, verified in
`src/llama-model.cpp`. NORM rotates **adjacent pairs**: element `2i` with
element `2i + 1`. It does **not** use the split-half convention that pairs
element `i` with element `i + 64`.

This matters because HuggingFace's Llama implementation does use split-half,
and the two are reconciled by permuting the Q and K weights during GGUF
conversion. Since stride loads the already-permuted GGUF weights, it must use
the adjacent-pair convention. Using split-half here would produce a plausible
tensor of the right shape and magnitude with entirely wrong values, which is
exactly the failure mode this step is built to catch.

Angle for pair `i` at position `p`: `theta = p * freq_base^(-2i/128)` with
`freq_base = 500000.0`. Rotation is
`(a, b) -> (a*cos - b*sin, a*sin + b*cos)`.

## Where q4_0 is dequantized and where f32 is used

Every weight matrix in the file is q4_0 except the norm weights, which are f32.
Dequantization happens **inside the GEMV kernel**, per block, as it already
does: the kernel reads q4_0 blocks and accumulates into f32. No weight matrix is
dequantized into a full f32 buffer first, because that would defeat the memory
behaviour step 1 measured.

Everything else is f32 throughout: activations, the KV values held for
attention, scores, softmax probabilities, residuals, and logits. There is no
f16 anywhere in the compute path. The only f16 in the system is the per-block
scale inside a q4_0 block, decoded by the existing hand-written routine.

Norm weights (`attn_norm`, `ffn_norm`, `output_norm`) are f32 in the file and
are used directly.

## Tolerance policy

### Bit-identity against llama.cpp is not achievable

State this plainly so nobody later reads the tolerance as a weakened gate.

Step 1's bit-identity gate compares stride's vector kernel against stride's own
scalar reference. Both were written to the same accumulation order, so equality
is exact and any difference is a bug. That gate is unchanged and stays exact.

llama.cpp is a different implementation. It accumulates its q4_0 dot products in
a different order and uses fused multiply-add, which rounds once where stride
rounds twice. Stride excludes FMA deliberately, because that is what makes its
own two kernels bit-identical. So stride and llama.cpp compute the same
mathematical quantity by different roundings, and their results differ in the
low bits from the very first matmul. Demanding equality would be demanding that
two correct implementations agree bit for bit, which is not a property either
one has.

Therefore: **exact comparison within stride, tolerant comparison against
llama.cpp.** These are different gates with different purposes and neither
weakens the other.

### The reference quantizes activations, stride does not

Found while building unit 4, and it governs every tolerance below.

llama.cpp does not compute a q4_0 matmul as an f32 dot against dequantized
weights. `ggml-cpu.c` registers

```
[GGML_TYPE_Q4_0] = { .vec_dot = ggml_vec_dot_q4_0_q8_0, .vec_dot_type = GGML_TYPE_Q8_0 }
```

and the matmul calls `from_float` to convert the f32 activation into q8_0
before the dot: 32-value blocks, scale `amax/127`, values rounded to int8. So
the reference computes `q4_0 x q8_0` in integer arithmetic, while stride
computes an exact f32 dot with dequantized weights.

**The divergence is the reference's quantization, not stride's error.** Stride
is the more accurate of the two. Keeping the exact f32 path is a deliberate
choice; the cost is that the gate for any stage containing a q4_0 matmul must
admit the reference's quantization noise.

This was confirmed rather than assumed. Feeding stride's exact projection an
activation first round-tripped through q8_0 reduces the disagreement by 32x on
the attention output projection (relative rms 6.70e-3 to 2.10e-4) and 17x on
the Q projection (1.09e-3 to 6.46e-5). The residual is the f16 block scale,
which the check deliberately did not model, plus accumulation order.

### Oracle flags, required for every dump

Dumps must be taken with:

```
-fa off -ctk f32 -ctv f32
```

Flash attention fuses the whole of attention into one node, leaving no score or
softmax tensor to compare against. The default f16 KV cache feeds attention K
and V rounded to f16, which disagrees with the f32 compute path this document
specifies by far more than any tolerance here.

**Every reference must come from a dump taken with these flags, and dumps taken
with different flags must never be mixed.** An earlier version of this section
claimed the flags affect only the attention path. That is too broad and was
wrong. Only tensors strictly upstream of attention are unaffected: `embd`,
`norm-N` and `attn_norm-N` on the attention side, and Q and K before and after
RoPE. Everything from `kqv_out-N` onward is downstream and does change:
`attn_out`, `ffn_inp`, `ffn_norm`, `ffn_out`, `l_out`, and therefore
`result_norm` and the logits.

Measured, a dump without the flags disagrees with one taken with them by 5.2e-4
relative rms on `ffn_norm-0` and 5.6e-4 on `ffn_inp-0`. That is small next to
the q4_0 matmul tolerance and would not have failed a gate, which is exactly why
it has to be stated: feeding a stage an input from a differently configured dump
quietly adds error the tolerance then absorbs, and the comparison stops being
clean without ever failing.

### The metric

**`rms|a-b| / rms(oracle)`, one metric for every stage.**

This replaces the earlier `max|a-b| / rms(oracle)`. Both candidates were
considered and both were rejected for a reason, so the choice is recorded
rather than left implicit:

- *Per-element relative with a floor* is dominated by near-zero elements. The
  embedding row for a BOS token is almost entirely zero, so a relative error
  there measures the floor and nothing else.
- *`max|a-b| / rms(oracle)`* cannot be derived. Its value is an order statistic:
  the largest of many errors, so a bound needs the error distribution's tail,
  which for q8_0 is heteroscedastic because the quantisation step is set per
  32-value block by that block's largest element. Measured, the max sits 7 to 9
  times the rms. Adopting that factor would be fitting the tolerance to the
  observation, which condition 1 forbids.
- *`rms|a-b| / rms(oracle)`* is what the derivation below actually produces, is
  stable in the element count, and does not divide by small numbers.

The usual objection to an rms metric is that one catastrophically wrong element
disappears into the average. That does not apply here, because the defects this
step exists to catch are structural: a transposed axis, a shifted head grouping,
a dropped mask, a wrong pairing. Each corrupts a large fraction of the tensor
and moves the rms. A single wild element is separately excluded: every
comparison asserts each element is finite, and the structural properties are
asserted exactly, not statistically.

### Where the loosened tolerance applies

Only to stages containing a **q4_0 matmul**, because only those meet the
reference's quantised activation:

| loosened, q4_0 matmul in the path | unchanged, no q4_0 matmul |
|---|---|
| Q, K, V projections | embedding lookup (a gather) |
| attention output projection (`attn_out`) | RMSNorm (elementwise) |
| FFN gate, up, down | RoPE (elementwise) |
| final logits | attention scores, softmax, and the V weighting (`kq`, `kq_soft_max`, `kqv_out`), which are f32 by f32 |

The elementwise derivations are unaffected and keep their existing values. The
attention core keeps its tight tolerance because with an f32 KV cache its
matmuls carry no quantised operand, which the measurements confirm: `kqv_out`
agrees to 4.7e-6 while `attn_out`, one q4_0 matmul later, does not.

### Deriving the q4_0 matmul tolerance

From the quantiser, not from the observed gap.

A q8_0 block holds 32 values with scale `d = amax/127`, where `amax` is the
block's largest magnitude, and rounds each value to the nearest step. Round to
nearest gives an error uniform on `[-d/2, d/2]`, whose rms is `d/sqrt(12)`.

Relative to the activation's own rms `sigma` within the block:

```
rms(e)/sigma = (amax/sigma) / (127 * sqrt(12)) = (amax/sigma) / 439.9
```

Through a dot product this ratio is preserved. The error contributes
`|w| * sqrt(K) * rms(e)` and the signal `|w| * sqrt(K) * sigma`, so the factor
`|w| * sqrt(K)` cancels and the **relative rms error of the output is
independent of K**. That is why a 4096-wide projection and a 14336-wide one
carry the same bound.

The only free quantity is `amax/sigma`, the block's outlier ratio. For 32
samples of a Gaussian its expectation is about 2.9. Real activations are
heavier tailed; measured means are 3.56 for the attention output and 4.42 for
the attention norm. Bounding it at **6** covers roughly the 99.9th percentile
for Gaussian blocks and leaves room for outlier-heavy ones:

```
tolerance = 6 / 439.9 = 1.4e-2
```

**Bracketing check**, required before adopting the bound. Observed relative rms
error with exact f32 activations: 6.70e-3 for `attn_out`, 1.09e-3 for the Q
projection. Both sit below 1.4e-2, so the derived bound brackets the
observation with roughly a factor of two in hand. Had it not, the difference
would be something other than q8_0 and the derivation would be wrong.

The observed values sit below the bound partly because trained weights are
aligned with their activations, so the signal is larger than the
random-alignment assumption used above. The bound is an upper estimate by
construction and is not tightened to match, since a tolerance fitted to today's
measurement stops being a derivation.

### Per-stage tolerance, derived

f32 machine epsilon is `2^-24`, about `5.96e-8`. For a dot product of length
`K` with independent rounding, error grows as roughly `sqrt(K) * eps`. All
values below are on `rms|a-b| / rms(oracle)`.

| stage | q4_0 matmul | derivation | tolerance |
|---|---|---|---|
| embedding lookup | no | a gather and a dequant, no accumulation; both sides decode the same bytes | `0` (exact) |
| RMSNorm | no | sum of 4096 squares, `sqrt(4096) * eps = 3.8e-6`, and the division cancels most common-mode error | `1e-5` |
| RoPE | no | elementwise; a few ulp of `sin`/`cos` between libm implementations | `2e-5` |
| attention scores and softmax | no | 128-dot at `6.7e-7`, amplified by `exp` at logits of order 1 to 20, common mode removed by normalisation | `5e-5` |
| attention output `kqv_out` | no | a convex combination whose weights sum to one, so it carries error without amplifying | `5e-5` |
| Q, K, V projections | yes | q8_0 activation, `6/439.9` | `1.4e-2` |
| attention output projection | yes | q8_0 activation | `1.4e-2` |
| SwiGLU gate, up, down | yes | q8_0 activation; independent of the 14336 width | `1.4e-2` |
| logits | yes | q8_0 activation, on top of accumulated drift | `1.4e-2`, plus the drift budget |

The embedding lookup is the one exact comparison, and it is exact for a reason:
no accumulation happens, so both sides perform the same f16 scale decode and the
same nibble arithmetic on the same bytes. A difference there is a defect in the
block layout or the dequant, not rounding.

Tolerances are ceilings, not targets. The observed error is recorded on every
comparison and is expected to sit well below. An observed error that moves
toward the ceiling without the code changing is itself a finding.

## Drift

A per-stage tolerance alone cannot tell whether the pass is slowly diverging.
A defect that adds a small consistent error every layer would pass all 32
per-layer checks and fail only at the logits, by which point the cause is 32
layers upstream.

So the comparison harness records, for every layer `N` from 0 to 31, the `rel`
error of `l_out-N`, and reports the sequence as a trend rather than only as
pass or fail:

- the per-layer error itself
- the growth ratio `rel(N) / rel(N-1)`
- the cumulative growth `rel(N) / rel(0)`

Expected behaviour is sub-linear accumulation: independent rounding errors
across layers add in quadrature, so `rel(N)` should grow roughly as `sqrt(N)`,
reaching order 5 to 6 times `rel(0)` by layer 31. A growth ratio consistently
above 1 by a fixed factor, rather than decaying toward 1 as `sqrt` does,
indicates a systematic error being re-injected each layer rather than random
rounding, and is a failure even when every individual layer is within
tolerance.

The drift table is printed for every full-pass run, not only on failure,
because the trend is the signal and a single number cannot carry it.

### Drift is the check on keeping the exact f32 path

Per-layer error now starts near `1e-3` rather than near `1e-5`, because each
layer contains several q4_0 matmuls whose reference operand is quantised. That
raises the stakes on the trend: with a larger starting error, a systematic
component compounds faster and has less room before it swamps the signal.

So unit 7 must show the growth ratio `rel(N)/rel(N-1)` **decaying toward 1**,
which is what independent per-layer error looks like when it adds in
quadrature. A ratio that holds steady above 1 means each layer re-injects a
correlated error rather than an independent one, and no per-layer tolerance
would catch it.

If unit 7 does not show that decay, keeping the exact f32 path was the wrong
call and the decision is revisited rather than the tolerance widened.

## What counts as a failed comparison

A layer comparison fails if any of the following hold:

- `rel` exceeds the stage tolerance
- the growth ratio indicates systematic rather than random accumulation, as
  above
- any element is NaN or infinite on either side
- shapes disagree
- the oracle dump for the stage is missing or empty, which is an instrument
  failure and is reported as such rather than treated as a pass

A failure names the stage, the layer, the element index of the worst
disagreement, both values, and the observed and permitted `rel`. It never
reports only that a tolerance was exceeded.

## Build order

One unit at a time, each committed separately, each verified against the oracle
before the next begins.

1. embedding lookup
2. RMSNorm
3. RoPE
4. attention, single layer, no cache
5. SwiGLU feed forward
6. one full transformer layer
7. all 32 layers to final logits

Units 1 through 5 are compared against the corresponding tensor for layer 0.
Unit 6 is compared against `l_out-0`. Unit 7 is compared against `l_out-N` for
every `N`, plus `result_norm` and `result_output`, and produces the drift table.

## Constraints

The standing repo and SPEC rules apply in full and are not restated here. The
ones with specific force in this step:

- Zero third-party runtime dependencies.
- `simd.rs` and the scalar reference are not modified. The step 1 bit-identity
  gate stays exactly as it is.
- `unsafe` only where genuinely required, with a `// SAFETY:` comment, counted
  into the printed total and checked by the existing test.
- Every unit is mutation tested, with the harness sanity-checked against known
  CAUGHT, SURVIVED, and BUILDFAIL outcomes first, and the sources verified
  pristine before a baseline is snapshotted. Survivors are justified
  structurally, not by reading the code and asserting they are equivalent.
- The prompt used for oracle comparison is fixed and recorded with the dumps, so
  a comparison can be reproduced exactly.
