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

`output.weight` is **Q6_K**, not q4_0: the one tensor in this file that is
neither q4_0 nor f32. See SPEC-GGUF.md for the layout and how the expansion is
verified. It does not go through the q4_0 GEMV; the path expands a row of
super-blocks to f32 and takes an exact f32 dot, which is the same arithmetic
every other stage here uses. `simd.rs` is untouched.

Orientation is asserted from the stored dims rather than inferred. The tensor
is `{4096, 128256}` and a transposed read has an identical element count, so no
length check can distinguish the two; the widths are taken from `dims[0]` and
`dims[1]` and the vocabulary width is then cross-checked against
`llama.vocab_size`.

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

The only free quantity is `amax/sigma`, the outlier ratio. For 32 samples of a
Gaussian its expectation is about 2.9. Real activations are heavier tailed;
measured means are 3.56 for the attention output and 4.42 for the attention
norm. Bounding it at **6** covers roughly the 99.9th percentile for Gaussian
blocks and leaves room for outlier-heavy ones:

```
tolerance = 6 / 439.9 = 1.4e-2
```

**Which ratio the 6 bounds, corrected after measurement.** Stated per block,
`amax/sigma <= 6` is breached in every layer of this model, by a wide margin:
the worst single block runs from 17.9 to 88.3 across the 32 layers. The bound
survives anyway because the quantity that sets a tensor's relative rms error is
not its worst block but the quadratic mean of the block maxima, since the error
rms over `B` blocks is `sqrt(mean_b(amax_b^2)) / (127 * sqrt(12))` against a
signal rms of `sigma`. So the governing ratio is

```
R = sqrt(mean_b(amax_b^2)) / sigma
```

and the 6 bounds `R`, not any individual block. A handful of spiky blocks moves
`R` very little, which is why a per-block breach of 15x leaves the tolerance
intact. The earlier per-block phrasing was wrong about what it constrained
while being right about the number.

**Measured `R`, all 32 layers**, on the four activations the reference
quantises to q8_0: `attn_norm` feeding Q, K and V, `kqv_out` feeding the
attention output projection, `ffn_norm` feeding gate and up, and `silu(gate) *
up` feeding down. Taking the largest of the four per layer, `R` runs from 3.683
at layer 24 to **5.475 at layer 11**, and never reaches 6. The assumption holds
at every depth, so the single-layer bound stays uniform at `1.4e-2` and needs
no per-layer or depth-dependent treatment.

**Layer 31 is not explained by outliers.** Its isolated error is 8.996e-3, the
largest of any layer and about 1.7x its neighbour, which invites the
late-layer-activation-outlier story. That story is measured here and does not
hold: layer 31's `R` is 4.963, mid-range, and lower than layer 11's 5.475,
whose isolated error is only 5.749e-3. Whatever raises layer 31 is not its
outlier ratio. It stays inside the single-layer bound, so it is recorded as
unexplained rather than accommodated. Attributing it would need an oracle dump
of layer 31's intermediates, which the current dump filter does not capture.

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

### Deriving the cumulative tolerance at depth

The bound above is a **single-layer** bound. Applying it unchanged at depth 32
is a category error: it constrains the error one layer introduces, and the
accumulating pass measures the error 32 layers have introduced between them.
The number is not wrong, it is being asked the wrong question.

Two quantities set the accumulation. The first is `s`, the single-layer bound,
`1.4e-2`, uniform because `R` was measured at every depth and never reached 6.
The second is the **carry gain** `g`: the factor by which a layer multiplies
the relative error it inherits, as distinct from the error it adds. Running
every layer on the oracle's own `l_out-(N-1)` isolates the second from the
first, because error cannot accumulate under that condition. With `iso(N)` the
isolated error and `acc(N)` the accumulating error, and the two treated as
independent,

```
acc(N)^2 = (g * acc(N-1))^2 + iso(N)^2
```

which inverts to a measurement of the gain:

```
g(N) = sqrt(acc(N)^2 - iso(N)^2) / acc(N-1)
```

**Measured**: `g` runs from 0.779 to 1.008 with a mean of **0.915**, rising
from about 0.87 over the first half to about 0.98 over the last ten layers.
Every layer contracts the error it inherits, or at the single exception leaves
it unchanged to within measurement noise. This is the finding that keeps the
exact f32 path: a composition re-injecting correlated error shows `g > 1`.

Unrolling the recurrence with uniform `s` gives a closed form:

```
bound(N) = s * sqrt( sum_{k=0..N} g^(2k) )
         = s * sqrt( (1 - g^(2(N+1))) / (1 - g^2) )      for g < 1
         = s * sqrt(N + 1)                                for g = 1
```

Sub-unity `g` makes this **saturate** rather than grow without limit, because
old error decays geometrically while new error is added at a constant rate.
That is the structural reason a 32-layer stack does not accumulate 32 layers
of error.

**The gate uses `g = 1`**, giving `bound(N) = 1.4e-2 * sqrt(N + 1)` and
`7.9e-2` at layer 31. Not the measured 0.915, because `g = 1` is the weakest
claim the measurement supports: the largest observed gain is 1.008, one layer,
within noise of unity, and a ceiling must not rest on a mean when the maximum
sits above it. Under `g = 1` the formula is exactly the `sqrt(N)` quadrature
this document already predicted for independent per-layer error, now stated as
a bound rather than an expectation.

**The assumption is gated, not assumed.** `bound(N) = s * sqrt(N+1)` is valid
only while `g <= 1`, so the harness measures `g(N)` at every layer and fails if
it exceeds unity by more than measurement noise. Without that check the
cumulative bound would be an unverified premise; with it, the premise is
re-established on every run.

**Bracketing check**, required before adopting the bound and performed against
the observation rather than fitted to it. Observed `acc(31)` is `1.6457e-2`.
The `g = 1` ceiling is `7.9e-2`, which brackets it with 4.8x in hand. The
tighter form at the measured `g = 0.915` gives `1.4e-2 * 2.474 = 3.46e-2`,
bracketing with **2.11x** in hand, which is the same headroom the single-layer
bound carries against its own observation (`1.4e-2` against `6.70e-3`, 2.09x).
The cumulative bound inheriting the single-layer bound's headroom almost
exactly is the sign that it was derived from it rather than fitted to the
observation it has to cover.

### Deriving the logit tolerance, where the block size changes

The unembedding is Q6_K, and llama.cpp's type traits give Q6_K a `vec_dot_type`
of `GGML_TYPE_Q8_K`, read from source rather than assumed. So the activation
entering the logit projection is quantised in **256-value blocks**, not the
32-value q8_0 blocks every layer matmul uses.

The divisor does not change. `quantize_row_q8_K_ref` uses `iscale = -127.f/max`,
so the step is `amax/127` exactly as q8_0, and the relative error is again
`R / (127 * sqrt(12)) = R / 439.9`. This is worth stating because a commented-out
`const float iscale = -128.f/max;` sits on the line directly above the live one,
and taking it would put the derivation 0.8% off for no visible reason.

**The outlier ratio does change, and the 6 does not transfer.** `R` is built
from the maximum of a block's samples, and the maximum grows with the sample
count. For Gaussian samples the expected `max|z|/sigma` over `n` values goes as
`sqrt(2 ln 2n)`, which is where the 2.9 quoted above for 32 values comes from:
`sqrt(2 ln 64) = 2.88`. At 256 values it is `sqrt(2 ln 512) = 3.53`.

The 32-value bound of 6 was set at roughly 2.07 times that Gaussian
expectation, to leave room for heavier tails. Applying the **same rule** at 256
scales it by the same ratio:

```
outlier bound at 256 = 6 * (3.53 / 2.88) = 7.35
s_logits = 7.35 / 439.9 = 1.67e-2
```

This is derived from the block size, not fitted: the measured value is **6.038**
and the bound is 7.35, so the derivation was not tuned to clear the
observation. Had 7.35 come out below 6.038 the conclusion would have been that
something other than block width is contributing, and the bound would not have
been widened to cover it.

The logits then sit one matmul past layer 31 and carry both terms:

```
bound(logits) = sqrt( bound(31)^2 + s_logits^2 )
              = sqrt( 7.92e-2^2 + 1.67e-2^2 ) = 8.09e-2
```

**Observed 1.50e-2, or 18.5% of the bound.** The top five token ids agree with
the oracle exactly, in identity and in order, which is the property step 6
actually consumes and which a relative rms error cannot establish on its own.

### Isolated and accumulating are different comparisons

These two are not interchangeable and must never be checked against each
other's bound:

- **Isolated comparison.** Each stage or layer is fed the oracle's own input.
  Error cannot accumulate, so what is measured is that stage's own error. The
  **per-stage tolerances** below apply here, unchanged, including the `1.4e-2`
  q4_0 matmul bound. This is the sensitive gate: a defect in one layer shows up
  at full strength and is not diluted by anything upstream.
- **Accumulating comparison.** Only the embedding is supplied and every layer
  consumes stride's own output. What is measured is the error the whole prefix
  has produced. The **cumulative bound** `s * sqrt(N+1)` applies here, together
  with the carry-gain check. A per-stage tolerance applied here is too tight at
  depth and would fail a correct implementation; the cumulative bound applied
  to an isolated comparison is too loose and would pass a broken layer.

Both run on every full-pass gate. Neither replaces the other: the isolated pass
localises a defect to a layer, and the accumulating pass is the only thing that
sees error compounding across layers.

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
| logits | yes, Q6_K not q4_0 | Q8_K activation, on top of accumulated drift | see below |

All of the above are **isolated** tolerances: they apply when the stage is fed
the oracle's own input. The accumulating pass at depth `N` uses
`1.4e-2 * sqrt(N + 1)` instead, and the logits, which sit one matmul past layer
31, use `sqrt(bound(31)^2 + s_logits^2)`.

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

plus, from the isolated pass, that layer's own error `iso(N)` and the carry
gain `g(N)` derived from the pair.

Expected behaviour is sub-linear accumulation: independent per-layer error adds
in quadrature and old error is contracted by a sub-unity carry gain, so `rel(N)`
saturates rather than growing without limit. Observed cumulative growth over 31
layers is 2.28x, against the 5.7x a pure `sqrt(32)` quadrature would allow.

The failing condition is `g(N) > 1` sustained, not a growth ratio above 1. See
below for why the growth ratio was the wrong instrument.

The drift table is printed for every full-pass run, not only on failure,
because the trend is the signal and a single number cannot carry it.

### Drift is the check on keeping the exact f32 path

Per-layer error now starts near `1e-3` rather than near `1e-5`, because each
layer contains several q4_0 matmuls whose reference operand is quantised. That
raises the stakes on the trend: with a larger starting error, a systematic
component compounds faster and has less room before it swamps the signal.

The original test for this was the growth ratio `rel(N)/rel(N-1)` decaying
toward 1. **That instrument was replaced, because it cannot discriminate.** The
ratio mixes two causes with the same signature: a layer re-injecting correlated
error, and a clean layer whose input has already drifted. Both make the ratio
sit above 1. Run on this model the ratio oscillates around 1.0 without decaying
cleanly, which under the old reading would have condemned a composition that
turned out to be correct.

The instrument that does discriminate is the **isolated pass**: every layer fed
the oracle's own `l_out-(N-1)`, so error cannot accumulate and what remains is
the layer's own error at its own depth. The test is then on the carry gain `g`
derived above, not on the growth ratio:

- `g <= 1` at every layer means each layer contracts or preserves the error it
  inherits and adds only its own. The composition is clean and the accumulating
  curve is carried-in q4_0 versus q8_0 divergence.
- `g > 1` sustained means correlated error re-injected each layer. Keeping the
  exact f32 path was the wrong call, and the decision is revisited rather than
  the tolerance widened.

Measured for this model: `g` mean 0.915, maximum 1.008, and the isolated error
carries a **negative** slope across layer index of `-7.8e-5` per layer, falling
from a first-half mean of 6.00e-3 to a second-half mean of 4.29e-3. The
composition is clean and the exact f32 path stands.

## What counts as a failed comparison

A layer comparison fails if any of the following hold:

- `rel` exceeds the stage tolerance on an isolated comparison, or the
  cumulative bound `1.4e-2 * sqrt(N+1)` on an accumulating one
- the carry gain `g(N)` exceeds 1 beyond measurement noise, which invalidates
  the premise the cumulative bound rests on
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
7. all 32 layers to `result_norm`, with the cumulative bound derived and the
   isolated pass added as the instrument that makes it honest
8. Q6_K expansion for the unembedding, then the logits and their ranking

Unit 8 was not in the original plan. It was forced by a fact about the file
rather than chosen: `output.weight` is Q6_K, so unit 7 could reach
`result_norm` and no further. Splitting it out rather than folding it into unit
7 keeps the tolerance work and the new quantisation format in separate commits,
which is what makes either reviewable.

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
