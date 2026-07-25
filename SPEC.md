# stride

A memory bandwidth probe for quantized GEMV. Measures how close a q4_0 GEMV
kernel gets to this machine's real sequential memory read bandwidth.

Not in scope: model loading, GGUF parsing, tokenizers, inference. Weights are
synthetic.

## Measurement environments

Two machines with different jobs. The code is identical on both. What differs
is what the output is allowed to be used for.

### Development box - correctness only

| | |
|---|---|
| CPU | Intel Core i7-6500U @ 2.50 GHz (Skylake, family 6 model 78 stepping 3) |
| Cores / threads | 2 physical, 4 logical (SMT on) |
| L1d | 32 KiB per core, 8-way, 64 B line |
| L2 | 256 KiB per core, 4-way |
| L3 | 4 MiB shared, 16-way |
| Memory | host LPDDR3; the guest reports no usable topology |
| Environment | WSL2 under Microsoft Hyper-V, Linux 6.6.87.2 |
| Toolchain | rustc 1.96.0, no dependencies |

Relevant ISA flags present: `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`,
`sse4_2`, `popcnt`. No AVX-512.

This box is for correctness: tests, bit-identity, zero warnings. Any timing it
produces is a ratio and nothing more. Specifically:

- No absolute GB/s or microsecond figure from this box is recorded, quoted,
  or carried into any document.
- No `BENCHMARKS.md` is produced here. The file does not get created on this
  machine at all.
- Timings here are usable only as a same-run ratio, for example SIMD versus
  scalar within one invocation, as a sanity signal that the kernel is not
  pathologically wrong. A ratio from this box is never presented as a result.
- The reason is not politeness about hardware. It is a hypervisor-scheduled
  2-core laptop that is regularly saturated by unrelated work, and on it
  contention has previously dominated the quantity being measured.

At the time of writing this spec the box was not idle: `./build/test-drive
slow` at 100% CPU, 1-minute load average 1.00.

### Measurement box - the only source of results

**Vultr Bare Metal, single tenant.** No hypervisor, no co-tenants. Memory
configuration documented from the machine, not assumed from a product page.

Dedicated-vCPU cloud instances are **not** acceptable and are not a fallback.
Pinning vCPUs isolates execution resources; it does not isolate the memory
controller, the DRAM channels, or the shared last-level cache. Those are the
exact resources under measurement here, so a dedicated-vCPU instance leaves
the quantity being measured shared with strangers. Whatever number it produced
would be a measurement of someone else's workload as much as this one.

Exact model, ISA, L3 topology, and DIMM population are recorded per run from
the captures below rather than pinned in this document, because they are
properties of the machine that ran, not of the project.

Protocol, all of which is required for a run to count:

1. Machine verified idle immediately beforehand: `uptime`, and `ps` showing
   nothing competing. The observed load is recorded.
2. Capture, before the run, and embed verbatim in `BENCHMARKS.md`:
   - `lscpu`
   - `dmidecode -t memory`
   - `numactl --hardware`
3. **A single run.** Not a best-of several invocations, not a repeat until a
   number looks good. One invocation, and whatever it prints is the result.
   The 50 timed iterations and the min / median / p99 spread live inside that
   one invocation; that is where run-to-run variance is characterized.
4. All timing in-process, `std::time::Instant`, single thread. No number ever
   comes from a backgrounded or unwaited command.

`dmidecode` needs root and `numactl` may not be installed, so the harness does
not shell out for these. They are captured as an explicit pre-run step and
pasted into the report. The harness independently prints its own environment
banner - CPU model from `/proc/cpuinfo`, detected ISA features, load average -
and that banner must agree with the captured output. Disagreement invalidates
the run.

`BENCHMARKS.md` is written only on the measurement box, only from a run that
satisfied all four points above, and it states which machine produced it.

## The denominator

Single thread is the whole shape of this measurement, and on a many-channel
server part a single core cannot saturate platform bandwidth. Queue depth from
one core runs out before the channels do. This is a fact about the hardware,
not a defect in the kernel, and no amount of kernel work removes it.

Therefore the denominator is **always the streaming baseline measured in the
same invocation**, single thread, same machine, same state. Numerator and
denominator are then the same kind of quantity: bytes per second one core can
actually pull from DRAM.

- No platform peak figure is printed. Not from a spec sheet, not from
  `channels * speed * width`, not in the harness output, not in
  `BENCHMARKS.md`, not as a comment.
- Nothing is compared against a theoretical maximum anywhere in this project.
- The harness still prints the two absolute numbers and does not divide them.
  That constraint is unchanged. "The denominator is the streaming baseline"
  says which number is the correct one to divide by when you do it yourself,
  not that the code should do it.

A figure derived from these two numbers is a fraction of achievable
single-thread read bandwidth. It is not a fraction of platform bandwidth and
must never be described as one.

## L3 detection and rotation

Cache size is detected at runtime from
`/sys/devices/system/cpu/cpu0/cache/index*/`, reading `level`, `size`, and
`shared_cpu_list`. No dependency, no hardcoded constant, no spec-sheet value.

On chiplet parts this is ambiguous and the ambiguity matters. `lscpu` reports
L3 aggregated across all CCDs; a single thread only ever sees its own CCD's
slice. Sizing a buffer against the aggregate over-rotates, sizing against the
slice may under-rotate, and under-rotation silently turns a memory benchmark
into a cache benchmark.

Over-rotation is the safe direction, so the **aggregate is used for sizing**.
It is not used silently. The harness prints:

- the per-instance L3 slice for the running thread's cache domain
- the aggregate L3 across all instances
- the number of L3 instances
- the buffer or footprint size
- the **rotation multiple** against the value actually used for sizing

so the over-rotation is visible in the output rather than buried in a
justification. Both L3 values appear even when they are equal, so a monolithic
part and a chiplet part produce the same shaped report.

If sysfs is unreadable the harness says so by name and does not substitute a
guess. A run without detected cache sizes is not a valid measurement run.

## Target ISA

**AVX2.** This is now a decision, not a placeholder.

The reasoning is bit-identity, not throughput. Unit 4 requires the SIMD kernel
to be bit-identical to the scalar reference, verified by a mandatory
cross-check. A kernel written against an ISA the development box cannot
execute cannot be cross-checked before it ships to the measurement box, which
means the one hard correctness gate in this project would be unverified at the
moment it matters. AVX2 is the widest x86-64 vector ISA the development box
executes, so it is the widest one whose bit-identity can actually be proven.

If the Vultr part turns out to have AVX-512, that remains true and AVX2
remains the choice. An AVX-512 kernel here would be a wider kernel with an
untested correctness claim, which is worth less than a narrower kernel with a
proven one. It is also very likely irrelevant to the result: this kernel is
memory bound by construction, and vector width is not what limits a kernel
waiting on DRAM.

Selection is at runtime via `is_x86_feature_detected!("avx2")`. If the check
fails the harness runs scalar only and prints that it did. It never falls back
silently, and a scalar-only run is not a valid measurement run.

`fma` and `f16c` are present on both boxes and deliberately unused. Reasons
under "Bit-identity" below.

## Workspace layout

```
stride/
  Cargo.toml        workspace root, members only
  SPEC.md
  stride-kernels/   scalar reference, SIMD kernel; the only crate with unsafe
  stride-bench/     streaming baseline, harness, reporting; binary
```

Crate names `stride-kernels` and `stride-bench`; library namespace `stride`
(`stride-kernels` sets `[lib] name = "stride"`). No third-party dependencies
in either crate. No further crates.

## q4_0 block layout

18 bytes per block, 32 weights per block, no padding, blocks contiguous.

| offset | size | meaning |
|---|---|---|
| 0..2 | 2 | scale, IEEE 754 binary16, little endian |
| 2..18 | 16 | 32 packed 4-bit quants |

Nibble ordering is **ggml q4_0**: byte `2 + i`, for `i` in `0..16`, holds
weight `i` in its low nibble and weight `i + 16` in its high nibble. The two
halves of a block are split across the 16 bytes, not interleaved in pairs.

This also suits the vector kernel: masking the low nibbles of a 16-byte load
yields weights `0..16` in order and shifting right by 4 yields weights
`16..32` in order, so every group of 8 lanes holds 8 consecutive weight
indices and the lane assignment under "Bit-identity" falls out for free.

Dequantization, per weight:

```
weight = (nibble as i32 - 8) as f32 * scale
```

Nibbles are unsigned 0..=15, so the weight range is `[-8*scale, 7*scale]`.

f16 to f32 conversion is written by hand from the bit pattern. No `half`
crate, no `f16` primitive, no `vcvtph2ps`. It handles: zero and negative zero,
subnormals, normals, infinities, NaN (payload preserved where representable),
and the sign bit in every case.

## GEMV

`y[M] = W[M, K] * x[K]`, with `W` in q4_0, `x` and `y` in `f32`.

`K` need not be a multiple of 32. A row is stored as `ceil(K / 32)` blocks;
quants past index `K - 1` in the final block are not read and do not
contribute. Rows are contiguous and each row starts on a fresh block; there
is no packing across the row boundary.

`M >= 1`, `K >= 1`. Zero-length inputs are rejected with a named error, not
silently treated as an empty product.

## Bit-identity

Requirement 4 is that the SIMD kernel produces results bit-identical to the
scalar reference. Floating point addition is not associative, so this is a
constraint on both kernels, not just the SIMD one. The accumulation order is
therefore part of this spec and both implementations obey it.

**Canonical order.** Each row uses 8 lane accumulators. Weight index `k`
accumulates into lane `k % 8`. This is exactly the lane assignment an
`__m256` accumulator produces when consuming 8 consecutive weights per
instruction, so the SIMD kernel gets it for free and the scalar reference is
written to match.

**Canonical reduction.** The 8 lanes reduce in the fixed tree that the
128-bit-halves-then-shuffle sequence performs:

```
b0 = a0 + a4    b1 = a1 + a5    b2 = a2 + a6    b3 = a3 + a7
c0 = b0 + b2    c1 = b1 + b3
y  = c0 + c1
```

**The lane assignment is exact, not a grouping.** The vector kernel matches
lane for lane. It does not get to satisfy the constraint by reproducing only
the even/odd split the reduction tree happens to induce.

Observed while mutation testing unit 1: rotating the lane assignment, so
weight `k` lands in lane `(k + r) % 8`, produces bit-identical output for
**finite** inputs. Every rotation either preserves the tree's even and odd
groups or exchanges them, and exchanging them only commutes operands.

That equivalence is finite-only and is not a licence to relax anything. On
x86, `addps` propagates the *first* source operand's payload when both sources
are NaN, so commuting operands is observable whenever a NaN reaches the adder.
The final `c0 + c1` is precisely where the exchange happens, so it is precisely
where the argument breaks. A kernel relying on rotation invariance would agree
with the reference on every finite test and diverge on the first NaN.

The note is recorded because it explains why one mutation in unit 1 was not
caught, not because the constraint bends. Unit 4's cross-check is the only hard
correctness gate in this project and it does not get relaxed to buy freedom
nothing needs.

**Per-weight expression order.** Both kernels compute
`((q - 8) as f32 * scale) * x[k]` and then add. Two separate multiplies, in
that order. Not `q * (scale * x)`, which rounds differently.

**FMA and F16C are deliberately excluded.** Both instruction sets are present
on both machines and both are available to the kernel. Neither is used. This
is a decision, not an oversight, and not a gap to be closed later by someone
who notices the hardware supports them.

The reason is determinism. `mul` then `add` rounds twice; `vfmadd` rounds
once, so a kernel using `_mm256_fmadd_ps` produces different bits from the
scalar reference on ordinary inputs. `vcvtph2ps` decodes f16 in hardware where
the reference decodes it in software, a second independent source of
divergence. Excluding both means the two kernels differ in how fast they run
and in nothing else, which is what makes the cross-check in unit 4 a real
gate rather than a tolerance check.

The cost is throughput, and it is accepted. In a kernel that is memory bound
by construction it is very likely unmeasurable, but it is accepted either way,
because the bit-identity requirement is not negotiable against a faster
number.

The f16 decode is therefore the hand-written scalar routine in both kernels,
once per block. At 32 weights per block its cost is noise.

The tail block when `K % 32 != 0` is handled in the SIMD kernel by the same
scalar epilogue, still writing into the same 8 lane accumulators, so the
order above holds for every `K`.

## Tests

Property test: scalar dequant against an independent known-good expansion
that unpacks nibbles the slow obvious way.

Required cases:

- scale is zero (every weight is zero, including where nibble != 8)
- all nibbles zero (every weight is `-8 * scale`)
- all nibbles 15 (every weight is `7 * scale`)
- `K` not a multiple of 32, including `K = 1` and `K = 33`
- `M = 1`
- a single block, `M = 1, K = 32`

Cross-check test, mandatory: SIMD against scalar.

It runs on **randomized inputs**, not only on the curated cases above. Curated
vectors test the bit patterns someone thought to write down; nibble unpacking
bugs live in the ones nobody did, such as a byte whose two nibbles are swapped
only when the high nibble happens to be 8, or a sign that only goes wrong for
one quant value. Random scales, random nibbles, random `x`, across several
shapes including at least one whose `K` is not a multiple of 32.

The curated edge cases are kept and run as well. Random inputs are in addition
to them, not instead of them.

Comparison is raw `u32` bit patterns. **No epsilon comparison anywhere in this
project**, in this test or any other. On mismatch it fails loudly, naming the
row, the column, both bit patterns, and the seed. It is skipped only if AVX2
is absent at runtime, and skipping prints a warning.

Randomness is a small in-crate xorshift seeded with a fixed constant. No
`rand` crate. **The seed is printed with the results**, on success as well as
on failure, so any run can be reproduced exactly from its own output.

**Random corpora contain finite scales only.** Every generated f16 scale is
finite by construction: infinity and NaN are excluded before a block is
packed, and a test asserts that the generators cannot emit them. This is not
squeamishness about hard cases. `to_bits()` comparison is payload sensitive,
and NaN payload propagation through an adder is operand-order dependent on
x86, so a NaN in a random corpus would produce mismatches that say nothing
about the kernel under test. Infinity and NaN decoding is covered instead by
explicit bit patterns compared against explicit expected values, where the
payload is stated rather than generated.

## Mutation testing, and the harness that does it

Tests are checked by mutating the source and confirming the suite goes red. A
green suite proves nothing on its own; it has to be shown capable of failing.

**The mutation harness is itself an instrument and is under the same rule.**
Its output is not trusted until its reporting has been sanity checked against
a mutation whose outcome is known in advance. This is not a formality. The
first harness written for unit 3 reported survivors for mutations that had
merely failed to compile, and its replacement reported real catches as build
failures because it matched cargo's `error: test failed` line. Five results in
one sweep were noise, and it was caught by disbelieving an implausible result,
not by a test.

Both failure directions are dangerous, and they are dangerous in opposite ways:

- A **false SURVIVED** reads as a hole in the tests. The cost is work spent
  writing a test for a case that was already covered.
- A **false BUILDFAIL**, or a false catch, hides a real hole. The cost is a
  gap that stays open while the report says it is closed.

The second is the one that matters, and it is the quiet one. So before any
sweep is believed, the harness must distinguish, on known inputs: a mutation
the tests catch, a mutation the tests miss, and a mutation the compiler
rejects. A sweep whose harness has not been checked that way is not evidence.

## Streaming read baseline

The measured ceiling for the machine the run happens on. Not a spec-sheet
number, and not carried over from a previous run or a different box.

- Buffer size is `max(256 MiB, 16 * aggregate L3)`, computed at runtime from
  the detected value, heap allocated and touched once before timing. The size
  and its rotation multiple are printed.

> **The buffer scales with reported L3, so it must be checked before the box is
> rented.** The 16x multiple is applied to the aggregate, and on a large server
> part the aggregate runs to hundreds of MiB: a 256 MiB aggregate asks for a
> 4 GiB buffer, a 384 MiB aggregate for 6 GiB. Confirm the candidate machine's
> RAM against `16 * aggregate L3` before ordering it. Discovering an allocation
> failure on hardware billed by the hour is a self-inflicted cost, and the
> harness cannot rescue it: shrinking the buffer to fit would silently drop the
> rotation multiple and measure cache.
- Read sequentially, single thread, accumulating into a sum that is consumed
  afterwards so nothing is optimized out.
- Warmup pass, then timed passes; report GB/s from the best pass, and also
  the median.
- GB/s means bytes / 1e9 per second, decimal, stated in the output.
- The baseline is measured in the same invocation as the GEMV benchmark, so
  both see the same machine state.

## Benchmark harness

### Shapes

Three real Llama 3 8B projection shapes, not invented round numbers. Model
constants: `hidden_size` 4096, `intermediate_size` 14336, GQA ratio 4.

| shape | M | K | blocks/row | weight bytes | single-copy vs dev L3 |
|---|---|---|---|---|---|
| `ffn_up` | 14336 | 4096 | 128 | 33,030,144 | 7.875x |
| `attn_qo` | 4096 | 4096 | 128 | 9,437,184 | 2.25x |
| `attn_kv` | 1024 | 4096 | 128 | 2,359,296 | 0.5625x |

`x` is 16,384 bytes for all three since `K` is common. `y` is `4 * M`.

`ffn_up` carries most of the weight footprint and is what sets decode latency,
so it is the shape that matters most here.

**Reported separately, never averaged.** There is no combined figure, no mean
across shapes. Three shapes, three sets of numbers. `attn_kv` at 2.25 MB per
call is short enough that its throughput is shaped by hardware prefetching and
memory latency rather than sustained bandwidth: a different regime with a
different cause, which averaging into `ffn_up`'s sustained-bandwidth number
would erase. That is why it is reported on its own, not because it is allowed
to stay in cache.

### Rotation

Every shape rotates. A shape whose single weight footprint does not by itself
exceed the cache is given enough copies that the pool does, and consecutive
runs cycle through the copies, so no run reads lines the previous run left
resident. This holds for a 2.25 MB matrix exactly as for a 31.5 MB one; the
small matrix just needs more copies.

**Copy count, every shape, no size test:**

```
copies = ceil(2 * aggregate_L3 / weight_bytes)   (minimum 1)
```

The pool is `copies * weight_bytes`, which is at least twice aggregate L3 by
construction. Sizing is against **aggregate** L3, not the per-instance slice:
on a chiplet part a single thread sees only its slice, but sizing to the
aggregate over-rotates, and over-rotation is the safe direction.

Sequential streaming reads already evict the previous iteration's lines, so 2x
is enough to guarantee the working set does not survive between calls. A larger
multiple would only spend real memory to prove what 2x already proves.

`attn_kv` on a 4 MB L3 wants four copies, 9 MB, and streams from DRAM like the
others. That is correct, not a warning condition. There is no residency case
and no shape that is "expected to stay in cache"; the earlier framing to that
effect was the defect this rule replaces.

### Rotation warning

The warning fires only when the pool **still** cannot reach twice aggregate L3
after rotation. With the copy rule above that cannot happen except under
memory exhaustion, where the requested pool will not allocate. So in a healthy
run the warning never fires. If it does fire, the run is not a memory bandwidth
result, because at least one shape was measured partly from cache.

The warning is not an informational per-shape flag and is not a normal
outcome. It is a failure signal.

### Pool memory

Each shape's pool is `copies * weight_bytes`. The harness prints that per shape
and the total across shapes. The measurement box must be checked against the
total, alongside the `16 * aggregate L3` streaming buffer, before it is rented:
on a large-L3 part the pools grow with the copy count, and an allocation
failure discovered on hardware billed by the hour is a self-inflicted cost.

### Timing

Warmup runs, then 50 timed runs, single thread, per shape, for scalar and for
SIMD.

Output, per shape, in this order:

1. copy count, pool bytes, and the pool multiple against aggregate L3
2. bytes read per call, computed from the block count, printed as an absolute
   byte count (weight bytes, and `x` and `y` bytes listed separately)
3. min, median, p99 wall time in microseconds
4. achieved GB/s, scalar and SIMD

Machine-wide, printed once, not repeated per shape:

5. total pool RAM across all shapes
6. the streaming baseline GB/s from the section above
7. the total count of `unsafe` blocks in the workspace
8. the seed

Preceded by the environment banner described under "Measurement box" and the
cache block described under "L3 detection and rotation".

No percentage-of-peak figure is printed. No ratio of achieved to baseline is
printed. No platform peak is printed. The absolute numbers are reported and
left alone.

The harness output is byte-for-byte the same shape on both boxes. Nothing in
the code knows which machine it is on and nothing is suppressed on the
development box. The distinction between the two boxes is about what may be
recorded, and it is enforced by the person running it, not by a flag. On the
development box the output is read as a ratio and then discarded.

## Pass / fail

Correctness, checked on the development box:

- every test in "Tests" passes
- the SIMD cross-check is bit-identical, `u32`-for-`u32`, on every case
- `cargo build` and `cargo test` are clean under `-D warnings`
- no `unsafe` outside `stride-kernels`'s SIMD module, and a `// SAFETY:`
  comment on every `unsafe` block
- no `unwrap` or `expect` outside test code
- the harness completes 50 timed runs in-process and prints all five output
  items, plus the environment banner

A valid measurement run, on the measurement box only:

- all of the correctness list above still holds on that box
- the box is single-tenant bare metal, not a dedicated-vCPU instance
- `lscpu`, `dmidecode -t memory`, and `numactl --hardware` captured before the
  run and embedded verbatim in `BENCHMARKS.md`
- machine verified idle beforehand, observed load recorded
- one single run, and its output is the result
- the harness environment banner agrees with the captured output
- cache sizes were detected from sysfs, not guessed, and both the per-instance
  and aggregate L3 values are in the output with their rotation multiples
- all three shapes reported separately, with no averaged or combined figure
- every shape's pool reached twice aggregate L3, so the rotation warning did
  not fire for any shape
- required pool RAM per shape and in total was checked against the box before
  it was rented
- no platform peak figure appears anywhere in the output or the report

The rotation warning firing for any shape invalidates the run: it means that
shape was measured partly from cache. It is a failure signal, not an expected
per-shape state.

Fail is any of the above not holding. In particular a bit mismatch is a fail,
not a tolerance to widen; and a number produced on the development box is not
a result no matter how clean the run looked.

There is **no** throughput threshold. The achieved GB/s and the baseline GB/s
are measurements, not gates. Nothing in this project passes or fails on how
fast it is.

## Unsafe budget

All `unsafe` lives in one module of `stride-kernels`. It is confined to:
target-feature-gated AVX2 intrinsics, and unaligned loads from slices whose
bounds are checked in safe code immediately before the block. Every block
carries a `// SAFETY:` comment naming the invariant it relies on. The total
count is printed at the end of the benchmark run.

### Known item: `wrapping_add` for pointer arithmetic

`simd.rs` advances block and group pointers with `wrapping_add` rather than
`add`. This is correct as written, because `validate` establishes every bound
before the kernel is entered, but the choice is worth recording rather than
leaving to be rediscovered.

`wrapping_add` wraps silently. It cannot produce a diagnostic, so if `validate`
ever regresses, or a caller reaches the kernel by some future path that skips
it, the arithmetic quietly computes a wrong address instead of trapping. The
safety argument therefore rests entirely on a check made somewhere else, and
nothing local to the kernel would notice if that check went away.

A future revision should replace it with `add` plus a bounds check **hoisted
out of the hot loop**, or with `debug_assert` on the derived pointers. What it
must not do is assert per element: this kernel is memory bound and a
per-element branch in the innermost loop would change the thing the benchmark
measures. The point of recording this is that the fix has a right and a wrong
shape, and the wrong shape is the tempting one.

No code change accompanies this note. The kernel is unchanged and the
bit-identity gate is untouched.

## Build order

Units land one at a time, each implemented, tested, and committed on its own,
with review before the next starts.

1. scalar reference GEMV
2. tests
3. streaming read baseline
4. AVX2 GEMV
5. benchmark harness

Work stops after unit 5.
