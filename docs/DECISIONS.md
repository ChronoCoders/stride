# Decisions

Technical and spec decisions made after the specs were locked. One entry per
decision: what was decided, the alternative that was rejected, and why.

## 2026-11-28, post-audit

### 1. Fix order

Order: the two broken tests first. Then P1 together with the latency reporting
gap. Then H1, H2, H3, H4, then M1 to M7. Then the findings of the second audit
report: N1 to N5, L1 to L5, S1 to S6, P2, and the stale SPEC-TOKENIZER.md
ground-truth text. Then the weak timing bounds at
`stride-bench/tests/gemv.rs:258`, `stride-bench/src/stream.rs:85` and `:103`,
which only assert `as_nanos() > 0`. On a faster machine these do not fail under
the timer mutants that fail them on the development box, so they guard nothing
portably. Then the Low findings. Each finding in its own round.

Rejected: fixing H1 before P1.
Why: no shipped binary starts the server, so H1 and H2 are reachable only
through the library. Their fixes must be tested through the real binary, which
P1 provides.

### 2. Gate script and tracked hooks

Decided: one tracked gate script that runs every check, keeps running after a
step fails, prints one PASS or FAIL line per step and exits non-zero if any step
failed. The steps are:

- `cargo fmt --check`
- clippy with `-D warnings`
- the full test suite
- `cargo audit`
- Miri for the crates that contain unsafe
- the unsafe-code attribute check
- the dash sweep
- the instruction-file leak check

Tracked git hooks enabled through `core.hooksPath` share one check library with
the gate script. No CI.

Rejected: a gate script with no hooks.
Why: rules are enforced by machine, not by instruction. Without hooks a commit
can land that the gate would have failed.

### 3. Formatting

Decided: the commit that adds the gate script puts `cargo fmt --check` in the
gate and formats the whole tree in that same commit.

Rejected: a separate formatting commit.
Why: a commit whose only subject is formatting is not allowed. The formatting
rides inside a commit that changes the repository for a real reason.

### 4. Generation capacity cap (H1)

Decided: generation capacity is bounded by `llama.context_length` read from the
GGUF, in both the server and the CLI.

Rejected: a separate configurable limit.
Why: the model file already states the largest sequence it supports, and a
second limit would be a second source of the same fact.

### 5. Hostile GGUF files (M1)

Decided: the model file is untrusted input, and handling a hostile GGUF file is
in scope.

Rejected: treating the model file as trusted local data.
Why: model files are downloaded, and the reader parses sizes and counts straight
from the file.

### 6. Unsafe lint

Decided: `#![deny(unsafe_code)]` at every crate root by default, with
`#[allow(unsafe_code)]` plus a `SAFETY` comment at each genuine site.
`#![forbid(unsafe_code)]` only for crates that genuinely contain no unsafe.

Rejected: `forbid` as the default.
Why: `deny` keeps every unsafe site visible and greppable. `forbid` is all or
nothing and gets removed wholesale at the first real need.

## 2026-11-28, build decisions made earlier and recorded now

These four were made while the code was written and lived only in a commit
message or a code comment. The date in each heading is when it was decided.

### 7. Cargo.lock is committed (2026-07-23, commit 90f8a00)

Decided: `Cargo.lock` is tracked, so the measurement box builds from pinned
inputs.

Rejected: leaving `Cargo.lock` untracked and letting each machine resolve its
own versions.
Why: a measurement taken on one build must be reproducible on another. Today the
lock lists only the eight workspace crates, so it pins no external version yet.
It starts to matter the day a dependency is added.

The rejected alternative was reconstructed afterwards and was not recorded at
the time.

### 8. Minimum supported Rust version is 1.88 (2026-07-25, commit ea034e7)

Decided: `rust-version = "1.88"` in the workspace manifest. It was checked, not
assumed. 1.88 builds the workspace, and 1.87 fails on `slice_as_chunks`
(E0658). Let-chains in `if let ... &&` also need 1.88.

Rejected: 1.85, the lowest version edition 2024 alone would allow, and leaving
the field unset.
Why: 1.85 would promise support that the code does not have. An unset field
lets an old compiler fail with a feature error instead of a clear version
message. The pinned toolchain file is a separate matter and is still to come
under finding H3.

### 9. opt-level 2 for the test and dev profiles (2026-07-26, commit 2812b6c)

Decided: `[profile.test]` and `[profile.dev]` both set `opt-level = 2`. The tests
run the real model, and a full 32 layer pass is billions of multiply
accumulates. Rust does not enable fast math, so the order of floating point
operations and the results are the same at any optimisation level. The
bit-identity gate passing under this profile is the check on that claim.

Rejected: the default opt-level 0 for tests.
Why: the real-model gates take far too long unoptimised. The cost is that the
compiler can fold a test's own loop to a constant. That is how
`time_call_measures_the_closure_not_an_empty_region` stopped guarding anything,
which decision 1 covers.

The rejected alternative was reconstructed afterwards and was not recorded at
the time.

### 10. Allocation counters are thread-local (2026-07-27, commit 9e2cad8)

Decided: the counting allocator in each gate that asserts "allocates nothing"
keeps its counter in a per-thread `Cell`, with a `const` initialiser and no
destructor so that touching it cannot allocate or recurse. This is used in
`cache_gate`, `sample_gate`, `generate_gate` and `latency_gate`.

Rejected: one process-wide counter.
Why: cargo runs tests in parallel, so a global counter also counts allocations
made by other tests on their own threads. A global version reported an
allocation for a sampler that makes none, and only on some schedules, so the
gate's result depended on timing and not on the code.

## 2026-11-28, approved after the second audit report

### 11. Miri

Decided: every crate that contains unsafe (`stride-kernels` and `stride-gguf`)
runs its tests under Miri as a gate step, on its own pinned nightly beside a
pinned stable toolchain. A test that cannot run under Miri is skipped with
`#[cfg_attr(miri, ignore)]` and a comment saying why.

Rejected: relying on `SAFETY` comments and the unsafe count alone.
Why: a comment states an argument, and Miri checks it.

### 12. cargo audit

Decided: every warning blocks, including unmaintained, unsound and yanked.
Nothing is allowlisted or ignored.

Rejected: blocking only on critical and high advisories.
Why: an unscored or informational advisory is not a low one.

### 13. Minimal fixes and pattern hunting

Decided: each finding is closed by the smallest change that closes it. A fix
that adds an option, layer or abstraction is itself a finding. Before a fix
closes, the source is scanned for every other instance of the same defect
shape, and the scan result is reported even when it finds nothing.

Rejected: patching the site where the defect surfaced.
Why: a pattern fixed at one site stays alive at its siblings.

### 14. Model tiers

Decided: the UI offers three tiers (Presto, Andante, Largo), each backed by a
real q4_0 GGUF model of the Llama-class architecture the engine supports. One
exists today, Llama 3 8B Instruct. The other two are chosen after the
clean-machine measurement.

Rejected: a single model in the UI.
Why: product decision.

### 15. Exact f32 activations (option B)

Decided: stride keeps exact f32 activations in every q4_0 matmul and does not
quantise them to q8_0 the way llama.cpp does (`vec_dot_type = GGML_TYPE_Q8_0`).
Matmul tolerances are derived from the reference's q8_0 error instead. Detail
lives at SPEC-FORWARD.md:242 and :615.

Rejected: option A, matching llama.cpp by quantising activations, which would
require a q8_0 path in `simd.rs`. Also rejected: option C, an f16 reference
model, which compares against different weights.
Why: `simd.rs` carries the only hard bit-identity gate in the project, and
opening it to fix a tolerance mismatch costs more than it buys.

### 16. Item 8 dispositions

Decided:

- The five items with no caller anywhere (`Decoder::cache_mut`,
  `Generator::latency_mut`, `Gguf::tensor_names`, `Value::as_f64`,
  `Value::as_bool`) are deleted.
- Each accessor called only by tests is deleted where its test can be rewritten
  through the real API. Any that cannot gets its reason written here when that
  round is done.
- The uncached reference chain (`Model::forward`, `Layer::forward`,
  `Attention::forward`, `Attention::probabilities`, `FeedForward::forward`,
  `Rope::apply`, `ModelTrace`, `LayerTrace`) stays. The cache equivalence gate
  needs it as the reference the cached path is proven equal to.
- The server cluster and `Latency::summary` are not deleted. SPEC-SERVE.md
  promises a `stride serve` command with `--host` and `--auth-token`, and
  latency reporting, and none of it is wired. Wiring them is P1.

Rejected: deleting the server cluster and the latency summary as dead code.
Why: they are unwired and still wanted. The spec decision that needs them
stands.

## 2026-11-29, serve command and latency report

Approved for P1 together with the latency reporting gap (entry 1).

### 17. The serve command name

Decided: the server starts with `stride serve --model <path>`, a second
subcommand of the existing binary, the same pattern as `stride run`.

Rejected: a separate `stride-serve` binary.
Why: it would be a second executable with its own argument parser to keep in
step with the first, and `cargo` already builds and locates the one binary for
the tests.

### 18. The serve port

Decided: `--port` defaults to 8080. `--host` defaults to 127.0.0.1 and takes an
IP address only. A non-loopback host without `--auth-token` is a named startup
error. An empty `--auth-token` is a value error. The server binds before it
loads the model and prints no banner. Each subcommand accepts only its own
flags.

Rejected: a required `--port` with no default.
Why: loopback with a fixed default port is a safe start with no flag, and the
bind policy already stops an exposed one. A required port adds a flag to every
invocation and protects nothing the policy does not.

Rejected: loading the model before binding.
Why: a policy error or a busy port would then surface only after the multi
second model load, and the refusal tests would need the model file.

### 19. The latency surface

Decided: latency is reported by `stride run` only, after generation, on stderr,
as one `latency prefill_ns=` line and one `latency decode` line carrying count,
min, median, p95, p99, max and spread, all in nanoseconds. With no decode
samples the line is `latency decode count=0` and the exit status is zero. stdout
stays the generated text alone. The HTTP path reports nothing.

Rejected: reporting on stdout.
Why: it breaks the CLI versus HTTP byte-equality gate, which compares the two
outputs as like with like.

Rejected: a non-standard latency field in the HTTP response.
Why: the OpenAI response schema has no such field, and an extra one is a layer
nobody asked for.
