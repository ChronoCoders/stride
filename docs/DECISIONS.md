# Decisions

Technical and spec decisions made after the specs were locked. One entry per
decision: what was decided, the alternative that was rejected, and why.

## 2026-11-28, post-audit

### 1. Fix order

Decided: the two broken tests are fixed first, because every later fix relies
on the gate. Then H1, H2, H3, H4, M1 to M7, then the Low findings. Each finding
gets its own round.

The two tests:

- `time_call_measures_the_closure_not_an_empty_region` guards nothing. Under
  `[profile.test] opt-level = 2` the loop is constant-folded, and `black_box`
  wraps only the result.
- `http_output_equals_cli_output_byte_for_byte` silently depends on
  `target/debug/stride` having been built, which `cargo test --workspace` does
  not do.

Rejected: fixing findings by severity alone, starting with H1.
Why: a gate that is red for the wrong reasons, or green for the wrong reasons,
cannot confirm any later fix.

### 2. Gate script, no hooks

Decided: one tracked gate script, run by hand. No git hooks and no CI.

Rejected: tracked hooks through `core.hooksPath`, and a CI workflow.
Why: the project pushes manually and tests locally. The gate script is the one
place every check lives.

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

Decided: `#![forbid(unsafe_code)]` at the root of every crate that has no
unsafe. `stride-kernels` and `stride-gguf` contain unsafe and cannot use
`forbid`, because `forbid` cannot be overridden per site. They take
`#![deny(unsafe_code)]`, with `#[allow(unsafe_code)]` and a `SAFETY` comment at
each real site. This is a reported exception, not the default.

Rejected: `#![deny(unsafe_code)]` in every crate, which is what the audit report
proposed.
Why: `forbid` is the stronger setting where it can be used, and it stays
all-or-nothing only for the two crates that genuinely need unsafe.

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
