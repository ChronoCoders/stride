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
