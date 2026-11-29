# Decisions

Technical and spec decisions made after the specs were locked. One entry per
decision: what was decided, the alternative that was rejected, and why.

## 2026-11-28, post-audit

### 1. Fix order

Order: the two broken tests first. Then P1 together with the latency reporting
gap. Then H1, H2, then this finding: `serve_checks_the_token_when_one_is_set` failed
once with a connection reset under load; find the cause and fix it. Then H3, H4,
then M1 to M7. Then one pattern-wide finding: integer parsing of untrusted wire
input accepts a leading `+`, which neither grammar allows. `stride-serve/src/json.rs:246` reads the escape `\u+041` as `A`, and
`stride-serve/src/http.rs:102` reads `Content-Length: +5` as 5. The round covers
every `from_str_radix` and `.parse` site on untrusted input. Those are the two
above and `json.rs:376`, which parses a number only after the JSON number
grammar has been scanned and so needs a test and no change. This finding
absorbs the Low finding about `Content-Length` accepting `+5`. Then the findings
of the second audit report: N1 to N5, L1 to L5, S1 to S6, P2, and the stale SPEC-TOKENIZER.md
ground-truth text. Then the weak timing bounds at
`stride-bench/tests/gemv.rs:258`, `stride-bench/src/stream.rs:85` and `:103`,
which only assert `as_nanos() > 0`. On a faster machine these do not fail under
the timer mutants that fail them on the development box, so they guard nothing
portably. Then the remaining Low findings, which include
two recorded here and not fixed now: the `stride-bench` printed labels (min,
median, p99) have no test, and the `SPEC.md` opening is stale because it says
bandwidth probe and inference out of scope. Each finding in its own round.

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
the gate script. No CI. The full suite runs with --test-threads=1 so only one
process holds the model at a time; a parallel run of the model tests takes most
of a 16 GB machine's memory.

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

Superseded by entry 28.

Decided: the UI offers three tiers (Presto, Andante, Largo), each backed by a
real q4_0 GGUF model of the Llama-class architecture the engine supports. One
exists today, Llama 3 8B Instruct. The models for the other two are decided in
entry 26.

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

- The four items with no caller anywhere (`Decoder::cache_mut`,
  `Gguf::tensor_names`, `Value::as_f64`, `Value::as_bool`) are deleted.
  `Generator::latency_mut` is kept: since 0e1a519 the latency report in
  `stride-cli/src/main.rs` calls it, because `Latency::summary` sorts in place
  into reserved scratch and so needs `&mut`.
- Each accessor called only by tests is deleted where its test can be rewritten
  through the real API. Any that cannot gets its reason written here when that
  round is done.
- The uncached reference chain (`Model::forward`, `Layer::forward`,
  `Attention::forward`, `Attention::probabilities`, `FeedForward::forward`,
  `Rope::apply`, `ModelTrace`, `LayerTrace`) stays. The cache equivalence gate
  needs it as the reference the cached path is proven equal to.
- The server cluster and `Latency::summary` are not deleted. SPEC-SERVE.md
  promises a `stride serve` command with `--host` and `--auth-token`, and
  latency reporting, and none of it is wired. Wiring them is P1. (Wired later
  in c22681d and 0e1a519.)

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

Decided: `--port` defaults to 8080.

Rejected: a required `--port` with no default.
Why: loopback with a fixed default port is a safe start with no flag, and the
bind policy already stops an exposed one. A required port adds a flag to every
invocation and protects nothing the policy does not.

### 19. The serve host

Decided: `--host` defaults to 127.0.0.1 and takes an IP address only. A
non-loopback host without `--auth-token` is a named startup error.

Rejected: a default that binds every interface.
Why: an open port that serves text generation to anyone who finds it is not a
default (SPEC-SERVE.md, bind and auth policy).

Rejected: accepting host names such as `localhost`.
Why: the bind policy is decided on an address, so a name would need a lookup
before the policy could run.

Recorded after the fact. Neither alternative was written down when this was
decided. Both reasons come from SPEC-SERVE.md.

### 20. An empty auth token

Decided: `--auth-token ""` is a value error at parse time.

Rejected: accepting it.
Why: an empty token would start a server that rejects every request, so it is
up and unusable.

Recorded after the fact. The alternative is from the report made before the
serve commit.

### 21. Bind before model load

Decided: the server binds before it loads the model.

Rejected: loading the model before binding.
Why: a policy error or a busy port would then surface only after the multi
second model load, and the refusal tests would need the model file.

### 22. No startup banner

Decided: `stride serve` prints nothing when it starts.

Rejected: a listening banner.
Why: none was asked for. Binding first makes a successful connect a sufficient
readiness check, which is what the tests poll. The cost is that the server is
silent during the model load.

Recorded after the fact. The alternative is inferred from the report made
before the serve commit, which said only that no banner would be printed.

### 23. Flags per subcommand

Decided: each subcommand accepts only its own flags. `--port` on `run`, or
`--prompt` and the sampling flags on `serve`, are an unknown flag and a non-zero
exit.

Rejected: shared parsing that accepts every flag and ignores the ones a
subcommand does not use.
Why: that is the silent drop the parser forbids. A dropped flag leaves the user
believing a setting took effect.

Recorded after the fact. The alternative is from the report made before the
serve commit.

### 24. The latency surface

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

## 2026-11-29, scalar fallback and model tiers

### 25. Scalar fallback without AVX2

Decided: when AVX2 is absent the engine runs the q4_0 GEMV on the scalar kernel
(`stride-forward/src/linear.rs:36`). `simd::gemv` itself still returns a named
`Unsupported` error and never dispatches to another kernel. The fallback path
gets a test that also runs on an AVX2 machine, in the N1 round.

Rejected: refusing to start without AVX2.
Why: the scalar kernel is the reference the vector kernel is bit-identical to,
so the output is the same. Refusing would stop a correct engine for speed alone.
Fail-closed covers authorization, integrity and security, not a slower correct
path.

### 26. Model tier path

Superseded by entry 28.

Decided: after the audit the engine gains Q4_1 support, the tied output
projection and `rope_freqs`, each as its own unit with its own oracle gate. The
three tiers then become Llama 3.2 1B Instruct, Llama 3.2 3B Instruct and Llama 3
8B Instruct. Each model goes through its own tokenizer and generation gate
against llama.cpp before the README claims it.

The facts behind this were checked against the real GGUF headers:

- Qwen2.5 has architecture `qwen2`, which `stride-gguf/src/reader.rs:428`
  refuses.
- Mistral 7B v0.3 and Llama 3.1 8B have no plain Q4_0 file on bartowski.
- Llama 3.2 1B and 3B Instruct Q4_0 have architecture `llama` and file type
  q4_0. They contain Q4_1 tensors and have no `output.weight`, because the
  output shares `token_embd`. They also carry a `rope_freqs.weight` tensor that
  the engine does not read.

Rejected: staying on one model.
Why: the tiers need three models.

Rejected: models of other architectures.
Why: Qwen2.5 is refused by the architecture check, and the Mistral 7B and
Llama 3.1 8B models have no plain Q4_0 file, so the only candidates that load
are the Llama 3.2 pair.

## 2026-11-29, coding-style adapters

### 27. Coding-style adapters

Superseded by entry 30.

Goal: teach the models the owner's coding style and rules: no unwrap outside
tests, the comments policy, naming and error messages.

Decided:

- Training happens outside stride, on a rented GPU the owner controls, with
  existing tools. No hosted fine-tuning service is used. The training data never
  leaves that machine.
- The data is the owner's own repositories, with the local tool instruction
  files and their directories and equivalents removed before training.
- Each adapter is merged into its base model's weights and converted to a q4_0
  GGUF, so stride runs it unchanged. stride gains no adapter loading.
- Each of the three tiers gets its own adapter, since an adapter is bound to the
  base model it was trained on.
- Each adapter is measured on a held-out set of the owner's code that was not
  used in training, comparing the model's output before and after. No claim that
  a model learned the style is made without that measurement.
- Order: after the audit and after the three model-tier engine units (entry 26).

Rejected: loading adapters at runtime in stride.
Why: one merged model per tier needs no switching, and runtime loading would be
a new layer nobody asked for.

Rejected: training inside stride.
Why: stride has no backward pass or optimizer, and an 8B model is not practical
to train on a CPU.

Style can be taught by a merged adapter with no engine change.

## 2026-11-29, one model and no desktop UI

### 28. One model

Superseded by entry 31.

Decided: stride stays on Meta-Llama-3-8B-Instruct Q4_0 only. This supersedes
entry 14 (model tiers) and entry 26 (model tier path). Both keep their text so
the history reads. The Q4_1, tied output projection and `rope_freqs` units are
therefore not built.

Rejected: three tiers (Presto, Andante, Largo) on Llama 3.2 1B, Llama 3.2 3B
and Llama 3 8B.
Why: with the scope of stride fixed as a correctness-proven engine rather than a
daily tool, three tiers cost three engine units and two validation rounds for
models nobody will use day to day.

### 29. No desktop UI for now

Decided: no Tauri shell and no chat interface. The HTTP endpoint already serves
any OpenAI-compatible client.

Rejected: building the Tauri chat UI now.
Why: a UI is only worth building if the clean-machine measurement shows latency
usable for chat. Revisit after that measurement, as a new decision.

## 2026-11-29, scope of stride and the model count

### 30. Scope of stride

Decided: stride is finished as a correctness-proven, dependency-free CPU
inference engine. The remaining work is the audit, then the clean-machine
latency measurement on bare metal, then the README final pass (a README exists since 4865d58). The coding-style adapter
plan (entry 27) moves with the coding agent and is superseded by this entry. It
keeps its text.

Rejected: making stride the base of the owner's coding agent.
Why: the coding agent is a separate GPU project.

### 31. Model count is decided after the measurement

Decided: the number of models is an open question. It is decided once, after
the clean-machine measurement, from the measured speed. Until then the engine
stays on Meta-Llama-3-8B-Instruct Q4_0 and no model-support unit is built. This
supersedes entry 28 (one model). Entries 14 and 26, which entry 28 already
superseded, keep their text.

Rejected: fixing the model count before the measurement.
Why: the count depends on the measured speed, and a model-support unit built
first could be wasted.

## 2026-11-29, H1 capacity check

### 32. Capacity check before the response head (H1)

Decided: `capacity_for` in `stride-generate` is the one place the rule lives. It
takes the prompt length, `max_tokens` and the model `context_length`. It returns
their sum, or `GenerateError::ExceedsContext` when the sum overflows `usize` or
is over the limit. A sum equal to the limit is accepted. Entry 4 stays the
decision. This entry records how it is applied.

- The check runs before the response head. The server tokenizes once, calls the
  function after parsing the request, and only then writes a head. A stream
  therefore never sends a 200 and then an error.
- The over-length case is a 400, with the same JSON error body as the other
  request errors. The CLI calls the function before `Generator::new`, so a
  rejected request allocates nothing, exits non-zero and writes nothing to
  stdout.
- The server's `+ 1` is removed. Prefill writes one position per prompt token
  and each step writes one position, so `prompt + max_tokens` is exact.
- `capacity_for` returns a `Capacity` type that `Generator::new` requires, so no
  caller can change the capacity after the check.

Rejected: checking inside `generate`, after the head.
Why: in streaming mode the 200 head is already on the wire by then, so the
client would get a success status followed by an error.
