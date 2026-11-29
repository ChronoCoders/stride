# stride latency instrumentation and HTTP layer

Two units, committed separately: what the engine costs per token, and how to
reach it over a socket.

## Unit 1: latency instrumentation

### What is measured, and where the boundaries sit

Two regimes, recorded separately and never averaged together:

- **Prefill**: one figure, the whole prompt. It scales with prompt length and
  happens once.
- **Decode**: one figure per generated token.

Averaging them hides both. A 40-token prefill and a 1-token decode differ by
more than an order of magnitude in work done, and a mean over the pair
describes neither.

**The timer wraps the model work and nothing else.** For decode that is exactly
one `Generator::step`: sampling, the forward pass through 32 layers, and the
logit projection. It does **not** include:

- detokenisation
- JSON serialisation
- socket writes
- anything the caller does with the token afterwards

This boundary is the whole point. If serialisation or socket writes fall inside
it, the HTTP path reports worse per-token latency than the CLI for identical
model work, and the number stops describing the engine and starts describing
the transport. The gate proves the boundary by inserting a known delay outside
the timed region and asserting the recorded figure does not move, **paired with
a control that puts the same delay inside the region and asserts it does** so
that the first assertion is not vacuous.

### Reported statistics

Absolutes only, in nanoseconds. **Nothing is divided.** No tokens per second,
no throughput, no ratio of any kind. A rate invites comparison against numbers
measured on other hardware, and this project does not publish those.

Reported: `count`, `min`, `median`, `p95`, `p99`, `max`, and `spread`, defined
as `p99 - median` in nanoseconds. The spread is reported because a tail that
sits far above the median is the interesting failure, and a median alone hides
it.

**Percentile selection is nearest-rank**, stated because off-by-one here is
silent. With `n` samples sorted ascending and percentile `p`:

```
rank  = ceil(p / 100 * n)        clamped to [1, n]
index = rank - 1
```

So `p99` of 100 samples is index 98, and `p99` of 3 samples is index 2, the
maximum. With `n == 1` every percentile is that one sample. Linear
interpolation is not used: it invents values that were never observed, and at
these sample counts it would mostly interpolate between two adjacent
measurements for no gain.

### Where latency is reported

Latency is reported by `stride run` only, after generation, on stderr. stdout
stays the generated text alone, so the CLI versus HTTP byte-equality gate keeps
comparing like with like. Prefill and decode are reported separately, as two
lines of `key=value` pairs, all in nanoseconds:

```
latency prefill_ns=<n>
latency decode count=<n> min_ns=<n> median_ns=<n> p95_ns=<n> p99_ns=<n> max_ns=<n> spread_ns=<n>
```

When the model ends the sequence before any decode sample exists, the second
line is `latency decode count=0` and the exit status is still zero. The
generation succeeded, and an empty decode regime is a fact about the run, not a
failure.

The HTTP path does not report latency. The OpenAI response schema has no field
for it, and a non-standard field would be a layer nobody asked for.

### No allocation

Every buffer is reserved when the recorder is constructed: the per-token sample
vector at the caller's capacity, and the scratch vector `summary` sorts into.
Recording a sample is a bounds check and a push into reserved space.

`summary` sorts, and sorts in place into the reserved scratch, so it allocates
nothing either. It runs once after generation and is outside the decode loop
regardless, but making it allocation-free costs one field and removes the need
to argue about where the loop ends.

Recording past capacity is a named error, never a silent drop and never a
reallocation.

### The instrument is verified before it is trusted

As SPEC.md requires. Two controls, both required:

- **The timer measures the region it claims.** A test sleeps a known duration
  inside the timed region and asserts the recorded figure reflects it. Without
  this the recorder could be timing nothing and every figure would be a
  plausible small number.
- **The recorder can fire.** A test asserts that samples actually arrive and are
  non-zero, so a summary of an empty or all-zero recorder cannot be mistaken
  for a fast engine.

### Numbers from this box are not results

SPEC.md already says it and it binds here. The development box is WSL2 on a
two-core i7-6500U. Figures from it are **ratios and sanity checks only**. No
`BENCHMARKS.md` is produced here, no absolute figure from it is quoted as a
result, and any report states the load average at the time of the run so a
figure taken on a busy machine is identifiable as such.

Never report a figure from a backgrounded or unwaited run.

## Unit 2: the HTTP layer

### Dependencies

Zero third-party runtime dependencies, so the socket handling, the HTTP/1.1
parsing, and the JSON parsing and serialisation are written here.

This is viable at this scope and the case is worth stating rather than
assuming. What is actually needed is: `TcpListener` and `TcpStream` from std;
a request-line and header parser for a fixed set of headers; a body reader
bounded by `Content-Length`; a JSON parser for one request schema; and a JSON
writer for two response shapes. The parts of HTTP that are genuinely hard are
not in scope here: no TLS, no HTTP/2, no chunked *request* bodies, no
keep-alive pipelining, no multipart, no compression. A request using any of
those is rejected by name rather than half-handled.

### Concurrency

**One request at a time.** The accept loop handles a connection to completion
before accepting the next. There is no thread pool and no async runtime.

Said plainly because the alternative is implying a concurrency that does not
exist. The engine holds one `Generator` with one KV cache reserved up front;
serving two generations at once would need two caches or a scheduler, and
neither is in this unit. A second client connecting while a generation is in
flight waits in the listener backlog.

### The serve command

The server is started by `stride serve --model <path>`, the same pattern as
`stride run`. There is no separate server binary.

| flag | meaning | default |
|---|---|---|
| `--model <path>` | the GGUF file to serve | required |
| `--port <u16>` | TCP port | 8080 |
| `--host <ip>` | address to bind, an IP address only | 127.0.0.1 |
| `--auth-token <text>` | bearer token every request must carry | none |

Each subcommand takes only its own flags. `--port` on `stride run`, or
`--prompt` and the sampling flags on `stride serve`, are an unknown flag and a
non-zero exit, never an ignored argument. `--host localhost` or any other name
is a value error, because the bind policy below is decided on an address.
`--auth-token ""` is a value error: an empty token would start a server that
rejects every request.

The server binds before it loads the model, so a bind policy error or a busy
port is reported at once and not after the model has loaded. It prints no
banner. A client that connects while the model loads waits in the listener
backlog.

### Bind and auth policy

**Default bind is `127.0.0.1`.** Loopback only.

Binding anywhere else requires an explicit `--host` flag, **and** when the host
is not a loopback address an `--auth-token` is required. Starting without one
is a named startup error, not a warning.

An open port that serves text generation to anyone who finds it is not a
default. The model will answer whatever it is asked, the box has finite memory,
and a generation request is expensive; none of that is a reasonable thing to
expose implicitly.

When auth is enabled, every request must carry `Authorization: Bearer <token>`.
A missing header, a malformed header, and a wrong token are all `401`. The
comparison is over the full token.

The gate must show that a **correct** token is accepted, not only that wrong
ones are rejected. A server that rejected everything would pass a
rejection-only test while being entirely broken.

### Schema

`POST /v1/chat/completions`, the OpenAI chat completions shape, because clients
that speak it already exist and inventing a protocol buys nothing.

Request fields consumed: `messages` (required, non-empty), `stream`,
`temperature`, `top_p`, `top_k`, `max_tokens`, `seed`. `model` is accepted and
ignored: this process serves exactly the one model it was started with, and
pretending to route would be a lie. Unknown fields are ignored, which is what
OpenAI clients expect; unknown *paths* and wrong methods are not.

A prompt plus `max_tokens` over the model context length, or a sum that
overflows, is a 400 decided before any response head, so a stream never sends a
200 and then an error.

**Messages become a prompt by concatenation, with no chat template applied.**
The contents of each message are joined with a single newline, in order, and
roles are not templated into the text.

This follows SPEC-GENERATE.md's decision to pass prompts raw, and it is what
makes the CLI-versus-HTTP equality gate meaningful: a single user message
whose content is `X` produces exactly the token sequence that
`stride run --prompt X` produces. Applying a chat template on the HTTP path
only would make the two paths disagree by construction, and the gate would be
comparing two different requests.

An OpenAI client will therefore get completion behaviour rather than chat
behaviour. That is a deliberate consequence of the raw-prompt decision, stated
here so it is not discovered later as a surprise.

### Streaming

`"stream": true` responds with `Content-Type: text/event-stream`, one SSE event
per token:

```
data: {"id":...,"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}

```

terminated by a final chunk carrying `finish_reason` and then:

```
data: [DONE]

```

**Streamed content concatenated must equal the non-streamed content byte for
byte** for the same request. Two code paths producing the same bytes is the
only thing that makes streaming trustworthy; a chunk boundary that drops a byte
is otherwise invisible in a long response.

Only complete UTF-8 reaches a chunk, because the detokeniser holds partial
characters back. A chunk is never a partial character.

### Errors

Named, with a correct status, never a panic and never a silent default:

| condition | status |
|---|---|
| unknown path | 404 |
| method other than POST on the completions path | 405 |
| body larger than the configured limit | 413 |
| malformed JSON, or a required field missing or of the wrong type | 400 |
| `messages` empty | 400 |
| auth enabled and the token is missing, malformed or wrong | 401 |
| generation failed | 500 |

The body is a JSON object with an `error` object carrying `message` and
`type`. A malformed request never falls back to a default prompt or default
settings: a request that cannot be understood is refused, because serving a
plausible answer to a request nobody made is worse than an error.

### What the CLI-versus-HTTP equality gate guarantees

For the same prompt, seed, temperature, top-k, top-p and token limit, the HTTP
response content and the CLI stdout content are **byte for byte identical**.

Both paths drive the same `Generator` with the same configuration, so any
difference means one of them is wrong: a different prompt construction, a
different sampler configuration, a dropped or duplicated chunk, or an encoding
difference. There is no tolerance and nothing to attribute to rounding, because
both sides run identical arithmetic in the same process on the same weights.

### State after an aborted request

A client that disconnects mid-stream must not leave the generator or the KV
cache in a state that corrupts the next request.

The cache is cleared and the generator rebuilt per request, so an abort cannot
carry state forward. The gate proves it rather than asserting it: it aborts a
stream mid-flight, then issues a known request and checks the output equals the
same request's output on a fresh server. An abort that corrupted the cache
would produce fluent, different text, which no smoke test would catch.

## Negative assertions, checked

SPEC-GENERATE.md's rule applies here and every negative assertion in both units
is checked against it: *an assertion that a value never appears proves nothing
unless the test establishes it could have appeared.*

| negative assertion | what makes it non-vacuous |
|---|---|
| recording path allocates nothing | a control allocation the counter does observe |
| timer excludes serialisation and socket writes | a paired control placing the same delay inside the region, which the timer does record |
| auth rejects missing and wrong tokens | a correct token accepted in the same test |
| an aborted request does not corrupt the next | the next request compared against known-correct output, not merely checked for being non-empty |
| streaming drops no bytes | compared against the non-streamed body, not merely checked for being valid JSON |

## Mutation set

Both units. Harness sanity-checked against known CAUGHT / SURVIVED / BUILDFAIL
first, sources pristine before the baseline, digest compared before and after,
pristine tree confirmed on restore, any BUILDFAIL re-run in a compiling form,
survivors justified by demonstration, equivalents recorded here.

- timer started after the region it measures
- timer stopped before the region ends
- percentile selection off by one
- prefill counted as decode
- streaming chunk boundary dropping a byte
- auth check inverted
- auth check skipped when the flag is off
- bind address ignored

### Campaign findings

**"Timer started after the region it measures" survives, and it is not an
equivalent mutant.** It excludes the sampling cost from every recorded figure,
so the measurement genuinely changes. What it is, is unresolvable on this box,
and that is a measurement rather than an opinion:

| quantity | measured |
|---|---|
| greedy sampling, 128256-wide argmax | 249,000 ns |
| temperature with top-k and top-p, including the 128256 sort | 1,562,800 ns |
| decode step median, load average 0.40 | 6,315,363,065 ns |
| decode step median, load average 1.58 | 4,032,131,537 ns |

The omission is at most **0.039%** of a step. The run-to-run variance between
those two decode medians is **57%**. The signal is roughly 1450 times smaller
than the noise, so no timing bound this box can hold will separate them.

`the_sampling_cost_the_timer_could_omit_is_below_this_box_s_noise_floor`
measures this rather than asserting it, and guards the claim: it fails if
sampling ever exceeds one percent of a step, at which point the mutant becomes
catchable and this note must be revisited. Catching it would need either a
machine whose variance is under a tenth of a percent, or a seam in the library
that exists only for the test, and neither is worth having.

Note the two decode medians above are also the plainest available statement of
why no figure from this box is a result: the same code, the same prompt, 57%
apart on load alone.

**Everything else in the unit 1 list is caught.** Three of the eight initially
survived because the gate tested `Latency` against a synthetic region and never
drove a `Generator`, so the timer boundaries themselves were untested. Adding
model-backed boundary tests killed two of the three. That gap is the same shape
as the vacuous EOS assertion in SPEC-GENERATE.md: a test that appears to cover
a property while never touching the code that implements it.

### Mutation record for the parser and reader tests

`stride-serve/tests/json.rs` and `stride-serve/tests/http.rs` were run against
136 mutants of `json.rs` and `http.rs`, one per rejection branch and per
accepted-input branch. 133 are caught. Three survive and are equivalent, each
shown by demonstration:

- The exponent digit requirement in the number reader. A text ending in `e`,
  `E`, `e+` or `e-` is refused by `f64::from_str` as well, which was checked on
  seven such texts, and the error carries the same offset.
- The `ok_or` on the method in the request line reader. `str::split` always
  yields a first item, so the branch cannot be reached.
- The `ok_or` on the target. Without it the target becomes the empty string,
  and the next check refuses that with the same error.

All three are redundant guards in the source and stay in place.

## Constraints

- Zero third-party runtime dependencies.
- `simd.rs`, `attention.rs` and the scalar reference are not modified.
- No allocation in the decode loop or the recording path.
- Zero warnings under `-D warnings`, `clippy --all-targets` included.
- No `unwrap` or `expect` outside tests. No `println!` in library code; the CLI
  and server binaries are the only places output is written.
- `unsafe` only where genuinely required, with a SAFETY comment on every block,
  counted into the printed total.
- No build-order comments in the source.
