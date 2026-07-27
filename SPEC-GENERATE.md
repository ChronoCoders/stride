# stride generation

Prompt in, text out. Composes the tokenizer, the GGUF reader, the forward pass,
the paged KV cache and sampling. **No new arithmetic.** Every number this
produces comes from a stage that already has its own oracle gate.

Out of scope: batching, multiple sequences, streaming servers, stop strings,
repetition penalties, and prompt caching across invocations.

## Order

**Prefill.** Encode the prompt, run every prompt token through the cached
decode path in position order, and keep the logits for the **last** position
only.

Prefill is token by token, not batched. That is a deliberate choice of
correctness over speed: the cached single-token path is already proven
bit-identical to the uncached whole-prompt pass by the step 5 gate, so reusing
it costs nothing in confidence, while a batched prefill would be a second
implementation of the same arithmetic needing its own equivalence proof. On a
2-core laptop this is the slow part of a run and it is accepted.

Logits are computed for the last prompt position only. Every earlier position's
logits are discarded by definition: nothing samples from them.

**Decode.** Repeat until EOS or the token limit:

1. Sample an id from the current logits.
2. If it is EOS, stop **without emitting it**.
3. Append it to the sequence and feed it back at the next absolute position.
4. Compute logits for that new position.
5. Emit whatever text is now complete.

## Position accounting

The cache position is the **absolute index in the sequence, prompt included**.

Prompt tokens occupy `0 .. prompt_len - 1`. The first generated token is at
position `prompt_len`, the second at `prompt_len + 1`, and so on. After
prefill the cache length is exactly `prompt_len`.

Taking the position as the count of generated tokens instead restarts the
rotary angles from zero and makes every generated token attend as though the
prompt were not there. The output stays fluent. This is the defining silent
failure of this unit, exactly as the page-relative position was for the cache,
and it is the same class of error one level up.

`position == cache.len()` holds at the moment each token is stepped, and that
invariant is asserted rather than assumed.

## Prompt boundary

The first generated token attends to the **whole** prompt: all `prompt_len`
positions, not `prompt_len - 1` and not `prompt_len + 1`.

An off-by-one here drops the last prompt token or reads one slot of poison, and
in the first case the text remains fluent because a language model conditioned
on all but the final word still produces plausible continuations. The gate
asserts the key count the first generated token sees, since no amount of
reading the output can establish it.

## Chat template

**The prompt is passed raw. No chat template is applied.**

The model is Llama 3 8B *Instruct* and the GGUF does carry a
`tokenizer.chat_template`, so this is a choice and not an oversight:

- This is a completion engine. The template is a formatting convention layered
  on top of completion, and applying it silently would mean the caller could
  not ask for raw completion at all.
- The template is a Jinja program. Rendering it needs a template engine, which
  means either a dependency, which is forbidden, or a hand-rolled subset that
  would be a fresh source of silent divergence for no gain at this step.
- The oracle comparison has to use the same form. `llama-completion -no-cnv`
  does raw completion, so raw is the form both sides can agree on without
  either simulating the other. See the oracle section below: the binary and
  that flag are both load bearing.

BOS **is** prepended, because `encode(text, add_bos = true)` is what the
tokenizer does and what llama.cpp does by default. So the sequence is
`[BOS] + tokens(prompt)` and nothing else.

Recorded because a mismatch here changes the output completely while every
individual component still looks correct.

## EOS

The EOS id comes from **GGUF metadata**, `tokenizer.ggml.eos_token_id`, read
through the tokenizer. It is never a literal.

For this file that value is **128009**, `<|eot_id|>`, and not the 128001
`<|end_of_text|>` that a hardcoded guess would most likely use. Both are
plausible, both are real Llama 3 special tokens, and a build that hardcoded the
wrong one would simply never stop, which reads as "the model is verbose"
rather than as a defect.

The EOS token is **not emitted as text**. Generation stops when it is sampled,
before its bytes reach the detokeniser. Emitting it would print a literal
`<|eot_id|>` at the end of every completion.

With a raw prompt and no chat framing the model may well run to the token limit
without emitting EOS. That is expected and is not a failure.

## Incremental detokenisation

Llama 3's vocabulary is byte-level BPE, so a single multi-byte UTF-8 character
can be split across two tokens. Decoding each token independently and printing
the result would emit broken bytes; decoding the whole sequence again on every
step would be quadratic and would re-emit text already printed.

The rule:

1. Append the new token's raw **bytes** to a pending buffer.
2. Interpret the buffer as UTF-8. Emit the longest valid prefix.
3. Keep the trailing bytes that are a genuinely *incomplete* sequence.
4. A trailing sequence that is *invalid* rather than incomplete is an error,
   not something to carry. `std::str::from_utf8` distinguishes the two:
   `error_len() == None` means incomplete and more bytes may complete it,
   `Some(n)` means the bytes cannot begin a valid character no matter what
   follows.
5. At the end of generation a non-empty pending buffer means the sequence
   stopped mid-character. That is reported, never silently dropped.

The pending buffer never exceeds three bytes, since four bytes are always
either a complete character or invalid.

**The gate requires that incremental output equals decoding the whole id
sequence at once, byte for byte.** That is the only check that catches a
dropped pending byte, which otherwise loses one character somewhere in a long
completion and looks like a typo.

## The oracle, and a second patch to llama.cpp

The oracle binary is **`llama-completion`**, not `llama-cli`. That distinction
cost two failed attempts and is recorded because the trees differ:

- **`llama-cli`** in this tree is a *chat front-end*, built from `tools/cli/`
  and linking `llama-server-impl`. It runs interactively, applies the Llama 3
  chat template, and does not link the file patched below. Used by mistake it
  produces a chat-formatted answer while looking like a completion, which is
  precisely the prompt-form mismatch this document warns about.
- **`llama-completion`** is the raw-completion tool, built from
  `tools/completion/completion.cpp`. This is the one to patch and the one to
  run.

It prints text, not token ids, so exact id-sequence equality needs one more
patch. It lives outside the stride repo, in the llama.cpp checkout, alongside
the `eval-callback` patch SPEC-FORWARD.md records.

Base: `github.com/ggml-org/llama.cpp` at commit
`555881ebc8b0fc0402b30e09258a32a7bfd13c52`, the same commit step 4 pinned.

**Edit**, file `tools/completion/completion.cpp`. Note the path: this tool was
`examples/main/main.cpp` in older trees and moved, so a reader following the
old path will not find it. At the sampling site, immediately after

```cpp
const llama_token id = common_sampler_sample(smpl, ctx, -1);
```

and before `common_sampler_accept`, insert:

```cpp
if (std::getenv("STRIDE_DUMP_IDS")) {
    fprintf(stderr, "STRIDE_ID %d\n", (int) id);
}
```

Behind an environment guard and writing to stderr, so an unset variable leaves
both the sampling and the normal stdout output byte-identical to the stock
build. Nothing about the model, the sampler or the graph is touched: this reads
a value that already exists and prints it.

Build:

```
cmake --build build --target llama-completion -j2
```

Run, greedy:

```
STRIDE_DUMP_IDS=1 ./build/bin/llama-completion \
  -m ~/models/Meta-Llama-3-8B-Instruct-Q4_0.gguf \
  -p "<the prompt>" -n <count> --temp 0 -no-cnv -t 2 --no-warmup
```

`--temp 0` is greedy, so no seed is involved and the run is deterministic.

**`-no-cnv` is load bearing, not incidental.** `llama-completion` defaults to
conversation mode and applies the chat template without it. Omitting it yields
`user\n\nThe capital of France isassistant\n\nParis!` rather than a
completion: a different prompt, a different answer, and nothing in the output
announcing that the form changed. Both failures seen while building this gate
were of exactly this kind, and neither was a defect in stride.

**Patch verification**, before any dump is trusted:

- with `STRIDE_DUMP_IDS` unset, no `STRIDE_ID` line appears and stdout matches
  the stock build
- with it set, exactly one `STRIDE_ID` line appears per generated token, and
  the count matches `-n`
- the ids decode, through llama.cpp's own tokenizer, to the text llama-cli
  printed

A dump taken from an unverified build of this patch is not evidence.

## The gate

- **Greedy matches llama.cpp**, exact id-sequence equality for a stated number
  of tokens, on the same prompt and the same model, against ids frozen from
  `llama-cli` under the flags recorded above. Not "looks like English".
- **Reproducibility**: same seed, prompt and settings give identical output
  across runs.
- **Zero allocation in the decode loop**, measured with the thread-local
  counting allocator, with a control proving the counter can fire. The counter
  is per thread because cargo runs tests in parallel and a global one measures
  the schedule rather than the code.
- **Incremental detokenisation equals whole-sequence decoding**, byte for byte.
- **The first generated token attends to the whole prompt.**

Prefill dominates the runtime, so the gate uses a short prompt and a small
token count. The number of tokens compared is stated in the reference rather
than left implicit.

## Mutation set

Harness sanity-checked against known CAUGHT / SURVIVED / BUILDFAIL first,
sources pristine before the baseline, digest compared before and after,
pristine tree confirmed on restore, any BUILDFAIL re-run in a compiling form,
every survivor justified by demonstration, and any equivalent mutant recorded
here with the property that makes it equivalent.

- position taken as the generated-token count
- prompt length off by one
- EOS compared against a hardcoded id
- EOS emitted as text
- incremental detokeniser dropping a pending byte
- last-position logits taken from the wrong row
- sampled token not appended before the next step
- cache not advanced on the generated token

### Findings from the campaign

**"Last-position logits from the wrong row" is unreachable by construction.**
The decoder holds exactly one row of `result_norm`, the row for the position it
just stepped, so there is no other row to take. It is recorded here rather than
dropped from the list, so a reader comparing the list against the campaign does
not conclude it was skipped.

**"EOS emitted as text" survived the first campaign, and that was a real gap,
not an equivalent mutant.** The greedy reference sequence contains no EOS, so
the assertion that EOS never appears in the emitted ids passed vacuously and
the whole EOS path went unexercised: removing the guard changed nothing
observable because the branch was never reached.

The fix is a test that reaches a genuine EOS, by wrapping the prompt in Llama
3's chat markers, which the tokenizer emits atomically. It asserts that EOS was
actually reached, so it cannot quietly go vacuous again, and that the position
does not advance on the EOS step, which is what distinguishes "returned without
being fed back" from "fed back and then not printed".

The general lesson, worth more than the specific fix: an assertion that a value
never appears proves nothing unless the test also establishes that the value
could have appeared.

## The CLI

A separate binary crate. The library does the work; the binary parses arguments
and writes output, and is the only place in the project that writes to stdout.

```
stride run --model <path> --prompt <text>
           [--seed <u64>] [--temperature <f32>]
           [--top-k <usize>] [--top-p <f32>] [--max-tokens <usize>]
```

Argument parsing is hand-rolled, because zero third-party runtime dependencies
applies here too. It is deliberately rigid: exact long-form flags, no
abbreviations, no clustering, no inferred subcommands. An unknown flag, a
missing value, or an unparsable number is a named error and a non-zero exit,
never a silently ignored argument. A flag that is quietly dropped would leave
the user believing a setting took effect when the run used a default, which is
the CLI equivalent of every silent failure this project is built to refuse.

Defaults: `--seed 0`, `--temperature 0` (greedy), `--top-k 0` (off),
`--top-p 1.0` (off), `--max-tokens 128`.

`--temperature 0` is the default because it is the reproducible one, and
because it is the setting the oracle gate pins.

## Constraints

- Zero third-party runtime dependencies, which is why argument parsing is
  written here.
- `simd.rs`, `attention.rs` and the scalar reference are not modified.
- No allocation in the decode loop.
- Zero warnings under `-D warnings`, `clippy --all-targets` included.
- No `unwrap` or `expect` outside tests. No `println!` in library code; the CLI
  binary is the only place output is written.
- `unsafe` only where genuinely required, with a SAFETY comment on every block,
  counted into the printed total. This unit is expected to need none.
- No build-order comments in the source.
