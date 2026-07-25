# stride tokenizer

Turns text into Llama 3 token ids and back. The whole unit exists for one
property: **byte-exact agreement with the reference Llama 3 tokenizer on real
text.** A tokenizer that is close is a broken tokenizer; a single wrong split
silently corrupts every downstream token, so "mostly right" is a failure, not a
partial success.

New crate `stride-tokenizer`, library namespace `stride_tokenizer`, depending on
`stride-gguf`. The GGUF is the single source of the vocabulary; no external
`tokenizer.json` or tiktoken file is read at runtime.

## Source of truth: GGUF metadata

Loaded from the keys `stride-gguf` already parses. Confirmed present in the
target file (`Meta-Llama-3-8B-Instruct-Q4_0.gguf`):

| key | type | meaning |
|---|---|---|
| `tokenizer.ggml.model` | string | `gpt2` (byte-level BPE); reject other values |
| `tokenizer.ggml.pre` | string | `llama-bpe` (the pre-tokenizer identity); reject other values |
| `tokenizer.ggml.tokens` | string[128256] | the vocabulary; token id is the array index |
| `tokenizer.ggml.token_type` | i32[128256] | per-token type; 1 normal, 2 unknown, 3 control, 4 user-defined, 6 byte |
| `tokenizer.ggml.merges` | string[280147] | merge rules, `"A B"` space-separated; merge rank is the array index |
| `tokenizer.ggml.bos_token_id` | u32 | 128000 (`<|begin_of_text|>`) |
| `tokenizer.ggml.eos_token_id` | u32 | 128009 (`<|eot_id|>`, the Instruct end token) |

There is no separate special-token id array in this file. The special tokens
occupy ids 128000..128256 and are identified as the entries whose
`token_type` is control (3) or user-defined (4); their surface strings are the
`tokens` entries themselves (`<|begin_of_text|>`, `<|end_of_text|>`,
`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`, and the reserved
specials). BOS and EOS ids come from the two id keys above.

To reach the array metadata, `stride-gguf` gains a typed metadata accessor for
string arrays and i32 arrays (it currently parses tensors and scalar keys). That
accessor is part of this unit's work and stays in `stride-gguf`, since it is
metadata parsing, not tokenization.

## Encoding

Two stages, both pinned here because both are places Llama 3 diverges from a
naive BPE.

### Stage 1: pre-tokenization

**Regex split, exact pattern, from Meta's `llama3/tokenizer.py` `pat_str`** (the
same pattern llama.cpp registers for the `llama-bpe` / `llama3` pre-tokenizer):

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

This is not a paraphrase; it is the pattern verbatim. Its consequential parts:

- `(?i:'s|'t|'re|'ve|'m|'ll|'d)` splits contractions case-insensitively, as
  their own pieces.
- `\p{N}{1,3}` groups digits in runs of at most three, so a longer digit run is
  split into three-digit pieces. `\p{L}` and `\p{N}` are the Unicode Letter and
  Number general categories, exactly, not an approximation such as
  `char::is_alphabetic` (which also admits `Nl` and `Other_Alphabetic`).
- ` ?[^\s\p{L}\p{N}]+[\r\n]*` attaches a single leading space to a punctuation
  run.
- `\s+(?!\S)|\s+` splits trailing whitespace (whitespace not followed by a
  non-space) separately from interior whitespace. The negative lookahead is
  semantically required; it is why a leading or trailing space tokenizes
  differently from an interior one.

Each matched piece is then **byte-level mapped**: the piece's raw UTF-8 bytes
are each replaced by the GPT-2 `bytes_to_unicode` character. That map sends the
printable-ASCII and high-Latin bytes to themselves and the remaining bytes
(`0x00..=0x20`, `0x7F..=0xA0`, `0xAD`) to code points `0x100 + n`, so a space
(`0x20`) becomes `Ġ` and a newline becomes `Ċ`. Merges and vocabulary are
expressed in this mapped alphabet, which is why the mapping happens before
lookup.

### Stage 2: BPE merge, with `ignore_merges`

Llama 3 Instruct's BPE model sets `ignore_merges: true` (verified in the
model's `tokenizer.json`; it is also tiktoken's native behaviour). It changes
the merge step and must be honoured:

- For a byte-level-mapped pre-token piece, **first look up the whole piece as a
  single token.** If it is in the vocabulary, emit that one id and do no
  merging at all.
- Only a piece that is not itself a vocabulary token is merged: begin with its
  sequence of single mapped-byte characters (each of which is a vocabulary
  token), repeatedly merge the adjacent pair with the lowest merge rank (lowest
  array index in `merges`) until no adjacent pair has a rank, then map the
  resulting symbols to ids.

Skipping the whole-piece check is a real divergence: a piece that is directly
in the vocab can merge, from its bytes, into a different and wrong split.

### Special tokens

Before regex splitting, the input is scanned for the surface strings of the
control/user-defined special tokens. A matched special string is emitted as its
single id atomically; the text between special tokens is pre-tokenized and
merged as above. This is how the chat-format markers (`<|start_header_id|>`,
`<|eot_id|>`, ...) become single ids rather than being byte-encoded. BOS is not
inserted by the text; the encoder prepends `bos_token_id` only when asked.

## Decoding

Token ids to text: map each id to its `tokens` string, concatenate the mapped
characters, invert the byte-level map to recover raw bytes, and interpret as
UTF-8. Llama 3 applies no normalization, so decoding is lossless and
`decode(encode(text)) == text` byte for byte. A special-token id decodes to its
surface string.

## Errors

Named, never a guessed fallback:

- a required `tokenizer.ggml.*` key is missing, or `model`/`pre` is not the
  expected value
- `tokens`, `token_type`, and `merges` disagree in length or are malformed
- a merge rule is not exactly two space-separated symbols
- during encode, a merged symbol is not in the vocabulary (a malformed vocab
  that does not cover all single mapped bytes)
- during decode, an id is out of range

## Dependencies and the regex

Zero third-party runtime dependencies is the target, but Rust std has **no
regex engine at all**, so the pattern above cannot be run by "std regex
facilities." Two facts make a crate the wrong reflex anyway:

- The `regex` crate is a non-backtracking engine and does not support the
  `(?!\S)` lookahead the pattern needs.
- Exact `\p{L}` / `\p{N}` matching needs Unicode General_Category data, which
  std does not expose (`char::is_alphabetic` / `is_numeric` are close but not
  equal, and "close" is the failure mode this unit exists to prevent).

The intended resolution, matching how llama.cpp does it, is a hand-written
scanner that implements the pattern's alternations and the lookahead directly,
classifying characters with embedded Unicode General_Category ranges for `L`
and `N` generated from the Unicode Character Database. That is zero runtime
dependencies at the cost of a generated table. **This choice is surfaced for
approval before implementation, per the repo rule on dependencies**; the
alternative is a backtracking-regex crate such as `fancy-regex`.

No `unsafe` is expected anywhere in this crate; the printed unsafe count is
unchanged.

## The gate test

The reason the unit exists. It is only meaningful against **reference pairs
produced by the real Llama 3 tokenizer**, never against this encoder's own
output, which would be vacuous.

**Ground truth sourcing (blocking, surfaced for approval):** no reference
tokenizer is installed here (`transformers`, `tokenizers`, `tiktoken`,
`sentencepiece` all absent; no llama.cpp). Network is available and an ungated
Llama 3 `tokenizer.json` is reachable. The intended plan is to generate the
`(text, ids)` pairs once, offline, with the HuggingFace `tokenizers` library
loading that ungated `tokenizer.json`, and freeze them as static data in the
test. The pairs are then independent of this crate. This also cross-checks that
the GGUF-derived vocabulary and the HuggingFace vocabulary agree on ids, since
this encoder loads from the GGUF and the reference ids come from
`tokenizer.json`.

The corpus covers: plain ASCII; leading, interior, and trailing spaces;
newlines; digit runs including one longer than three (the `\p{N}{1,3}` case);
punctuation runs; every contraction (`'s 't 're 've 'm 'll 'd`); mixed and
non-Latin scripts; emoji; and the special tokens (BOS/EOS and the chat-format
markers). It explicitly includes the known-hard cases: a digit run longer than
three, a word where `ignore_merges` changes the split, and text with a leading
space.

Assertions:

- the encoder reproduces each reference id vector by **exact equality**, not
  length and not a prefix
- `decode(encode(text)) == text` byte for byte over the whole corpus

## Pass / fail

Pass requires the gate test passing against the real reference pairs, every
named error produced for its malformed input, and the standing constraints:
clean `cargo build`, `cargo test`, and `clippy --all-targets` under
`-D warnings`; no `unwrap`/`expect` outside tests; no `println!` in library
code. Mutation testing covers the merge-rank comparison, the regex split, the
byte-level map, and the special-token handling, harness sanity-checked first,
survivors justified structurally.

### Known item: the `alt6` mutation is caught as a hang

Mutating the `\s+(?!\S)` lookahead from `nw > 1` to `nw > 0` is detected, but
by timeout rather than by an assertion. With that mutation a lone space before
a non-letter produces a zero-length range and advances the cursor by zero, so
`split` never terminates and the test harness hangs instead of failing.

A timeout is a legitimate detection: the mutant does not survive. It is a
weaker signal than an assertion, though, for reasons worth naming. A hang gives
no message pointing at the defect, it costs the full timeout instead of
milliseconds, and it is indistinguishable from an unrelated stall on a loaded
machine. It also depends on the runner having a timeout at all.

A future revision should assert cursor advancement directly, so the loop
proves it makes progress rather than demonstrating it by finishing. The natural
form is a check that each iteration moves `pos` forward, which converts the
hang into a named failure at the point of the defect.

No code change accompanies this note.
