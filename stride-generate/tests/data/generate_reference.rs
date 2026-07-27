// Frozen from llama.cpp. Do not edit by hand.
//
// Oracle: patched llama-completion, see SPEC-GENERATE.md for the patch record.
// Base commit 555881ebc8b0fc0402b30e09258a32a7bfd13c52.
//
// Produced by:
//   STRIDE_DUMP_IDS=1 ./build/bin/llama-completion \
//     -m ~/models/Meta-Llama-3-8B-Instruct-Q4_0.gguf \
//     -p "The capital of France is" -n 16 --temp 0 -no-cnv -t 2 --no-warmup
//
// `-no-cnv` is load bearing: without it llama-completion applies the Llama 3
// chat template and answers "Paris!" in chat form instead of completing.
// `llama-cli` is a different binary in this tree and is NOT the oracle.

/// Passed raw, no chat template. BOS is prepended by the tokenizer.
pub const PROMPT: &str = "The capital of France is";

/// Greedy, temperature 0, so no seed is involved.
pub const GREEDY_IDS: &[u32] = &[
    12366, 11, 902, 374, 7559, 304, 279, 10411, 85181, 961, 315, 279, 3224, 13, 12366, 374,
];

/// What those ids detokenise to, for the incremental-detokenisation check.
pub const GREEDY_TEXT: &str =
    " Paris, which is located in the north-central part of the country. Paris is";

/// `tokenizer.ggml.eos_token_id` for this file: <|eot_id|>, not <|end_of_text|>.
pub const EOS_ID: u32 = 128009;
