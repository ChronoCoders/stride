//! The latency report of `stride run`, through the real binary. See
//! SPEC-SERVE.md. A missing `STRIDE_GGUF` is a failure, never a skip.

use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_stride");
const PROMPT: &str = "The capital of France is";

/// What `stride run` wrote to stdout for `GOLDEN_ARGS` before it reported any
/// latency, captured from the binary at the commit before this one. Eight
/// tokens, so eight decode samples.
const GOLDEN_STDOUT: &str = "The capital of France is Paris, and it's a city that\n";
const GOLDEN_TOKENS: usize = 8;
const GOLDEN_ARGS: [&str; 10] = [
    "--seed",
    "7",
    "--temperature",
    "0.8",
    "--top-k",
    "40",
    "--top-p",
    "0.95",
    "--max-tokens",
    "8",
];

fn model_path() -> String {
    match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set. These cases run the real engine and are \
             mandatory: their absence is a failure, never a skip. Set it to the \
             path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    }
}

fn run(prompt: &str, extra: &[&str]) -> Output {
    let out = Command::new(BIN)
        .args(["run", "--model", &model_path(), "--prompt", prompt])
        .args(extra)
        .output()
        .expect("spawn stride");
    assert!(out.status.success(), "stride run failed: {out:?}");
    out
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).expect("utf-8 output")
}

/// The `key=value` pairs of the one stderr line that starts with `latency` and
/// then `lead`.
fn fields(stderr: &str, lead: &str) -> Vec<(String, u64)> {
    let start = format!("latency {lead}");
    let lines: Vec<&str> = stderr.lines().filter(|l| l.starts_with(&start)).collect();
    assert_eq!(lines.len(), 1, "expected one {start:?} line in: {stderr}");
    lines[0]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.parse().expect("an integer")))
        .collect()
}

fn get(pairs: &[(String, u64)], key: &str) -> u64 {
    let hits: Vec<_> = pairs.iter().filter(|(k, _)| k == key).collect();
    assert_eq!(
        hits.len(),
        1,
        "{key} appears {} times in {pairs:?}",
        hits.len()
    );
    hits[0].1
}

#[test]
fn stdout_is_the_generated_text_alone() {
    let out = run(PROMPT, &GOLDEN_ARGS);
    assert_eq!(text(&out.stdout), GOLDEN_STDOUT);
}

#[test]
fn stderr_carries_every_listed_statistic() {
    let out = run(PROMPT, &GOLDEN_ARGS);
    let decode = fields(&text(&out.stderr), "decode ");
    let keys: Vec<&str> = decode.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
            "count",
            "min_ns",
            "median_ns",
            "p95_ns",
            "p99_ns",
            "max_ns",
            "spread_ns"
        ]
    );

    let (min, med, p95, p99, max) = (
        get(&decode, "min_ns"),
        get(&decode, "median_ns"),
        get(&decode, "p95_ns"),
        get(&decode, "p99_ns"),
        get(&decode, "max_ns"),
    );
    assert!(0 < min && min <= med && med <= p95 && p95 <= p99 && p99 <= max);
    assert_eq!(get(&decode, "spread_ns"), p99 - med);
}

#[test]
fn prefill_and_decode_are_reported_apart() {
    let out = run(PROMPT, &GOLDEN_ARGS);
    let err = text(&out.stderr);

    let prefill = fields(&err, "prefill_ns=");
    assert_eq!(prefill.len(), 1);
    assert!(get(&prefill, "prefill_ns") > 0, "prefill reported no time");

    // The prompt is several tokens, so folding prefill into the decode samples
    // would push the count past the tokens that were generated.
    let decode = fields(&err, "decode ");
    assert_eq!(get(&decode, "count"), GOLDEN_TOKENS as u64);
}

#[test]
fn no_decode_samples_reports_a_zero_count_and_still_succeeds() {
    let out = run(PROMPT, &["--max-tokens", "0"]);
    assert_eq!(text(&out.stdout), format!("{PROMPT}\n"));
    let err = text(&out.stderr);
    assert_eq!(fields(&err, "decode "), [("count".to_owned(), 0)]);
    assert!(get(&fields(&err, "prefill_ns="), "prefill_ns") > 0);
}
