//! The context length cap on `stride run`, through the real binary. See
//! docs/DECISIONS.md entry 4. A missing `STRIDE_GGUF` is a failure, never a
//! skip. The exact limit is not run here: generating a full context takes
//! hours, and `stride-generate/tests/capacity.rs` covers the boundary.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_stride");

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

/// Runs `stride run` with `--max-tokens max_tokens`, which must be refused.
fn refused(max_tokens: &str) {
    let out = Command::new(BIN)
        .args([
            "run",
            "--model",
            &model_path(),
            "--prompt",
            "The capital of France is",
        ])
        .args(["--max-tokens", max_tokens])
        .output()
        .expect("spawn stride");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "exit status, stderr: {err}");
    assert!(
        err.contains(&format!(
            "plus max_tokens {max_tokens} exceeds the model context length"
        )),
        "stderr does not name the cause: {err}"
    );
    assert!(
        out.stdout.is_empty(),
        "stdout was not empty: {:?}",
        out.stdout
    );
}

#[test]
fn a_max_tokens_over_the_context_length_is_refused_with_nothing_on_stdout() {
    refused("100000");
}

#[test]
fn a_max_tokens_that_overflows_the_sum_is_refused_with_nothing_on_stdout() {
    refused("18446744073709551615");
}
