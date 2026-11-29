# stride

A from-scratch Rust inference engine for Llama-architecture GGUF models in
q4_0, running on the CPU. Model dimensions are read from the file. The
architecture must be llama and the file type must be q4_0. It has been validated
against llama.cpp on one model, Meta-Llama-3-8B-Instruct Q4_0, and on no other.

## Dependencies

No third-party crates. The only external link is the system C library, reached
through `extern "C"` for `mmap`.

## Requirements

- Rust 1.88 or newer (`rust-version` in `Cargo.toml`).
- A Unix system. The model file is read through `mmap`.
- x86-64 with AVX2 for the vector kernel. Without AVX2, and on any other CPU
  architecture, the q4_0 matrix-vector product runs on the scalar kernel
  instead. The engine still works.

## Build

    cargo build --release

The binary is `target/release/stride`.

## Commands

    stride run --model <path> --prompt <text>
               [--seed <u64>] [--temperature <f32>]
               [--top-k <usize>] [--top-p <f32>] [--max-tokens <usize>]

Defaults: `--seed 0`, `--temperature 0` (greedy), `--top-k 0` (off),
`--top-p 1.0` (off), `--max-tokens 128`.

`run` writes the prompt and the generated text to stdout.

    stride serve --model <path>
                 [--port <u16>] [--host <ip>] [--auth-token <text>]

Defaults: `--port 8080`, `--host 127.0.0.1`, no token. `--host` takes an IP
address, not a name. A non-loopback host needs `--auth-token`, and an empty
token is refused. The server binds before it loads the model and prints nothing
at startup.

Each command accepts only its own flags. An unknown flag, a missing value or an
unparsable value is an error and a non-zero exit.

## Latency

Prefill is timed once for the whole prompt. Decode is timed for each token.
`stride run` prints both to stderr after generation, in nanoseconds:

    latency prefill_ns=<n>
    latency decode count=<n> min_ns=<n> median_ns=<n> p95_ns=<n> p99_ns=<n> max_ns=<n> spread_ns=<n>

With no decode samples the second line is `latency decode count=0`. `stride
serve` reports no latency. No measured result has been published.

## Kernels

The q4_0 matrix-vector product has an AVX2 path, checked bit for bit against a
scalar reference. The Q6_K output projection is scalar only.

## Specifications

`SPEC.md` covers the q4_0 kernel. The other `SPEC-*.md` files cover the GGUF
reader, tokenizer, forward pass, cache, sampling, generation, and the latency
and HTTP layer.
