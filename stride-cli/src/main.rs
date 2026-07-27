//! `stride run --model <path> --prompt <text>`.
//!
//! The library does the work. This parses arguments and writes output, and is
//! the only place in the project that writes to stdout.
//!
//! Parsing is hand-rolled because the project takes no third-party runtime
//! dependencies, and deliberately rigid: exact long flags, no abbreviations, no
//! clustering. An unknown flag or a missing value is a named error and a
//! non-zero exit, never a silently ignored argument, because a dropped flag
//! leaves the user believing a setting took effect when the run used a default.

use std::fmt;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use stride_forward::SampleConfig;
use stride_generate::{Detokenizer, Generator};
use stride_gguf::Gguf;
use stride_tokenizer::Tokenizer;

const USAGE: &str = "\
stride run --model <path> --prompt <text>
           [--seed <u64>] [--temperature <f32>]
           [--top-k <usize>] [--top-p <f32>] [--max-tokens <usize>]

Defaults: --seed 0, --temperature 0 (greedy), --top-k 0 (off),
          --top-p 1.0 (off), --max-tokens 128";

#[derive(Debug)]
enum CliError {
    NoCommand,
    UnknownCommand(String),
    UnknownFlag(String),
    MissingValue(&'static str),
    BadValue { flag: &'static str, value: String },
    Required(&'static str),
    Positional(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCommand => write!(f, "no command given"),
            Self::UnknownCommand(c) => write!(f, "unknown command {c:?}"),
            Self::UnknownFlag(a) => write!(f, "unknown flag {a:?}"),
            Self::MissingValue(flag) => write!(f, "{flag} needs a value"),
            Self::BadValue { flag, value } => write!(f, "{flag} cannot parse {value:?}"),
            Self::Required(flag) => write!(f, "{flag} is required"),
            Self::Positional(a) => write!(f, "unexpected argument {a:?}"),
        }
    }
}

struct Args {
    model: PathBuf,
    prompt: String,
    seed: u64,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    max_tokens: usize,
}

fn parse(argv: &[String]) -> Result<Args, CliError> {
    let mut it = argv.iter();
    match it.next().map(String::as_str) {
        None => return Err(CliError::NoCommand),
        Some("run") => {}
        Some(other) => return Err(CliError::UnknownCommand(other.to_owned())),
    }

    let (mut model, mut prompt) = (None, None);
    let mut seed = 0u64;
    let mut temperature = 0.0f32;
    let mut top_k = 0usize;
    let mut top_p = 1.0f32;
    let mut max_tokens = 128usize;

    while let Some(arg) = it.next() {
        // Every flag takes exactly one following value. Taking it here, once,
        // means a missing value is reported rather than swallowing the next
        // flag as if it were data.
        macro_rules! value {
            ($flag:literal) => {
                it.next().ok_or(CliError::MissingValue($flag))?
            };
        }
        macro_rules! parsed {
            ($flag:literal) => {{
                let raw = value!($flag);
                raw.parse().map_err(|_| CliError::BadValue {
                    flag: $flag,
                    value: raw.clone(),
                })?
            }};
        }
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value!("--model"))),
            "--prompt" => prompt = Some(value!("--prompt").clone()),
            "--seed" => seed = parsed!("--seed"),
            "--temperature" => temperature = parsed!("--temperature"),
            "--top-k" => top_k = parsed!("--top-k"),
            "--top-p" => top_p = parsed!("--top-p"),
            "--max-tokens" => max_tokens = parsed!("--max-tokens"),
            other if other.starts_with('-') => {
                return Err(CliError::UnknownFlag(other.to_owned()));
            }
            other => return Err(CliError::Positional(other.to_owned())),
        }
    }

    Ok(Args {
        model: model.ok_or(CliError::Required("--model"))?,
        prompt: prompt.ok_or(CliError::Required("--prompt"))?,
        seed,
        temperature,
        top_k,
        top_p,
        max_tokens,
    })
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let gguf = Gguf::open(&args.model).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::load(&gguf).map_err(|e| e.to_string())?;

    let ids = tokenizer
        .encode(&args.prompt, true)
        .map_err(|e| e.to_string())?;
    let capacity = ids.len() + args.max_tokens;

    let mut generator =
        Generator::new(&gguf, &tokenizer, capacity, args.seed).map_err(|e| e.to_string())?;
    generator.prefill(&ids).map_err(|e| e.to_string())?;

    let cfg = SampleConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
    };

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut detok = Detokenizer::new();
    let mut chunk = String::with_capacity(64);

    write!(out, "{}", args.prompt)?;
    out.flush()?;

    for _ in 0..args.max_tokens {
        let id = generator.step(&cfg).map_err(|e| e.to_string())?;
        if id == generator.eos() {
            break;
        }
        detok
            .push(&tokenizer, id, &mut chunk)
            .map_err(|e| e.to_string())?;
        write!(out, "{chunk}")?;
        out.flush()?;
    }
    detok.finish().map_err(|e| e.to_string())?;
    writeln!(out)?;
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("stride: {e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("stride: {e}");
            ExitCode::FAILURE
        }
    }
}
