//! `stride run --model <path> --prompt <text>` and `stride serve --model <path>`.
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
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::slice::Iter;

use stride_forward::SampleConfig;
use stride_generate::{Detokenizer, Generator, LatencyError, Summary, capacity_for};
use stride_gguf::Gguf;
use stride_serve::Server;
use stride_tokenizer::Tokenizer;

const USAGE: &str = "\
stride run --model <path> --prompt <text>
           [--seed <u64>] [--temperature <f32>]
           [--top-k <usize>] [--top-p <f32>] [--max-tokens <usize>]

Defaults: --seed 0, --temperature 0 (greedy), --top-k 0 (off),
          --top-p 1.0 (off), --max-tokens 128

stride serve --model <path>
             [--port <u16>] [--host <ip>] [--auth-token <text>]

Defaults: --port 8080, --host 127.0.0.1 (a non-loopback host needs
          --auth-token), no token";

const DEFAULT_PORT: u16 = 8080;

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

enum Command {
    Run(RunArgs),
    Serve(ServeArgs),
}

struct ServeArgs {
    model: PathBuf,
    port: u16,
    host: IpAddr,
    auth_token: Option<String>,
}

struct RunArgs {
    model: PathBuf,
    prompt: String,
    seed: u64,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    max_tokens: usize,
}

// Every flag takes exactly one following value. Taking it here, once, means a
// missing value is reported rather than swallowing the next flag as if it were
// data.
macro_rules! value {
    ($it:ident, $flag:literal) => {
        $it.next().ok_or(CliError::MissingValue($flag))?
    };
}

macro_rules! parsed {
    ($it:ident, $flag:literal) => {{
        let raw = value!($it, $flag);
        raw.parse().map_err(|_| CliError::BadValue {
            flag: $flag,
            value: raw.clone(),
        })?
    }};
}

fn parse(argv: &[String]) -> Result<Command, CliError> {
    let mut it = argv.iter();
    match it.next().map(String::as_str) {
        None => Err(CliError::NoCommand),
        Some("run") => parse_run(&mut it).map(Command::Run),
        Some("serve") => parse_serve(&mut it).map(Command::Serve),
        Some(other) => Err(CliError::UnknownCommand(other.to_owned())),
    }
}

fn parse_serve(it: &mut Iter<'_, String>) -> Result<ServeArgs, CliError> {
    let mut model = None;
    let mut port = DEFAULT_PORT;
    let mut host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut auth_token = None;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value!(it, "--model"))),
            "--port" => port = parsed!(it, "--port"),
            "--host" => host = parsed!(it, "--host"),
            "--auth-token" => {
                let token = value!(it, "--auth-token");
                // An empty token would start a server that rejects every request.
                if token.is_empty() {
                    return Err(CliError::BadValue {
                        flag: "--auth-token",
                        value: token.clone(),
                    });
                }
                auth_token = Some(token.clone());
            }
            other if other.starts_with('-') => {
                return Err(CliError::UnknownFlag(other.to_owned()));
            }
            other => return Err(CliError::Positional(other.to_owned())),
        }
    }

    Ok(ServeArgs {
        model: model.ok_or(CliError::Required("--model"))?,
        port,
        host,
        auth_token,
    })
}

fn parse_run(it: &mut Iter<'_, String>) -> Result<RunArgs, CliError> {
    let (mut model, mut prompt) = (None, None);
    let mut seed = 0u64;
    let mut temperature = 0.0f32;
    let mut top_k = 0usize;
    let mut top_p = 1.0f32;
    let mut max_tokens = 128usize;

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value!(it, "--model"))),
            "--prompt" => prompt = Some(value!(it, "--prompt").clone()),
            "--seed" => seed = parsed!(it, "--seed"),
            "--temperature" => temperature = parsed!(it, "--temperature"),
            "--top-k" => top_k = parsed!(it, "--top-k"),
            "--top-p" => top_p = parsed!(it, "--top-p"),
            "--max-tokens" => max_tokens = parsed!(it, "--max-tokens"),
            other if other.starts_with('-') => {
                return Err(CliError::UnknownFlag(other.to_owned()));
            }
            other => return Err(CliError::Positional(other.to_owned())),
        }
    }

    Ok(RunArgs {
        model: model.ok_or(CliError::Required("--model"))?,
        prompt: prompt.ok_or(CliError::Required("--prompt"))?,
        seed,
        temperature,
        top_k,
        top_p,
        max_tokens,
    })
}

fn run(args: &RunArgs) -> Result<(), Box<dyn std::error::Error>> {
    let gguf = Gguf::open(&args.model).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::load(&gguf).map_err(|e| e.to_string())?;

    let ids = tokenizer
        .encode(&args.prompt, true)
        .map_err(|e| e.to_string())?;
    let capacity = capacity_for(
        ids.len(),
        args.max_tokens,
        gguf.dims.context_length as usize,
    )
    .map_err(|e| e.to_string())?;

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
    report_latency(&mut generator)
}

/// Prefill and decode on stderr, after stdout is complete, so stdout stays the
/// generated text alone. See SPEC-SERVE.md.
fn report_latency(generator: &mut Generator) -> Result<(), Box<dyn std::error::Error>> {
    let mut err = std::io::stderr().lock();
    writeln!(
        err,
        "latency prefill_ns={}",
        generator.latency().prefill_ns()
    )?;
    match generator.latency_mut().summary() {
        Ok(s) => writeln!(err, "{}", decode_line(&s))?,
        Err(LatencyError::Empty) => writeln!(err, "latency decode count=0")?,
        Err(e) => return Err(e.to_string().into()),
    }
    Ok(())
}

fn decode_line(s: &Summary) -> String {
    format!(
        "latency decode count={} min_ns={} median_ns={} p95_ns={} p99_ns={} max_ns={} spread_ns={}",
        s.count, s.min_ns, s.median_ns, s.p95_ns, s.p99_ns, s.max_ns, s.spread_ns
    )
}

/// Binds before loading the model, so a policy error or a busy port is reported
/// at once and not after the model has loaded.
fn serve(args: ServeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let server = Server::bind(args.host, args.port, args.auth_token).map_err(|e| e.to_string())?;
    let gguf = Gguf::open(&args.model).map_err(|e| e.to_string())?;
    let tokenizer = Tokenizer::load(&gguf).map_err(|e| e.to_string())?;
    server.serve(&gguf, &tokenizer, None)?;
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let command = match parse(&argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("stride: {e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let outcome = match command {
        Command::Run(args) => run(&args),
        Command::Serve(args) => serve(args),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("stride: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serve_args(argv: &[&str]) -> ServeArgs {
        let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        match parse(&argv) {
            Ok(Command::Serve(a)) => a,
            Ok(Command::Run(_)) => panic!("parsed as run"),
            Err(e) => panic!("rejected: {e}"),
        }
    }

    #[test]
    fn serve_defaults_are_port_8080_loopback_and_no_token() {
        let a = serve_args(&["serve", "--model", "m.gguf"]);
        assert_eq!(a.port, 8080);
        assert_eq!(a.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(a.auth_token, None);
        assert_eq!(a.model, PathBuf::from("m.gguf"));
    }

    #[test]
    fn decode_line_prints_each_statistic_under_its_own_name() {
        let s = Summary {
            count: 7,
            min_ns: 1,
            median_ns: 2,
            p95_ns: 3,
            p99_ns: 4,
            max_ns: 5,
            spread_ns: 6,
        };
        assert_eq!(
            decode_line(&s),
            "latency decode count=7 min_ns=1 median_ns=2 p95_ns=3 p99_ns=4 max_ns=5 spread_ns=6"
        );
    }

    #[test]
    fn serve_takes_every_flag() {
        let a = serve_args(&[
            "serve",
            "--model",
            "m.gguf",
            "--port",
            "9001",
            "--host",
            "::1",
            "--auth-token",
            "t",
        ]);
        assert_eq!(a.port, 9001);
        assert_eq!(a.host, "::1".parse::<IpAddr>().unwrap());
        assert_eq!(a.auth_token.as_deref(), Some("t"));
    }
}
