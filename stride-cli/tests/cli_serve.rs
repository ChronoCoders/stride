//! `stride serve` through the real binary. See SPEC-SERVE.md.
//!
//! The argument cases need no model. The cases that start a server do, and a
//! missing `STRIDE_GGUF` is a failure, never a skip.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_stride");
const STARTUP: Duration = Duration::from_secs(60);
const REFUSAL: Duration = Duration::from_secs(20);

fn model_path() -> String {
    match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set. These cases start the real server and are \
             mandatory: their absence is a failure, never a skip. Set it to the \
             path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    }
}

/// A port nothing is listening on right now, and that no other test in this
/// process was handed. The probe socket is closed before the server binds, so
/// without the record two parallel tests could be given the same port.
fn free_port() -> u16 {
    static HANDED_OUT: Mutex<Vec<u16>> = Mutex::new(Vec::new());
    loop {
        let port = TcpListener::bind("127.0.0.1:0")
            .expect("bind a probe port")
            .local_addr()
            .expect("probe address")
            .port();
        let mut taken = HANDED_OUT.lock().expect("port record");
        if !taken.contains(&port) {
            taken.push(port);
            return port;
        }
    }
}

/// Kills the child on drop, by its own handle, so a failed assertion cannot
/// leave a server running.
struct Guard(Child);

impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn spawn(args: &[&str]) -> Guard {
    Guard(
        Command::new(BIN)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn stride"),
    )
}

/// Runs a command that must exit on its own, and returns status and stderr.
fn run_to_exit(args: &[&str]) -> (bool, String) {
    let mut g = spawn(args);
    let deadline = Instant::now() + REFUSAL;
    loop {
        if let Some(status) = g.0.try_wait().expect("poll child") {
            let mut err = String::new();
            g.0.stderr
                .take()
                .expect("stderr pipe")
                .read_to_string(&mut err)
                .expect("read stderr");
            return (status.success(), err);
        }
        assert!(
            Instant::now() < deadline,
            "stride {args:?} was still running after {REFUSAL:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Waits until `addr` accepts a connection, failing if the child exits first.
fn wait_listening(g: &mut Guard, addr: SocketAddr) {
    let deadline = Instant::now() + STARTUP;
    while TcpStream::connect(addr).is_err() {
        if let Some(status) = g.0.try_wait().expect("poll child") {
            let mut err = String::new();
            let _ = g.0.stderr.take().map(|mut e| e.read_to_string(&mut err));
            panic!("server exited with {status} before listening on {addr}: {err}");
        }
        assert!(Instant::now() < deadline, "nothing listening on {addr}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn post(addr: SocketAddr, token: Option<&str>) -> u16 {
    let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"The capital of France is\"}],\
                \"max_tokens\":2,\"temperature\":0}";
    let auth = token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let mut stream = TcpStream::connect(addr).expect("connect");
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{auth}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut out = String::new();
    stream.read_to_string(&mut out).expect("read");
    out.split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

/// Asserts a failed parse: non-zero exit, the named complaint, and the usage.
fn refused(args: &[&str], complaint: &str) {
    let (ok, err) = run_to_exit(args);
    assert!(!ok, "stride {args:?} was accepted");
    assert!(
        err.contains(complaint),
        "stride {args:?} stderr lacks {complaint:?}: {err}"
    );
    assert!(err.contains("stride serve --model"), "no usage in: {err}");
}

#[test]
fn serve_is_reachable_and_requires_a_model() {
    refused(&["serve"], "--model is required");
}

#[test]
fn serve_rejects_an_unknown_flag() {
    refused(
        &["serve", "--model", "m", "--bogus"],
        "unknown flag \"--bogus\"",
    );
}

#[test]
fn serve_rejects_a_positional_argument() {
    refused(
        &["serve", "--model", "m", "extra"],
        "unexpected argument \"extra\"",
    );
}

#[test]
fn serve_names_each_flag_that_is_missing_its_value() {
    refused(&["serve", "--model"], "--model needs a value");
    refused(&["serve", "--model", "m", "--port"], "--port needs a value");
    refused(&["serve", "--model", "m", "--host"], "--host needs a value");
    refused(
        &["serve", "--model", "m", "--auth-token"],
        "--auth-token needs a value",
    );
}

#[test]
fn serve_names_each_flag_given_an_unusable_value() {
    refused(
        &["serve", "--model", "m", "--port", "abc"],
        "--port cannot parse \"abc\"",
    );
    refused(
        &["serve", "--model", "m", "--port", "70000"],
        "--port cannot parse \"70000\"",
    );
    refused(
        &["serve", "--model", "m", "--port", "-1"],
        "--port cannot parse \"-1\"",
    );
    refused(
        &["serve", "--model", "m", "--host", "localhost"],
        "--host cannot parse \"localhost\"",
    );
    refused(
        &["serve", "--model", "m", "--auth-token", ""],
        "--auth-token cannot parse \"\"",
    );
}

#[test]
fn each_subcommand_refuses_the_other_s_flags() {
    refused(
        &["serve", "--model", "m", "--prompt", "x"],
        "unknown flag \"--prompt\"",
    );
    refused(
        &["serve", "--model", "m", "--max-tokens", "1"],
        "unknown flag \"--max-tokens\"",
    );
    refused(
        &["run", "--model", "m", "--prompt", "x", "--port", "1"],
        "unknown flag \"--port\"",
    );
    refused(
        &[
            "run",
            "--model",
            "m",
            "--prompt",
            "x",
            "--host",
            "127.0.0.1",
        ],
        "unknown flag \"--host\"",
    );
    refused(
        &["run", "--model", "m", "--prompt", "x", "--auth-token", "t"],
        "unknown flag \"--auth-token\"",
    );
}

#[test]
fn a_non_loopback_host_needs_a_token_and_starts_once_it_has_one() {
    let model = model_path();
    let port = free_port().to_string();

    // Same arguments in both runs except the token, so the refusal is about
    // the policy and nothing else.
    let (ok, err) = run_to_exit(&[
        "serve", "--model", &model, "--host", "0.0.0.0", "--port", &port,
    ]);
    assert!(!ok, "an open bind without a token was accepted");
    assert!(
        err.contains("--auth-token is required"),
        "refusal does not name the policy: {err}"
    );

    // The policy is decided before the model is touched, so it is named even
    // when the model path is wrong.
    let (ok, err) = run_to_exit(&[
        "serve",
        "--model",
        "/nonexistent.gguf",
        "--host",
        "0.0.0.0",
        "--port",
        &port,
    ]);
    assert!(!ok);
    assert!(
        err.contains("--auth-token is required"),
        "the model was loaded before the bind policy ran: {err}"
    );

    let mut server = spawn(&[
        "serve",
        "--model",
        &model,
        "--host",
        "0.0.0.0",
        "--port",
        &port,
        "--auth-token",
        "t",
    ]);
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().expect("address");
    wait_listening(&mut server, addr);
    assert_eq!(post(addr, Some("t")), 200, "the control did not serve");
}

#[test]
fn serve_defaults_to_loopback_and_honours_the_port() {
    let model = model_path();
    let port = free_port();
    let mut server = spawn(&["serve", "--model", &model, "--port", &port.to_string()]);
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().expect("address");
    wait_listening(&mut server, addr);
    assert_eq!(
        post(addr, None),
        200,
        "no token was set, so the request must be served"
    );
}

#[test]
fn serve_checks_the_token_when_one_is_set() {
    let model = model_path();
    let port = free_port();
    let mut server = spawn(&[
        "serve",
        "--model",
        &model,
        "--port",
        &port.to_string(),
        "--auth-token",
        "secret",
    ]);
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().expect("address");
    wait_listening(&mut server, addr);
    assert_eq!(
        post(addr, None),
        401,
        "a request without the token was served"
    );
    assert_eq!(post(addr, Some("wrong")), 401, "a wrong token was served");
    // The accepted request is what makes the two refusals mean something.
    assert_eq!(
        post(addr, Some("secret")),
        200,
        "the correct token was refused"
    );
}

/// Posts `body` as it is and returns every byte the server sent back.
fn post_body(addr: SocketAddr, body: &str) -> Vec<u8> {
    let mut stream = TcpStream::connect(addr).expect("connect");
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut out = Vec::new();
    stream.read_to_end(&mut out).expect("read");
    out
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// A prompt plus `max_tokens` over the context length is refused before any
/// response head, so a stream never sends a 200 and then an error. The three
/// bodies are the non-stream path, the stream path, and a `max_tokens` that
/// converts to `usize::MAX`.
#[test]
fn a_request_over_the_context_length_is_a_400_with_no_200_before_it() {
    let model = model_path();
    let port = free_port();
    let mut server = spawn(&["serve", "--model", &model, "--port", &port.to_string()]);
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().expect("address");
    wait_listening(&mut server, addr);

    let msg = "\"messages\":[{\"role\":\"user\",\"content\":\"The capital of France is\"}]";
    let cases = [
        (
            "stream false, 100000",
            format!("{{{msg},\"max_tokens\":100000,\"stream\":false}}"),
        ),
        (
            "stream true, 100000",
            format!("{{{msg},\"max_tokens\":100000,\"stream\":true}}"),
        ),
        ("1e300", format!("{{{msg},\"max_tokens\":1e300}}")),
    ];
    for (name, body) in cases {
        let reply = post_body(addr, &body);
        let text = String::from_utf8_lossy(&reply);
        assert!(
            reply.starts_with(b"HTTP/1.1 400"),
            "{name}: expected a 400 first, got: {text}"
        );
        assert!(
            !contains(&reply, "HTTP/1.1 200") && !contains(&reply, "200 OK"),
            "{name}: a 200 went out: {text}"
        );
        assert!(
            contains(&reply, "exceeds the model context length"),
            "{name}: the reply does not name the cause: {text}"
        );
    }
}
