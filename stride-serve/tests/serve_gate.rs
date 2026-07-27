//! The HTTP layer gate. See SPEC-SERVE.md.
//!
//! The load-bearing check is that HTTP output equals CLI output byte for byte:
//! same engine, same result, or one of the two paths is wrong. Everything else
//! guards a property that fails while still producing a plausible response.
//!
//! Every negative assertion here is paired with something establishing the
//! value could have appeared, per SPEC-GENERATE.md's rule.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::thread;

use stride_gguf::Gguf;
use stride_serve::{RequestError, ServeError, Server, json, parse_chat_request};
use stride_tokenizer::Tokenizer;

const PROMPT: &str = "The capital of France is";
const MAX_TOKENS: usize = 2;

/// The CLI binary, which lives beside this test executable in the target
/// directory. `CARGO_BIN_EXE_` is only set for binaries of the same package.
fn cli_binary() -> PathBuf {
    let mut p = std::env::current_exe().expect("test executable path");
    p.pop();
    if p.file_name().is_some_and(|n| n == "deps") {
        p.pop();
    }
    p.push("stride");
    assert!(
        p.exists(),
        "the stride binary is not at {p:?}; build the workspace before this gate"
    );
    p
}

fn model_path() -> String {
    match std::env::var("STRIDE_GGUF") {
        Ok(p) => p,
        Err(_) => panic!(
            "STRIDE_GGUF is not set.\n\
             \n\
             This gate drives the real engine over a socket and is mandatory: its\n\
             absence is a failure, never a skip, because a run that quietly omits it\n\
             looks identical to one that passed it.\n\
             \n\
             Set STRIDE_GGUF to the path of Meta-Llama-3-8B-Instruct-Q4_0.gguf and re-run."
        ),
    }
}

/// Starts a server on an ephemeral port that serves exactly `requests` and
/// exits. The model is opened on the server thread because `Gguf` owns a raw
/// mapping pointer and is neither `Send` nor `Sync`.
fn start(requests: usize, auth: Option<String>) -> (SocketAddr, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let gguf = Gguf::open(Path::new(&model_path())).expect("open gguf");
        let tokenizer = Tokenizer::load(&gguf).expect("tokenizer");
        let server = Server::bind(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, auth).expect("bind");
        tx.send(server.local_addr().expect("addr")).expect("send addr");
        server.serve(&gguf, &tokenizer, Some(requests)).expect("serve");
    });
    let addr = rx.recv().expect("server did not start");
    (addr, handle)
}

fn send_raw(addr: SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.write_all(request.as_bytes()).expect("write");
    stream.flush().expect("flush");
    let mut out = String::new();
    stream.read_to_string(&mut out).expect("read");
    out
}

fn post(addr: SocketAddr, body: &str, auth: Option<&str>) -> String {
    let header = auth
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    send_raw(
        addr,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{header}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn body_of(response: &str) -> &str {
    response.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("")
}

fn status_of(response: &str) -> u16 {
    response
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn request_body(stream: bool) -> String {
    format!(
        "{{\"model\":\"stride\",\"messages\":[{{\"role\":\"user\",\"content\":\"{PROMPT}\"}}],\
         \"stream\":{stream},\"temperature\":0,\"max_tokens\":{MAX_TOKENS},\"seed\":0}}"
    )
}

/// The `content` field of a non-streaming response.
fn content_of(body: &str) -> String {
    let v = json::parse(body).expect("response is JSON");
    v.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .expect("content field")
        .to_owned()
}

/// Concatenated deltas from an SSE stream.
fn stream_content(body: &str) -> String {
    let mut out = String::new();
    let mut saw_done = false;
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            saw_done = true;
            continue;
        }
        let v = json::parse(payload).expect("chunk is JSON");
        if let Some(delta) = v
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(|c| c.as_str())
        {
            out.push_str(delta);
        }
    }
    assert!(saw_done, "the stream did not terminate with [DONE]: {body:?}");
    out
}

// ---------------------------------------------------------------------------
// JSON, which everything else rests on
// ---------------------------------------------------------------------------

#[test]
fn json_round_trips_text_that_would_otherwise_break_the_body() {
    // Unescaped quotes or newlines in generated text produce a body that
    // parses into something other than what was generated, or fails far from
    // the cause.
    for text in [
        "plain",
        "with \"quotes\"",
        "with\nnewline\tand tab",
        "back\\slash",
        "unicode: 日本語 🦀",
        "control: \u{1}\u{1f}",
    ] {
        let mut encoded = String::new();
        json::write_string(&mut encoded, text);
        let parsed = json::parse(&encoded).expect("re-parses");
        assert_eq!(parsed.as_str(), Some(text), "round trip failed for {text:?}");
    }
}

#[test]
fn malformed_json_is_named_rather_than_guessed() {
    for bad in [
        "", "{", "{\"a\"}", "{\"a\":}", "[1,]", "{\"a\":1,}", "nul", "\"unterminated",
        "{\"a\":1}x", "01", "-01", "1.", "1e", "1e+", ".5", "+1", "{\"a\":\"\\uD800\"}",
    ] {
        assert!(
            json::parse(bad).is_err(),
            "{bad:?} parsed instead of being rejected"
        );
    }
    // The control: valid documents do parse, so the rejections above are not
    // a parser that refuses everything.
    for good in ["{}", "[]", "0", "-1.5e3", "\"x\"", "true", "null", "{\"a\":[1,{\"b\":null}]}"] {
        assert!(json::parse(good).is_ok(), "{good:?} was rejected");
    }
}

// ---------------------------------------------------------------------------
// Request validation, without touching the model
// ---------------------------------------------------------------------------

#[test]
fn requests_missing_or_malformed_fields_are_named() {
    let cases: [(&str, &str); 6] = [
        ("{}", "messages"),
        ("{\"messages\":[]}", "messages"),
        ("{\"messages\":\"hi\"}", "messages"),
        ("{\"messages\":[{\"role\":\"user\"}]}", "messages[].content"),
        (
            "{\"messages\":[{\"content\":5}]}",
            "messages[].content",
        ),
        (
            "{\"messages\":[{\"content\":\"x\"}],\"temperature\":-1}",
            "temperature",
        ),
    ];
    for (body, field) in cases {
        match parse_chat_request(body) {
            Err(RequestError::BadField { field: got, .. }) => {
                assert_eq!(got, field, "wrong field named for {body}");
            }
            other => panic!("{body} gave {other:?}, expected a named field error"),
        }
    }
    // The control: a well-formed request is accepted, so the rejections are
    // not a validator that refuses everything.
    let ok = parse_chat_request("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")
        .expect("a valid request must be accepted");
    assert_eq!(ok.prompt, "hi");
    assert_eq!(ok.max_tokens, 128, "default max_tokens");
    assert_eq!(ok.config.temperature, 0.0, "default is greedy");
}

#[test]
fn messages_are_joined_without_a_chat_template() {
    // The prompt construction is what makes CLI and HTTP comparable. A chat
    // template applied here would make the two paths disagree by construction.
    let r = parse_chat_request(
        "{\"messages\":[{\"role\":\"system\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"}]}",
    )
    .expect("valid");
    assert_eq!(r.prompt, "a\nb");
    assert!(
        !r.prompt.contains("<|"),
        "a chat template leaked into the prompt: {:?}",
        r.prompt
    );
    // Non-vacuous: the marker really would show up if a template were applied.
    assert!("<|start_header_id|>".contains("<|"), "the marker check is live");
}

// ---------------------------------------------------------------------------
// Bind and auth policy
// ---------------------------------------------------------------------------

#[test]
fn a_non_loopback_bind_without_a_token_is_refused() {
    let open = IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0));
    assert_eq!(
        Server::bind(open, 0, None).err(),
        Some(ServeError::OpenBindWithoutAuth { host: open }),
        "binding beyond loopback without auth must be a startup error"
    );
    // The control: the same address with a token gets past the policy, so the
    // refusal is about the missing token and not about the address being
    // unbindable.
    match Server::bind(open, 0, Some("t".into())) {
        Ok(s) => assert!(s.local_addr().is_ok()),
        Err(ServeError::Bind { .. }) => {}
        Err(e) => panic!("policy rejected a bind that carried a token: {e}"),
    }
    // And loopback without a token is fine.
    assert!(Server::bind(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, None).is_ok());
}

#[test]
fn auth_rejects_missing_and_wrong_tokens_and_accepts_the_right_one() {
    // Three requests: no header, wrong token, correct token. The third is what
    // makes the first two mean something; a server that rejected everything
    // would pass a rejection-only test while being entirely broken.
    let (addr, handle) = start(3, Some("secret".into()));
    let body = request_body(false);

    let none = post(addr, &body, None);
    assert_eq!(status_of(&none), 401, "a missing token must be rejected");

    let wrong = post(addr, &body, Some("wrong"));
    assert_eq!(status_of(&wrong), 401, "a wrong token must be rejected");

    let right = post(addr, &body, Some("secret"));
    assert_eq!(
        status_of(&right),
        200,
        "the correct token was rejected, so the rejections above prove nothing"
    );
    assert!(!content_of(body_of(&right)).is_empty());
    handle.join().expect("server thread");
}

// ---------------------------------------------------------------------------
// Routing and malformed requests over the socket
// ---------------------------------------------------------------------------

#[test]
fn bad_requests_get_named_errors_and_correct_statuses() {
    let (addr, handle) = start(5, None);

    let not_found = send_raw(addr, "GET /nope HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status_of(&not_found), 404);

    let wrong_method = send_raw(addr, "GET /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status_of(&wrong_method), 405);

    let bad_json = post(addr, "{not json", None);
    assert_eq!(status_of(&bad_json), 400);

    let missing = post(addr, "{}", None);
    assert_eq!(status_of(&missing), 400);

    let chunked = send_raw(
        addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
    );
    assert_eq!(status_of(&chunked), 400, "chunked bodies are refused by name");

    for response in [&not_found, &wrong_method, &bad_json, &missing, &chunked] {
        let v = json::parse(body_of(response)).expect("error body is JSON");
        let error = v.get("error").expect("error object");
        assert!(error.get("message").and_then(|m| m.as_str()).is_some());
        assert!(error.get("type").and_then(|t| t.as_str()).is_some());
    }
    handle.join().expect("server thread");
}

// ---------------------------------------------------------------------------
// The engine over the socket
// ---------------------------------------------------------------------------

#[test]
fn http_output_equals_cli_output_byte_for_byte() {
    // Same engine, same settings, same result, or one of the two paths is
    // wrong. There is no tolerance: both run identical arithmetic in the same
    // process on the same weights.
    let (addr, handle) = start(1, None);
    let response = post(addr, &request_body(false), None);
    assert_eq!(status_of(&response), 200);
    let http = content_of(body_of(&response));
    handle.join().expect("server thread");

    let cli = Command::new(cli_binary())
        .args([
            "run",
            "--model",
            &model_path(),
            "--prompt",
            PROMPT,
            "--max-tokens",
            &MAX_TOKENS.to_string(),
            "--seed",
            "0",
            "--temperature",
            "0",
        ])
        .output()
        .expect("run the CLI");
    assert!(cli.status.success(), "the CLI failed: {:?}", cli.status);
    let stdout = String::from_utf8(cli.stdout).expect("CLI stdout is UTF-8");

    // The CLI echoes the prompt then the completion, then a trailing newline.
    let completion = stdout
        .strip_prefix(PROMPT)
        .expect("CLI output starts with the prompt")
        .strip_suffix('\n')
        .expect("CLI output ends with a newline");

    assert!(!http.is_empty(), "nothing was generated, so equality is vacuous");
    assert_eq!(
        http.as_bytes(),
        completion.as_bytes(),
        "HTTP and CLI disagree:\n  http {http:?}\n  cli  {completion:?}"
    );
}

#[test]
fn streaming_concatenated_equals_the_non_streaming_body() {
    // A chunk boundary that drops a byte is invisible in a long response and
    // shows up only against the non-streamed body.
    let (addr, handle) = start(2, None);
    let plain = post(addr, &request_body(false), None);
    assert_eq!(status_of(&plain), 200);
    let whole = content_of(body_of(&plain));

    let streamed = post(addr, &request_body(true), None);
    assert_eq!(status_of(&streamed), 200);
    assert!(
        streamed.contains("text/event-stream"),
        "a streaming request did not get an event-stream response"
    );
    let joined = stream_content(body_of(&streamed));
    handle.join().expect("server thread");

    assert!(!whole.is_empty(), "nothing was generated, so equality is vacuous");
    assert_eq!(
        joined.as_bytes(),
        whole.as_bytes(),
        "streamed and non-streamed differ:\n  stream {joined:?}\n  whole  {whole:?}"
    );
}

#[test]
fn a_request_after_an_aborted_stream_is_still_correct() {
    // An abort that corrupted the cache would produce fluent, different text,
    // which no smoke test would catch. So the follow-up is compared against
    // known-correct output rather than merely checked for being non-empty.
    let (addr, handle) = start(3, None);

    // Known-correct output from a clean server.
    let reference = content_of(body_of(&post(addr, &request_body(false), None)));
    assert!(!reference.is_empty(), "the reference is empty");

    // Start a stream and drop the connection mid-flight.
    {
        let body = request_body(true);
        let mut stream = TcpStream::connect(addr).expect("connect");
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).expect("write");
        stream.flush().expect("flush");
        let mut buf = [0u8; 16];
        let _ = stream.read(&mut buf);
        // Dropped here, mid-stream.
    }

    let after = content_of(body_of(&post(addr, &request_body(false), None)));
    handle.join().expect("server thread");
    assert_eq!(
        after, reference,
        "the request after an aborted stream differs from the same request on a \
         clean server, so the abort left state behind"
    );
}
