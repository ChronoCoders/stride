//! A single-process HTTP layer over generation. See SPEC-SERVE.md.
//!
//! One request at a time: the accept loop handles a connection to completion
//! before accepting the next. There is no thread pool and no async runtime, and
//! saying so is better than implying a concurrency that does not exist.
//!
//! The timer inside the generator wraps model work only, so serialisation and
//! socket writes here cannot inflate the per-token figure. Latency is reported
//! by `stride run` alone, on stderr. This layer reports none, because the
//! response schema has no field for it.

pub mod http;
pub mod json;

use std::fmt;
use std::io::{BufReader, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};

use stride_forward::SampleConfig;
use stride_generate::{Capacity, Detokenizer, GenerateError, Generator, capacity_for};
use stride_gguf::Gguf;
use stride_tokenizer::Tokenizer;

use crate::http::{HttpError, Request};
use crate::json::{JsonError, Value};

/// Bodies larger than this are refused with 413. Generous for a prompt, far
/// below anything that would strain the box.
pub const BODY_LIMIT: usize = 1 << 20;

/// Why the server refused to start.
#[derive(Debug, PartialEq)]
pub enum ServeError {
    /// A non-loopback bind without an auth token. Not a warning.
    OpenBindWithoutAuth { host: IpAddr },
    /// The address could not be bound.
    Bind { address: String },
}

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenBindWithoutAuth { host } => write!(
                f,
                "binding to {host} exposes generation beyond this machine, so \
                 --auth-token is required"
            ),
            Self::Bind { address } => write!(f, "cannot bind {address}"),
        }
    }
}

/// What a request asked for, after validation.
#[derive(Debug)]
pub struct ChatRequest {
    pub prompt: String,
    pub stream: bool,
    pub config: SampleConfig,
    pub max_tokens: usize,
    pub seed: u64,
}

/// Why a request was refused, with the status it maps to.
#[derive(Debug, PartialEq)]
pub enum RequestError {
    NotFound,
    MethodNotAllowed,
    TooLarge,
    Unauthorized,
    BadJson(JsonError),
    /// A field is missing, empty, or of the wrong type.
    BadField { field: &'static str, why: &'static str },
    Http(HttpError),
    /// The prompt plus `max_tokens` does not fit in the model's context.
    OverContext(String),
    Generation(String),
}

impl RequestError {
    pub fn status(&self) -> u16 {
        match self {
            Self::NotFound => 404,
            Self::MethodNotAllowed => 405,
            Self::TooLarge => 413,
            Self::Unauthorized => 401,
            Self::BadJson(_) | Self::BadField { .. } | Self::OverContext(_) => 400,
            Self::Http(HttpError::TooLarge { .. }) => 413,
            Self::Http(_) => 400,
            Self::Generation(_) => 500,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::NotFound => "not_found",
            Self::MethodNotAllowed => "method_not_allowed",
            Self::TooLarge | Self::Http(HttpError::TooLarge { .. }) => "payload_too_large",
            Self::Unauthorized => "unauthorized",
            Self::BadJson(_) | Self::BadField { .. } | Self::Http(_) | Self::OverContext(_) => {
                "invalid_request"
            }
            Self::Generation(_) => "internal_error",
        }
    }
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => write!(f, "no such endpoint"),
            Self::MethodNotAllowed => write!(f, "method not allowed on this endpoint"),
            Self::TooLarge => write!(f, "request body is too large"),
            Self::Unauthorized => write!(f, "missing or invalid authorization"),
            Self::BadJson(e) => write!(f, "malformed JSON: {e}"),
            Self::BadField { field, why } => write!(f, "field {field:?} {why}"),
            Self::Http(e) => write!(f, "{e}"),
            Self::OverContext(m) => write!(f, "{m}"),
            Self::Generation(m) => write!(f, "generation failed: {m}"),
        }
    }
}

/// Builds a prompt from an OpenAI-shaped chat request.
///
/// Message contents are joined with a newline and no chat template is applied,
/// following SPEC-GENERATE.md's raw-prompt decision. This is what makes a
/// single user message produce exactly what `stride run --prompt` produces, and
/// therefore what makes the CLI-versus-HTTP equality gate meaningful rather
/// than a comparison of two different requests.
pub fn parse_chat_request(body: &str) -> Result<ChatRequest, RequestError> {
    let v = json::parse(body).map_err(RequestError::BadJson)?;
    if !matches!(v, Value::Object(_)) {
        return Err(RequestError::BadField {
            field: "body",
            why: "must be a JSON object",
        });
    }

    let messages = v
        .get("messages")
        .ok_or(RequestError::BadField {
            field: "messages",
            why: "is required",
        })?
        .as_array()
        .ok_or(RequestError::BadField {
            field: "messages",
            why: "must be an array",
        })?;
    if messages.is_empty() {
        return Err(RequestError::BadField {
            field: "messages",
            why: "must not be empty",
        });
    }

    let mut prompt = String::new();
    for m in messages {
        let content = m
            .get("content")
            .ok_or(RequestError::BadField {
                field: "messages[].content",
                why: "is required",
            })?
            .as_str()
            .ok_or(RequestError::BadField {
                field: "messages[].content",
                why: "must be a string",
            })?;
        if !prompt.is_empty() {
            prompt.push('\n');
        }
        prompt.push_str(content);
    }

    let num = |key: &'static str, default: f64| -> Result<f64, RequestError> {
        match v.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Number(n)) => Ok(*n),
            Some(_) => Err(RequestError::BadField {
                field: key,
                why: "must be a number",
            }),
        }
    };

    let stream = match v.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(RequestError::BadField {
                field: "stream",
                why: "must be a boolean",
            });
        }
    };

    let temperature = num("temperature", 0.0)? as f32;
    let top_p = num("top_p", 1.0)? as f32;
    let top_k = num("top_k", 0.0)?;
    let max_tokens = num("max_tokens", 128.0)?;
    let seed = num("seed", 0.0)?;
    for (field, value) in [
        ("top_k", top_k),
        ("max_tokens", max_tokens),
        ("seed", seed),
    ] {
        if value < 0.0 || value.fract() != 0.0 {
            return Err(RequestError::BadField {
                field,
                why: "must be a non-negative whole number",
            });
        }
    }
    if temperature < 0.0 || !temperature.is_finite() {
        return Err(RequestError::BadField {
            field: "temperature",
            why: "must be a non-negative finite number",
        });
    }
    if max_tokens == 0.0 {
        return Err(RequestError::BadField {
            field: "max_tokens",
            why: "must be at least 1",
        });
    }

    Ok(ChatRequest {
        prompt,
        stream,
        config: SampleConfig {
            temperature,
            top_k: top_k as usize,
            top_p,
        },
        max_tokens: max_tokens as usize,
        seed: seed as u64,
    })
}

/// Runs one generation to completion, returning the text.
///
/// A fresh `Generator` per request, so no state carries from one request to
/// the next: an aborted stream cannot leave a cache that corrupts what follows.
pub fn generate(
    gguf: &Gguf,
    tokenizer: &Tokenizer,
    request: &ChatRequest,
    ids: &[u32],
    capacity: Capacity,
    mut on_token: impl FnMut(&str) -> Result<(), std::io::Error>,
) -> Result<String, GenerateError> {
    let mut generator = Generator::new(gguf, tokenizer, capacity, request.seed)?;
    generator.prefill(ids)?;

    let mut detok = Detokenizer::new();
    let mut chunk = String::with_capacity(64);
    let mut full = String::with_capacity(256);

    for _ in 0..request.max_tokens {
        let id = generator.step(&request.config)?;
        if id == generator.eos() {
            break;
        }
        detok.push(tokenizer, id, &mut chunk)?;
        if chunk.is_empty() {
            continue;
        }
        full.push_str(&chunk);
        // A write failure here is the client disconnecting. Stop cleanly: the
        // generator is dropped with this request and carries nothing forward.
        if on_token(&chunk).is_err() {
            return Ok(full);
        }
    }
    detok.finish()?;
    Ok(full)
}

fn write_error(stream: &mut TcpStream, e: &RequestError) -> std::io::Result<()> {
    let mut body = String::from("{\"error\":{\"message\":");
    json::write_string(&mut body, &e.to_string());
    body.push_str(",\"type\":");
    json::write_string(&mut body, e.kind());
    body.push_str("}}");
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        e.status(),
        reason(e.status()),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

/// The non-streaming response body.
pub fn completion_body(content: &str) -> String {
    let mut out = String::from(
        "{\"id\":\"stride\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
    );
    json::write_string(&mut out, content);
    out.push_str("},\"finish_reason\":\"stop\"}]}");
    out
}

/// One streaming chunk, as a complete SSE event.
pub fn stream_chunk(delta: &str) -> String {
    let mut out = String::from(
        "data: {\"id\":\"stride\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":",
    );
    json::write_string(&mut out, delta);
    out.push_str("},\"finish_reason\":null}]}\n\n");
    out
}

/// The terminating events: a chunk carrying `finish_reason`, then `[DONE]`.
pub fn stream_tail() -> String {
    String::from(
        "data: {\"id\":\"stride\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
    )
}

/// A running server.
pub struct Server {
    listener: TcpListener,
    auth_token: Option<String>,
}

impl Server {
    /// Binds, refusing a non-loopback address without an auth token.
    ///
    /// An open port serving generation to anyone who finds it is not a
    /// default, so this is a startup error rather than a warning.
    pub fn bind(host: IpAddr, port: u16, auth_token: Option<String>) -> Result<Self, ServeError> {
        if !host.is_loopback() && auth_token.is_none() {
            return Err(ServeError::OpenBindWithoutAuth { host });
        }
        let address = SocketAddr::new(host, port);
        let listener = TcpListener::bind(address).map_err(|_| ServeError::Bind {
            address: address.to_string(),
        })?;
        Ok(Server {
            listener,
            auth_token,
        })
    }

    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    fn check_auth(&self, request: &Request) -> Result<(), RequestError> {
        let Some(expected) = &self.auth_token else {
            return Ok(());
        };
        let header = request
            .authorization
            .as_deref()
            .ok_or(RequestError::Unauthorized)?;
        let token = header
            .strip_prefix("Bearer ")
            .ok_or(RequestError::Unauthorized)?;
        if token == expected {
            Ok(())
        } else {
            Err(RequestError::Unauthorized)
        }
    }

    /// Serves connections until `requests` have been handled, or forever when
    /// `None`. One at a time, to completion.
    pub fn serve(
        &self,
        gguf: &Gguf,
        tokenizer: &Tokenizer,
        requests: Option<usize>,
    ) -> std::io::Result<()> {
        for (served, incoming) in self.listener.incoming().enumerate() {
            let mut stream = incoming?;
            self.handle(&mut stream, gguf, tokenizer);
            if requests.is_some_and(|n| served + 1 >= n) {
                return Ok(());
            }
        }
        Ok(())
    }

    fn handle(&self, stream: &mut TcpStream, gguf: &Gguf, tokenizer: &Tokenizer) {
        let outcome = self.respond(stream, gguf, tokenizer);
        if let Err(e) = outcome {
            // A failure to write the error is a disconnected client and there
            // is nowhere left to report it.
            let _ = write_error(stream, &e);
        }
    }

    fn respond(
        &self,
        stream: &mut TcpStream,
        gguf: &Gguf,
        tokenizer: &Tokenizer,
    ) -> Result<(), RequestError> {
        let peer = stream.try_clone().map_err(|_| RequestError::Http(HttpError::Incomplete))?;
        let mut reader = BufReader::new(peer);
        let request = match http::read_request(&mut reader, BODY_LIMIT) {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(e) => return Err(RequestError::Http(e)),
        };

        // Auth before anything else, so an unauthorised caller learns nothing
        // about which paths exist.
        self.check_auth(&request)?;

        let path = request.target.split('?').next().unwrap_or("");
        if path != "/v1/chat/completions" {
            return Err(RequestError::NotFound);
        }
        if request.method != "POST" {
            return Err(RequestError::MethodNotAllowed);
        }

        let chat = parse_chat_request(&request.body)?;

        // Decided before any response head, so a stream never sends a 200 and
        // then an error.
        let ids = tokenizer
            .encode(&chat.prompt, true)
            .map_err(|e| RequestError::Generation(e.to_string()))?;
        let capacity = capacity_for(
            ids.len(),
            chat.max_tokens,
            gguf.dims.context_length as usize,
        )
        .map_err(|e| RequestError::OverContext(e.to_string()))?;

        if chat.stream {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            stream
                .write_all(head.as_bytes())
                .map_err(|_| RequestError::Http(HttpError::Incomplete))?;
            let mut sink = stream.try_clone().map_err(|_| RequestError::Http(HttpError::Incomplete))?;
            generate(gguf, tokenizer, &chat, &ids, capacity, |delta| {
                sink.write_all(stream_chunk(delta).as_bytes())?;
                sink.flush()
            })
            .map_err(|e| RequestError::Generation(e.to_string()))?;
            let _ = stream.write_all(stream_tail().as_bytes());
            let _ = stream.flush();
        } else {
            let text = generate(gguf, tokenizer, &chat, &ids, capacity, |_| Ok(()))
                .map_err(|e| RequestError::Generation(e.to_string()))?;
            let body = completion_body(&text);
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream
                .write_all(head.as_bytes())
                .map_err(|_| RequestError::Http(HttpError::Incomplete))?;
            stream
                .write_all(body.as_bytes())
                .map_err(|_| RequestError::Http(HttpError::Incomplete))?;
            let _ = stream.flush();
        }
        Ok(())
    }
}
