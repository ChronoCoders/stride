//! HTTP/1.1 request reading, for the narrow subset this server accepts.
//!
//! Written here because the project takes no third-party runtime dependencies.
//! The subset is deliberate and everything outside it is refused by name: no
//! TLS, no HTTP/2, no chunked request bodies, no pipelining, no multipart, no
//! compression. Half-handling any of those would mean reading a request as
//! something other than what was sent.

use std::fmt;
use std::io::{BufRead, BufReader, Read};
use std::net::TcpStream;

/// Why a request was refused before it reached the handler.
#[derive(Debug, PartialEq)]
pub enum HttpError {
    /// The request line is not `METHOD SP TARGET SP HTTP/1.1`.
    BadRequestLine,
    /// A header line has no colon, or a name or value that cannot be read.
    BadHeader,
    /// `Content-Length` absent, unparsable, or disagreeing with the body.
    BadContentLength,
    /// The body is larger than the configured limit.
    TooLarge { limit: usize },
    /// A feature outside the accepted subset, named rather than ignored.
    Unsupported { what: &'static str },
    /// The socket ended mid-request.
    Incomplete,
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequestLine => write!(f, "malformed request line"),
            Self::BadHeader => write!(f, "malformed header"),
            Self::BadContentLength => write!(f, "missing or malformed Content-Length"),
            Self::TooLarge { limit } => write!(f, "body exceeds the {limit} byte limit"),
            Self::Unsupported { what } => write!(f, "{what} is not supported"),
            Self::Incomplete => write!(f, "the connection ended mid-request"),
        }
    }
}

/// One parsed request. Headers are kept only for the few that are consulted.
pub struct Request {
    pub method: String,
    pub target: String,
    pub authorization: Option<String>,
    pub body: String,
}

/// Reads one request. Returns `Ok(None)` when the peer closed before sending
/// anything, which is a clean disconnect rather than an error.
pub fn read_request(
    stream: &mut BufReader<TcpStream>,
    body_limit: usize,
) -> Result<Option<Request>, HttpError> {
    let mut line = String::new();
    let n = stream
        .read_line(&mut line)
        .map_err(|_| HttpError::Incomplete)?;
    if n == 0 {
        return Ok(None);
    }

    let line = line.trim_end_matches(['\r', '\n']);
    let mut parts = line.split(' ');
    let method = parts.next().ok_or(HttpError::BadRequestLine)?.to_owned();
    let target = parts.next().ok_or(HttpError::BadRequestLine)?.to_owned();
    let version = parts.next().ok_or(HttpError::BadRequestLine)?;
    if parts.next().is_some() {
        return Err(HttpError::BadRequestLine);
    }
    if method.is_empty() || target.is_empty() {
        return Err(HttpError::BadRequestLine);
    }
    if !version.starts_with("HTTP/1.") {
        return Err(HttpError::Unsupported {
            what: "this HTTP version",
        });
    }

    let mut content_length: Option<usize> = None;
    let mut authorization = None;
    loop {
        let mut header = String::new();
        let n = stream
            .read_line(&mut header)
            .map_err(|_| HttpError::Incomplete)?;
        if n == 0 {
            return Err(HttpError::Incomplete);
        }
        let header = header.trim_end_matches(['\r', '\n']);
        if header.is_empty() {
            break;
        }
        let (name, value) = header.split_once(':').ok_or(HttpError::BadHeader)?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                content_length =
                    Some(value.parse().map_err(|_| HttpError::BadContentLength)?);
            }
            "authorization" => authorization = Some(value.to_owned()),
            // Refused by name rather than ignored: a chunked body read as if
            // it were not chunked would parse the size prefixes as content.
            "transfer-encoding" => {
                return Err(HttpError::Unsupported {
                    what: "Transfer-Encoding",
                });
            }
            "content-encoding" => {
                return Err(HttpError::Unsupported {
                    what: "Content-Encoding",
                });
            }
            _ => {}
        }
    }

    let length = content_length.unwrap_or(0);
    if length > body_limit {
        return Err(HttpError::TooLarge { limit: body_limit });
    }
    let mut raw = vec![0u8; length];
    stream
        .read_exact(&mut raw)
        .map_err(|_| HttpError::Incomplete)?;
    let body = String::from_utf8(raw).map_err(|_| HttpError::BadHeader)?;

    Ok(Some(Request {
        method,
        target,
        authorization,
        body,
    }))
}
