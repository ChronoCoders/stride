//! The HTTP request reader, one case per branch of `http.rs`. Each case sends
//! exact bytes over a real loopback socket, because `read_request` takes a
//! buffered `TcpStream` and nothing else would exercise it.

use std::io::{BufReader, Write};
use std::net::{Shutdown, TcpListener, TcpStream};

use stride_serve::http::{HttpError, Request, read_request};

const LIMIT: usize = 64;

/// Sends `bytes`, closes the sending side so the reader sees end of input
/// where the bytes stop, and returns what `read_request` made of them.
fn read_with(bytes: &[u8], limit: usize) -> Result<Option<Request>, HttpError> {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let mut client = TcpStream::connect(listener.local_addr().expect("addr")).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    client.write_all(bytes).expect("write");
    client.shutdown(Shutdown::Write).expect("shutdown");
    read_request(&mut BufReader::new(server), limit)
}

fn ok(bytes: &[u8]) -> Request {
    match read_with(bytes, LIMIT) {
        Ok(Some(r)) => r,
        Ok(None) => panic!("{bytes:?} read as a clean disconnect"),
        Err(e) => panic!("{bytes:?} was refused: {e}"),
    }
}

fn err(bytes: &[u8]) -> HttpError {
    match read_with(bytes, LIMIT) {
        Err(e) => e,
        Ok(_) => panic!("{bytes:?} was accepted"),
    }
}

// ---------------------------------------------------------------------------
// The request line
// ---------------------------------------------------------------------------

#[test]
fn a_well_formed_request_is_read_whole() {
    let r = ok(b"POST /v1/x?y=1 HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\nhello");
    assert_eq!(r.method, "POST");
    assert_eq!(r.target, "/v1/x?y=1");
    assert_eq!(r.authorization, None);
    assert_eq!(r.body, "hello");
}

#[test]
fn a_peer_that_sends_nothing_is_a_clean_disconnect() {
    assert!(matches!(read_with(b"", LIMIT), Ok(None)));
}

#[test]
fn bare_newlines_are_accepted_as_line_ends() {
    let r = ok(b"GET / HTTP/1.1\nContent-Length: 2\n\nhi");
    assert_eq!((r.method.as_str(), r.body.as_str()), ("GET", "hi"));
}

#[test]
fn both_http_1_versions_are_accepted() {
    assert_eq!(ok(b"GET / HTTP/1.0\r\n\r\n").method, "GET");
    assert_eq!(ok(b"GET / HTTP/1.1\r\n\r\n").method, "GET");
}

#[test]
fn another_http_version_is_named_unsupported() {
    let unsupported = HttpError::Unsupported {
        what: "this HTTP version",
    };
    assert_eq!(err(b"GET / HTTP/2.0\r\n\r\n"), unsupported);
    assert_eq!(err(b"GET / HTTP/0.9\r\n\r\n"), unsupported);
    assert_eq!(err(b"GET / FTP\r\n\r\n"), unsupported);
    assert_eq!(err(b"GET / HTTP/1\r\n\r\n"), unsupported);
    assert_eq!(err(b"GET / HTTP/10.0\r\n\r\n"), unsupported);
}

#[test]
fn a_request_line_with_the_wrong_number_of_parts_is_refused() {
    for line in [
        &b"\r\n"[..],
        b"GET\r\n",
        b"GET /\r\n",
        b"GET / HTTP/1.1 extra\r\n",
        b"GET / HTTP/1.1 \r\n",
    ] {
        assert_eq!(err(line), HttpError::BadRequestLine, "{line:?}");
    }
}

#[test]
fn an_empty_method_or_target_is_refused() {
    assert_eq!(err(b" / HTTP/1.1\r\n\r\n"), HttpError::BadRequestLine);
    assert_eq!(err(b"GET  HTTP/1.1\r\n\r\n"), HttpError::BadRequestLine);
}

#[test]
fn a_request_line_that_is_not_utf8_is_an_incomplete_request() {
    assert_eq!(err(b"GET /\xff HTTP/1.1\r\n\r\n"), HttpError::Incomplete);
}

// ---------------------------------------------------------------------------
// Headers
// ---------------------------------------------------------------------------

#[test]
fn input_that_ends_inside_the_headers_is_incomplete() {
    assert_eq!(err(b"GET / HTTP/1.1\r\n"), HttpError::Incomplete);
    assert_eq!(err(b"GET / HTTP/1.1\r\nHost: h\r\n"), HttpError::Incomplete);
    assert_eq!(err(b"GET / HTTP/1.1"), HttpError::Incomplete);
}

#[test]
fn a_header_that_is_not_utf8_is_an_incomplete_request() {
    assert_eq!(
        err(b"GET / HTTP/1.1\r\nX: \xff\r\n\r\n"),
        HttpError::Incomplete
    );
}

#[test]
fn a_header_without_a_colon_is_refused() {
    assert_eq!(
        err(b"GET / HTTP/1.1\r\nHost h\r\n\r\n"),
        HttpError::BadHeader
    );
}

#[test]
fn header_names_are_matched_without_regard_to_case_or_padding() {
    for name in [
        "Content-Length",
        "content-length",
        "CONTENT-LENGTH",
        " Content-Length ",
    ] {
        let req = format!("POST / HTTP/1.1\r\n{name}: 3\r\n\r\nabc");
        assert_eq!(ok(req.as_bytes()).body, "abc", "{name:?}");
    }
}

#[test]
fn the_authorization_header_is_kept_trimmed() {
    let r = ok(b"GET / HTTP/1.1\r\nAuthorization:   Bearer t0k  \r\n\r\n");
    assert_eq!(r.authorization.as_deref(), Some("Bearer t0k"));
    let r = ok(b"GET / HTTP/1.1\r\nAUTHORIZATION: x\r\n\r\n");
    assert_eq!(r.authorization.as_deref(), Some("x"));
}

#[test]
fn headers_nobody_consults_are_ignored() {
    let r = ok(b"GET / HTTP/1.1\r\nAccept: */*\r\nX-Anything: 1\r\n\r\n");
    assert_eq!(r.authorization, None);
    assert_eq!(r.body, "");
}

#[test]
fn transfer_encoding_is_refused_by_name() {
    assert_eq!(
        err(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n"),
        HttpError::Unsupported {
            what: "Transfer-Encoding"
        }
    );
}

#[test]
fn content_encoding_is_refused_by_name() {
    assert_eq!(
        err(b"POST / HTTP/1.1\r\nContent-Encoding: gzip\r\nContent-Length: 0\r\n\r\n"),
        HttpError::Unsupported {
            what: "Content-Encoding"
        }
    );
}

// ---------------------------------------------------------------------------
// The body
// ---------------------------------------------------------------------------

#[test]
fn a_content_length_that_is_not_a_number_is_refused() {
    for value in ["abc", "-1", "", "1.5", "0x10", "99999999999999999999999"] {
        let req = format!("POST / HTTP/1.1\r\nContent-Length: {value}\r\n\r\n");
        assert_eq!(
            err(req.as_bytes()),
            HttpError::BadContentLength,
            "{value:?}"
        );
    }
}

#[test]
fn no_content_length_means_an_empty_body() {
    let r = ok(b"POST / HTTP/1.1\r\n\r\nignored");
    assert_eq!(r.body, "");
}

#[test]
fn a_body_at_the_limit_is_read_and_one_byte_past_it_is_refused() {
    let at = "a".repeat(LIMIT);
    let req = format!("POST / HTTP/1.1\r\nContent-Length: {LIMIT}\r\n\r\n{at}");
    assert_eq!(ok(req.as_bytes()).body, at);

    let past = LIMIT + 1;
    let req = format!("POST / HTTP/1.1\r\nContent-Length: {past}\r\n\r\n{at}a");
    assert_eq!(err(req.as_bytes()), HttpError::TooLarge { limit: LIMIT });
}

#[test]
fn an_oversized_length_is_refused_before_any_body_is_read() {
    // No body follows at all, so a reader that allocated or waited for the
    // declared length would report the missing bytes instead.
    let req = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", usize::MAX);
    assert_eq!(err(req.as_bytes()), HttpError::TooLarge { limit: LIMIT });
}

#[test]
fn a_body_shorter_than_declared_is_incomplete() {
    assert_eq!(
        err(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc"),
        HttpError::Incomplete
    );
}

#[test]
fn a_body_that_is_not_utf8_is_refused() {
    assert_eq!(
        err(b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n\xff\xfe"),
        HttpError::BadHeader
    );
}

#[test]
fn the_last_of_two_content_lengths_wins() {
    let r = ok(b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab");
    assert_eq!(r.body, "ab");
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

#[test]
fn every_error_names_what_was_refused() {
    assert_eq!(
        HttpError::BadRequestLine.to_string(),
        "malformed request line"
    );
    assert_eq!(HttpError::BadHeader.to_string(), "malformed header");
    assert_eq!(
        HttpError::BadContentLength.to_string(),
        "missing or malformed Content-Length"
    );
    assert_eq!(
        HttpError::TooLarge { limit: 9 }.to_string(),
        "body exceeds the 9 byte limit"
    );
    assert_eq!(
        HttpError::Unsupported {
            what: "Transfer-Encoding"
        }
        .to_string(),
        "Transfer-Encoding is not supported"
    );
    assert_eq!(
        HttpError::Incomplete.to_string(),
        "the connection ended mid-request"
    );
}
