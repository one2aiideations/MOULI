//! The server side of HTTP/1.1, with hard limits: a header block, a body, a header count and a
//! read time are all bounded, and every response closes the connection.
//!
//! Only what the API needs is supported. A request with `Transfer-Encoding` is refused (501),
//! because bodies must come with a `Content-Length` that can be checked against the limit first.

use std::io::{self, Read, Write};

/// Largest request line plus headers, in bytes.
pub const MAX_HEADER: usize = 16 * 1024;
/// Largest request body, in bytes.
pub const MAX_BODY: usize = 1 << 20;
/// Most headers in one request.
pub const MAX_HEADERS: usize = 64;

/// A parsed request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// `GET`, `POST`, and so on, as sent.
    pub method: String,
    /// The path, without any query string.
    pub path: String,
    /// Header names lower-cased, values trimmed.
    pub headers: Vec<(String, String)>,
    /// The body (empty when there is none).
    pub body: Vec<u8>,
}

impl Request {
    /// The value of a header, by lower-case name.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadError {
    /// The peer closed (or timed out) before sending anything. Nothing to answer.
    Closed,
    /// Refuse with this status and a short reason.
    Bad(u16, &'static str),
}

/// The standard reason phrase for the statuses this server sends.
#[must_use]
pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        403 => "Forbidden",
        409 => "Conflict",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// Reads one request from `r`.
///
/// # Errors
/// [`ReadError::Closed`] when nothing arrived; [`ReadError::Bad`] with the status to send for a
/// malformed or over-limit request.
pub fn read_request<R: Read>(r: &mut R) -> Result<Request, ReadError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER {
            return Err(ReadError::Bad(431, "header block too large"));
        }
        match r.read(&mut chunk) {
            Ok(0) | Err(_) if buf.is_empty() => return Err(ReadError::Closed),
            Ok(0) | Err(_) => return Err(ReadError::Bad(400, "incomplete request")),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };
    if head_end > MAX_HEADER {
        return Err(ReadError::Bad(431, "header block too large"));
    }
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| ReadError::Bad(400, "headers are not text"))?;
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(ReadError::Bad(400, "bad request line"));
    };
    if !(version == "HTTP/1.1" || version == "HTTP/1.0")
        || method.is_empty()
        || !method.bytes().all(|b| b.is_ascii_uppercase())
        || !target.starts_with('/')
    {
        return Err(ReadError::Bad(400, "bad request line"));
    }
    let path = target.split('?').next().unwrap_or("/").to_string();
    let mut headers = Vec::new();
    for line in lines {
        if headers.len() >= MAX_HEADERS {
            return Err(ReadError::Bad(431, "too many headers"));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(ReadError::Bad(400, "bad header"));
        };
        if k.is_empty()
            || k.bytes()
                .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(ReadError::Bad(400, "bad header name"));
        }
        headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
    }
    if headers.iter().any(|(k, _)| k == "transfer-encoding") {
        return Err(ReadError::Bad(501, "chunked bodies are not supported"));
    }
    let mut lengths = headers.iter().filter(|(k, _)| k == "content-length");
    let len = match (lengths.next(), lengths.next()) {
        (None, _) => 0,
        (Some((_, v)), None) => v
            .parse::<usize>()
            .map_err(|_| ReadError::Bad(400, "bad content-length"))?,
        _ => return Err(ReadError::Bad(400, "repeated content-length")),
    };
    if len > MAX_BODY {
        return Err(ReadError::Bad(413, "body too large"));
    }
    let mut body = buf[head_end + 4..].to_vec();
    if body.len() > len {
        body.truncate(len);
    }
    while body.len() < len {
        match r.read(&mut chunk) {
            Ok(0) | Err(_) => return Err(ReadError::Bad(400, "incomplete body")),
            Ok(n) => body.extend_from_slice(&chunk[..n.min(len - body.len())]),
        }
    }
    Ok(Request {
        method: method.to_string(),
        path,
        headers,
        body,
    })
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

static CORS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Lets pages from `origin` (or from anywhere, for `*`) call this server from a browser: every
/// response then names it, and `OPTIONS` preflight requests are answered. Keys still decide who
/// may do what; this only lifts the browser's same-origin rule. Set once, before serving.
///
/// # Errors
/// A message when `origin` is not `*` or something like `https://app.example.com`.
pub fn set_cors(origin: &str) -> Result<(), String> {
    let ok = origin == "*"
        || ((origin.starts_with("http://") || origin.starts_with("https://"))
            && !origin.ends_with('/')
            && !origin.contains(|c: char| c.is_whitespace() || c.is_control()));
    if !ok {
        return Err(format!(
            "{origin}: use * or an origin like https://app.example.com (no path)"
        ));
    }
    CORS.set(origin.to_string())
        .map_err(|_| "the origin was already set".to_string())
}

/// The origin allowed by [`set_cors`], if any.
pub fn cors() -> Option<&'static str> {
    CORS.get().map(String::as_str)
}

/// A stream whose read timeout can be set (what [`ReadDeadline`] needs).
pub trait ReadTimeout {
    /// Sets how long one read may block.
    ///
    /// # Errors
    /// When the stream refuses.
    fn set_read_timeout(&self, d: Option<std::time::Duration>) -> io::Result<()>;
}

impl ReadTimeout for std::net::TcpStream {
    fn set_read_timeout(&self, d: Option<std::time::Duration>) -> io::Result<()> {
        std::net::TcpStream::set_read_timeout(self, d)
    }
}

/// Puts one overall limit on reading a request. A timeout on each read is not enough: a client
/// that sends a byte every few seconds keeps every read alive for ever. The limit ends the first
/// time the server writes, because it answers only after it has read the whole request, so a long
/// model answer is not cut short.
pub struct ReadDeadline<S> {
    inner: S,
    until: Option<std::time::Instant>,
    per_read: std::time::Duration,
}

impl<S> ReadDeadline<S> {
    /// Wraps `inner`: the request must be read within `total`, and no single read may block longer
    /// than `per_read`.
    pub fn new(inner: S, total: std::time::Duration, per_read: std::time::Duration) -> Self {
        Self {
            inner,
            until: Some(std::time::Instant::now() + total),
            per_read,
        }
    }
}

impl<S: Read + ReadTimeout> Read for ReadDeadline<S> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(until) = self.until {
            let now = std::time::Instant::now();
            if now >= until {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the request took too long to arrive",
                ));
            }
            self.inner
                .set_read_timeout(Some((until - now).min(self.per_read)))?;
        }
        self.inner.read(buf)
    }
}

impl<S: Write> Write for ReadDeadline<S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.until = None;
        self.inner.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

thread_local! {
    /// The id of the request this thread is answering (one request per connection).
    static REQUEST_ID: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Sets (or clears) the id the next responses on this thread carry as `X-Request-Id`.
pub fn set_request_id(id: Option<String>) {
    REQUEST_ID.with(|r| *r.borrow_mut() = id);
}

/// The id set for this thread.
#[must_use]
pub fn request_id() -> Option<String> {
    REQUEST_ID.with(|r| r.borrow().clone())
}

/// Whether a client-supplied request id is safe to echo: 1 to 64 letters, digits, `-`, `_`, `.`.
#[must_use]
pub fn plain_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn head(
    w: &mut impl Write,
    status: u16,
    content_type: &str,
    extra: &[(&str, &str)],
) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n",
        reason(status)
    )?;
    if let Some(id) = request_id() {
        write!(w, "X-Request-Id: {id}\r\n")?;
    }
    if let Some(o) = cors() {
        write!(w, "Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\n")?;
    }
    for (k, v) in extra {
        // Header values come from this program, never from a request; refuse line breaks anyway.
        if !k.contains(['\r', '\n']) && !v.contains(['\r', '\n']) {
            write!(w, "{k}: {v}\r\n")?;
        }
    }
    Ok(())
}

/// Writes a complete response.
///
/// # Errors
/// I/O errors from the stream.
pub fn write_response(
    w: &mut impl Write,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra: &[(&str, &str)],
) -> io::Result<()> {
    head(w, status, content_type, extra)?;
    write!(w, "Content-Length: {}\r\n\r\n", body.len())?;
    w.write_all(body)?;
    w.flush()
}

/// Starts a server-sent-events response (status 200); follow with [`write_sse`].
///
/// # Errors
/// I/O errors from the stream.
pub fn write_sse_head(w: &mut impl Write) -> io::Result<()> {
    head(w, 200, "text/event-stream", &[])?;
    w.write_all(b"\r\n")?;
    w.flush()
}

/// Sends one server-sent event carrying `data` (which must be one line) and flushes it.
///
/// # Errors
/// I/O errors from the stream, such as the client having gone.
pub fn write_sse(w: &mut impl Write, data: &str) -> io::Result<()> {
    write!(w, "data: {}\n\n", data.replace(['\r', '\n'], " "))?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gives one byte per read, each after a pause: a client that trickles.
    struct Trickle {
        left: Vec<u8>,
        pause: std::time::Duration,
        timeouts: std::cell::RefCell<Vec<Option<std::time::Duration>>>,
    }
    impl Read for Trickle {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            std::thread::sleep(self.pause);
            if self.left.is_empty() {
                return Ok(0);
            }
            b[0] = self.left.remove(0);
            Ok(1)
        }
    }
    impl Write for Trickle {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            Ok(b.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl ReadTimeout for Trickle {
        fn set_read_timeout(&self, d: Option<std::time::Duration>) -> io::Result<()> {
            self.timeouts.borrow_mut().push(d);
            Ok(())
        }
    }
    fn trickle(n: usize, pause_ms: u64) -> Trickle {
        Trickle {
            left: b"x".repeat(n),
            pause: std::time::Duration::from_millis(pause_ms),
            timeouts: std::cell::RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn a_request_that_trickles_in_is_cut_off_after_the_total_time() {
        let ms = std::time::Duration::from_millis;
        let mut r = ReadDeadline::new(trickle(1000, 10), ms(100), ms(60));
        let mut b = [0u8; 1];
        let mut got = 0;
        let err = loop {
            match r.read(&mut b) {
                Ok(n) => got += n,
                Err(e) => break e,
            }
        };
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!((3..=15).contains(&got), "read {got} bytes before the cut");
        // No single read was allowed longer than the time left, nor longer than per_read.
        assert!(r
            .inner
            .timeouts
            .borrow()
            .iter()
            .all(|t| t.unwrap() <= ms(60)));
    }

    #[test]
    fn writing_ends_the_limit_so_a_slow_answer_is_not_cut() {
        let ms = std::time::Duration::from_millis;
        let mut r = ReadDeadline::new(trickle(5, 0), ms(30), ms(30));
        let mut b = [0u8; 1];
        assert_eq!(r.read(&mut b).unwrap(), 1);
        r.write_all(b"HTTP/1.1 200 OK\r\n").unwrap();
        std::thread::sleep(ms(60));
        assert_eq!(
            r.read(&mut b).unwrap(),
            1,
            "after the first write the limit is gone"
        );
    }

    fn read(s: &[u8]) -> Result<Request, ReadError> {
        read_request(&mut &s[..])
    }

    #[test]
    fn a_simple_get_and_a_post_with_a_body_are_read() {
        let r = read(b"GET /health?x=1 HTTP/1.1\r\nHost: a\r\nAuthorization: Bearer k\r\n\r\n")
            .unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("GET", "/health"));
        assert_eq!(r.header("authorization"), Some("Bearer k"));
        assert!(r.body.is_empty());
        let r = read(b"POST /v1/x HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello-extra").unwrap();
        assert_eq!(r.body, b"hello", "bytes past the length are ignored");
    }

    #[test]
    fn a_body_split_across_reads_is_assembled() {
        struct Dribble<'a>(&'a [u8]);
        impl Read for Dribble<'_> {
            fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
                let n = self.0.len().min(3).min(b.len());
                b[..n].copy_from_slice(&self.0[..n]);
                self.0 = &self.0[n..];
                Ok(n)
            }
        }
        let raw = b"POST /a HTTP/1.1\r\ncontent-length: 11\r\n\r\nhello world";
        let r = read_request(&mut Dribble(raw)).unwrap();
        assert_eq!(r.body, b"hello world");
    }

    #[test]
    fn hostile_or_broken_requests_are_refused_with_the_right_status() {
        assert_eq!(read(b""), Err(ReadError::Closed));
        let bad = |raw: &[u8]| match read(raw) {
            Err(ReadError::Bad(s, _)) => s,
            other => panic!("expected a refusal, got {other:?}"),
        };
        assert_eq!(bad(b"GET / HTTP/1.1\r\n"), 400, "never finished");
        assert_eq!(bad(b"get / HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad(b"GET http://x/ HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad(b"GET / HTTP/2\r\n\r\n"), 400);
        assert_eq!(bad(b"GET /  HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(bad(b"GET / HTTP/1.1\r\nno colon\r\n\r\n"), 400);
        assert_eq!(bad(b"GET / HTTP/1.1\r\nbad name: v\r\n\r\n"), 400);
        assert_eq!(
            bad(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
            501
        );
        assert_eq!(bad(b"POST / HTTP/1.1\r\nContent-Length: x\r\n\r\n"), 400);
        assert_eq!(
            bad(b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\na"),
            400
        );
        assert_eq!(
            bad(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"),
            413
        );
        assert_eq!(
            bad(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort"),
            400
        );
        let long = format!(
            "GET / HTTP/1.1\r\nX: {}\r\n\r\n",
            "a".repeat(MAX_HEADER + 10)
        );
        assert_eq!(bad(long.as_bytes()), 431);
        let many: String = (0..=MAX_HEADERS).map(|i| format!("H{i}: v\r\n")).collect();
        assert_eq!(bad(format!("GET / HTTP/1.1\r\n{many}\r\n").as_bytes()), 431);
    }

    #[test]
    fn responses_carry_length_and_safety_headers_and_refuse_header_injection() {
        let mut out = Vec::new();
        write_response(
            &mut out,
            401,
            "application/json",
            b"{}",
            &[
                ("WWW-Authenticate", "Bearer"),
                ("X-Bad", "a\r\nInjected: 1"),
            ],
        )
        .unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert!(s.contains("Content-Length: 2\r\n") && s.contains("Connection: close\r\n"));
        assert!(s.contains("WWW-Authenticate: Bearer\r\n") && s.contains("nosniff"));
        assert!(!s.contains("Injected"));
        assert!(s.ends_with("\r\n\r\n{}"));
    }

    #[test]
    fn server_sent_events_are_single_line_frames() {
        let mut out = Vec::new();
        write_sse_head(&mut out).unwrap();
        write_sse(&mut out, "{\"a\":1}").unwrap();
        write_sse(&mut out, "two\nlines").unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.contains("Content-Type: text/event-stream"));
        assert!(s.ends_with("data: {\"a\":1}\n\ndata: two lines\n\n"));
    }
}
