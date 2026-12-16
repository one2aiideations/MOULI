//! The `web.fetch` tool: read a page for an agent, safely.
//!
//! It is off until an operator lists, per tenant, which hosts that tenant may read. Beyond the
//! list, these rules hold for every request and cannot be switched off:
//!
//! * `https` only. Redirects are followed by hand, at most [`MAX_REDIRECTS`], and each hop is
//!   checked against the list and the address rules again.
//! * The host is resolved here, every address must be public (no loopback, private, link-local,
//!   shared, multicast or reserved range, and no cloud metadata address, also when written as
//!   an IPv4-mapped IPv6 address), and the connection goes to those checked addresses, so the
//!   name cannot resolve somewhere else between the check and the connect.
//! * Text only, [`MAX_BODY`] bytes read, [`MAX_TEXT`] bytes returned, a time limit per request.
//!
//! The ideas (resolve then check, redirects re-checked, metadata never allowed, host allow-list)
//! follow what other agent runtimes do for their fetch tools; the code is MOULI's own.

use mouli_http::{Client, Request, Url};
use mouli_interface::capability::{Application, Call, Caller, CapabilitySpec, Output, Risk};
use mouli_interface::{Error, Result};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Most redirects followed.
pub const MAX_REDIRECTS: usize = 3;
/// Most body bytes read from the server.
pub const MAX_BODY: usize = 512 * 1024;
/// Most text returned to the agent.
pub const MAX_TEXT: usize = 32 * 1024;
/// Time allowed for one fetch, redirects included.
pub const DEADLINE: Duration = Duration::from_secs(20);

/// Whether an address may be fetched from: only public unicast addresses.
#[must_use]
pub fn public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => public_v4(a),
        IpAddr::V6(a) => public_v6(a),
    }
}

fn public_v4(a: Ipv4Addr) -> bool {
    let o = a.octets();
    !(a.is_unspecified()
        || a.is_loopback()
        || a.is_private()
        || a.is_link_local() // 169.254/16, which holds the cloud metadata address
        || a.is_broadcast()
        || a.is_multicast()
        || o[0] == 0
        || (o[0] == 100 && (64..128).contains(&o[1])) // shared address space
        || (o[0] == 192 && o[1] == 0 && o[2] == 0) // protocol assignments
        || (o[0] == 192 && o[1] == 0 && o[2] == 2) // documentation
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19)) // benchmarking
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
        || o[0] >= 240) // reserved
}

fn public_v6(a: Ipv6Addr) -> bool {
    if let Some(v4) = a.to_ipv4_mapped() {
        return public_v4(v4);
    }
    let s = a.segments();
    // 64:ff9b::/96 (NAT64) carries an IPv4 address in the last 32 bits.
    if s[0] == 0x64 && s[1] == 0xff9b && s[2..6] == [0, 0, 0, 0] {
        let o = a.octets();
        return public_v4(Ipv4Addr::new(o[12], o[13], o[14], o[15]));
    }
    !(a.is_unspecified()
        || a.is_loopback()
        || a.is_multicast()
        || (s[0] & 0xfe00) == 0xfc00 // unique local
        || (s[0] & 0xffc0) == 0xfe80 // link-local
        || (s[0] & 0xffc0) == 0xfec0 // site-local (deprecated)
        || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation
        || (s[0] == 0x2002) // 6to4 can embed anything
        || s[0] == 0x0100 && s[1..4] == [0, 0, 0]) // discard-only
}

/// Whether `host` matches a pattern: an exact name, or `*.name` for any sub-domain of it.
#[must_use]
pub fn host_matches(pattern: &str, host: &str) -> bool {
    let (p, h) = (pattern.to_ascii_lowercase(), host.to_ascii_lowercase());
    match p.strip_prefix("*.") {
        Some(base) => h.len() > base.len() + 1 && h.ends_with(&format!(".{base}")),
        None => p == h,
    }
}

/// A record of every outbound web request: one line each with the time, tenant, method, host and
/// what came of it. Never the path, query or body, which can hold a secret.
pub struct Egress {
    file: Mutex<std::fs::File>,
}

impl Egress {
    /// Opens `path` for appending (created with mode 0600).
    ///
    /// # Errors
    /// When the file cannot be opened.
    pub fn open(path: &std::path::Path) -> std::io::Result<Arc<Self>> {
        use std::os::unix::fs::OpenOptionsExt;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)?;
        Ok(Arc::new(Self {
            file: Mutex::new(file),
        }))
    }

    /// Writes one line. A failure to write is reported on stderr and does not stop the request.
    pub fn record(&self, tenant: &str, method: &str, host: &str, outcome: &str) {
        let clean = |s: &str| -> String {
            s.chars()
                .map(|c| if c.is_control() || c == '\t' { '_' } else { c })
                .collect()
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let line = format!(
            "{now}\t{}\t{method}\t{}\t{}\n",
            clean(tenant),
            clean(host),
            clean(outcome)
        );
        if let Ok(mut f) = self.file.lock() {
            if let Err(e) = f.write_all(line.as_bytes()) {
                eprintln!("mouli-serve: egress log: {e}");
            }
        }
    }
}

/// The web tool and its per-tenant allow-lists.
pub struct Web {
    egress: Option<Arc<Egress>>,
    allow: BTreeMap<String, Vec<String>>,
    client: Option<Client>,
    #[cfg(test)]
    loopback_ok: bool,
}

impl Web {
    /// A web tool where each tenant may read only the listed host patterns. A tenant that is
    /// not listed (or lists nothing) cannot fetch anything.
    #[must_use]
    pub fn new(allow: BTreeMap<String, Vec<String>>) -> Self {
        Self {
            egress: None,
            allow,
            client: None,
            #[cfg(test)]
            loopback_ok: false,
        }
    }

    /// Reads an allow-list: one `tenant host-pattern` pair per line; blank lines and lines
    /// starting with `#` are ignored.
    ///
    /// # Errors
    /// A line that is not two words.
    pub fn parse_allow(text: &str) -> std::result::Result<BTreeMap<String, Vec<String>>, String> {
        let mut m: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut w = line.split_whitespace();
            match (w.next(), w.next(), w.next()) {
                (Some(t), Some(h), None) => m.entry(t.to_string()).or_default().push(h.to_string()),
                _ => return Err(format!("line {}: expected `tenant host-pattern`", i + 1)),
            }
        }
        Ok(m)
    }

    /// The same, and every request is written to `log`.
    #[must_use]
    pub fn with_egress(mut self, log: Arc<Egress>) -> Self {
        self.egress = Some(log);
        self
    }

    fn note(&self, tenant: &str, method: &str, url: &Url, outcome: &str) {
        if let Some(log) = &self.egress {
            log.record(tenant, method, &url.host, outcome);
        }
    }

    /// A tool that reads from `http://127.0.0.1` too, for tests with a local server.
    #[cfg(test)]
    pub(crate) fn loopback(mut self) -> Self {
        self.loopback_ok = true;
        self
    }

    fn allowed(&self, tenant: &str, host: &str) -> bool {
        self.allow
            .get(tenant)
            .is_some_and(|l| l.iter().any(|p| host_matches(p, host)))
    }

    fn client(&mut self) -> Result<&Client> {
        if self.client.is_none() {
            let mut c = Client::system()
                .map_err(|e| Error::Handler(format!("web: no trust store: {e:?}")))?;
            c.connect_timeout = Duration::from_secs(8);
            c.io_timeout = Duration::from_secs(10);
            self.client = Some(c);
        }
        self.client
            .as_ref()
            .ok_or_else(|| Error::Handler("web: no client".into()))
    }

    /// Resolves `url`'s host and returns its addresses, all of which must be public.
    fn vet(&self, url: &Url) -> Result<Vec<SocketAddr>> {
        let addrs: Vec<SocketAddr> = (url.host.as_str(), url.port)
            .to_socket_addrs()
            .map_err(|_| Error::Handler("web: the host could not be found".into()))?
            .collect();
        if addrs.is_empty() {
            return Err(Error::Handler("web: the host could not be found".into()));
        }
        #[cfg(test)]
        if self.loopback_ok {
            return Ok(addrs);
        }
        if addrs.iter().any(|a| !public_ip(a.ip())) {
            return Err(Error::Invalid(
                "web: that host is on a private or reserved address".into(),
            ));
        }
        Ok(addrs)
    }

    fn fetch(&mut self, tenant: &str, start: &str) -> Result<String> {
        let (body, _, html) = self.get(tenant, start)?;
        let text = if html { html_to_text(&body) } else { body };
        Ok(clip(&text, MAX_TEXT))
    }

    /// Everything `fetch` checks, but returns the page as it came: the text, the address it
    /// finally came from, and whether it is HTML.
    pub(crate) fn get(&mut self, tenant: &str, start: &str) -> Result<(String, Url, bool)> {
        self.get_with(tenant, start, None)
    }

    /// As [`Web::get`], and with `post` (content type and body) the first request is a POST. A
    /// redirect after it is followed with GET; one that would send the form again is refused.
    pub(crate) fn get_with(
        &mut self,
        tenant: &str,
        start: &str,
        mut post: Option<(String, Vec<u8>)>,
    ) -> Result<(String, Url, bool)> {
        let started = Instant::now();
        let mut url =
            Url::parse(start).map_err(|_| Error::Invalid("web: not a usable URL".into()))?;
        for hop in 0..=MAX_REDIRECTS {
            #[cfg(test)]
            let plain_ok = self.loopback_ok;
            #[cfg(not(test))]
            let plain_ok = false;
            let method = if post.is_some() { "POST" } else { "GET" };
            if url.scheme != mouli_http::Scheme::Https && !plain_ok {
                self.note(tenant, method, &url, "refused: not https");
                return Err(Error::Invalid(
                    "web: only https addresses can be fetched".into(),
                ));
            }
            if !self.allowed(tenant, &url.host) {
                self.note(tenant, method, &url, "refused: not on the list");
                return Err(Error::Invalid(format!(
                    "web: {} is not on this tenant's list",
                    url.host
                )));
            }
            let addrs = match self.vet(&url) {
                Ok(a) => a,
                Err(e) => {
                    self.note(tenant, method, &url, "refused: address");
                    return Err(e);
                }
            };
            if started.elapsed() > DEADLINE {
                self.note(tenant, method, &url, "refused: too slow");
                return Err(Error::Limit("web: took too long".into()));
            }
            let req = match &post {
                Some((kind, body)) => Request::post(url.clone(), kind, body.clone()),
                None => Request::get(url.clone()),
            }
            .header("User-Agent", "mouli-serve")
            .header("Accept", "text/*, application/json");
            let sent = self.client()?.request_to(&req, &addrs);
            let mut resp = match sent {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("mouli-serve: web: {e:?}");
                    self.note(tenant, method, &url, "failed");
                    return Err(Error::Handler("web: the request failed".into()));
                }
            };
            self.note(tenant, method, &url, &resp.status.to_string());
            if (300..400).contains(&resp.status) {
                let Some(loc) = resp.header("location").map(str::to_string) else {
                    return Err(Error::Handler("web: a redirect without a place".into()));
                };
                if hop == MAX_REDIRECTS {
                    return Err(Error::Limit("web: too many redirects".into()));
                }
                if post.is_some() {
                    if matches!(resp.status, 307 | 308) {
                        return Err(Error::Invalid(
                            "web: the server asked for the form to be sent again elsewhere".into(),
                        ));
                    }
                    post = None;
                }
                url = resolve(&url, &loc)
                    .ok_or_else(|| Error::Invalid("web: the redirect is not usable".into()))?;
                continue;
            }
            if resp.status != 200 {
                return Err(Error::Handler(format!(
                    "web: the server said {}",
                    resp.status
                )));
            }
            let kind = resp
                .header("content-type")
                .unwrap_or("")
                .to_ascii_lowercase();
            let textual = kind.is_empty()
                || kind.starts_with("text/")
                || kind.contains("json")
                || kind.contains("xml");
            if !textual {
                return Err(Error::Invalid("web: that is not a text page".into()));
            }
            let mut body = Vec::new();
            let cap = u64::try_from(MAX_BODY).unwrap_or(u64::MAX);
            (&mut resp.body)
                .take(cap)
                .read_to_end(&mut body)
                .map_err(|_| Error::Handler("web: the page could not be read".into()))?;
            let text = String::from_utf8_lossy(&body).into_owned();
            return Ok((text, url, kind.contains("html")));
        }
        Err(Error::Limit("web: too many redirects".into()))
    }
}

/// The URL a `Location` header points at, relative to `base`.
pub(crate) fn resolve(base: &Url, loc: &str) -> Option<Url> {
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Url::parse(loc).ok();
    }
    if loc.starts_with('/') && !loc.starts_with("//") {
        let scheme = if base.scheme == mouli_http::Scheme::Https {
            "https"
        } else {
            "http"
        };
        return Url::parse(&format!("{scheme}://{}:{}{loc}", base.host, base.port)).ok();
    }
    None
}

fn clip(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n[cut at {max} bytes]", &s[..end])
}

/// A plain-text version of a page: scripts, styles and tags removed, a few entities decoded,
/// white space collapsed.
#[must_use]
pub fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 2);
    let (mut i, bytes) = (0, html.as_bytes());
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let skip = ["script", "style"].iter().find_map(|t| {
                lower[i + 1..].starts_with(t).then(|| {
                    lower[i..]
                        .find(&format!("</{t}"))
                        .map_or(bytes.len(), |p| i + p)
                })
            });
            let from = skip.unwrap_or(i);
            match html[from..].find('>') {
                Some(p) => {
                    i = from + p + 1;
                    out.push(' ');
                }
                None => break,
            }
        } else {
            let c = html[i..].chars().next().unwrap_or(' ');
            out.push(c);
            i += c.len_utf8();
        }
    }
    let out = out
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Application for Web {
    fn name(&self) -> &str {
        "web"
    }

    fn capabilities(&self) -> Vec<CapabilitySpec> {
        vec![CapabilitySpec::new(
            "web.fetch",
            "Read a web page (https, allow-listed hosts only)",
            Risk::Write,
        )
        .requires(&["url"])]
    }

    fn invoke(&mut self, _call: &Call) -> Result<Output> {
        Err(Error::Handler("web needs to know the caller".into()))
    }

    fn invoke_as(&mut self, who: &Caller<'_>, call: &Call) -> Result<Output> {
        if call.capability != "web.fetch" {
            return Err(Error::NotFound(format!("capability {}", call.capability)));
        }
        let url = call.args.get("url").map_or("", String::as_str);
        let text = self.fetch(who.tenant, url)?;
        Ok(Output {
            text,
            artifacts: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    fn ip(s: &str) -> bool {
        public_ip(s.parse().unwrap())
    }

    #[test]
    fn only_public_addresses_pass() {
        for ok in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2606:4700:4700::1111",
        ] {
            assert!(ip(ok), "{ok}");
        }
        for bad in [
            "127.0.0.1",
            "0.0.0.0",
            "10.1.2.3",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "240.0.0.1",
            "198.18.0.1",
            "192.0.2.1",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "fd12::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "2001:db8::1",
            "2002:7f00:1::",
        ] {
            assert!(!ip(bad), "{bad}");
        }
        assert!(ip("172.32.0.1"), "172.32 is public");
    }

    #[test]
    fn host_patterns() {
        assert!(host_matches("example.com", "EXAMPLE.com"));
        assert!(!host_matches("example.com", "www.example.com"));
        assert!(host_matches("*.example.com", "www.example.com"));
        assert!(host_matches("*.example.com", "a.b.example.com"));
        assert!(!host_matches("*.example.com", "example.com"));
        assert!(!host_matches("*.example.com", "badexample.com"));
    }

    #[test]
    fn the_allow_list_parses_and_rejects_junk() {
        let m = Web::parse_allow("# c\n\nacme docs.rs\nacme *.rust-lang.org\nbeta example.com\n")
            .unwrap();
        assert_eq!(m["acme"].len(), 2);
        assert_eq!(m["beta"], ["example.com"]);
        assert!(Web::parse_allow("acme").is_err());
        assert!(Web::parse_allow("a b c").is_err());
    }

    #[test]
    fn nothing_is_fetchable_by_default_or_across_tenants() {
        let mut w = Web::new(BTreeMap::new());
        assert!(w.fetch("acme", "https://example.com/").is_err());
        let mut w = Web::new(Web::parse_allow("acme example.com").unwrap());
        let e = w
            .fetch("beta", "https://example.com/")
            .unwrap_err()
            .to_string();
        assert!(e.contains("not on this tenant's list"), "{e}");
        let e = w
            .fetch("acme", "http://example.com/")
            .unwrap_err()
            .to_string();
        assert!(e.contains("only https"), "{e}");
        assert!(w.fetch("acme", "not a url").is_err());
    }

    #[test]
    fn an_allow_listed_name_still_cannot_reach_a_private_address() {
        // localhost resolves to loopback; listing it must not help.
        let mut w = Web::new(Web::parse_allow("acme localhost\nacme 127.0.0.1").unwrap());
        for u in ["https://localhost/", "https://127.0.0.1/", "https://[::1]/"] {
            assert!(w.fetch("acme", u).is_err(), "{u}");
        }
        let e = w
            .fetch("acme", "https://localhost/")
            .unwrap_err()
            .to_string();
        assert!(e.contains("private or reserved"), "{e}");
    }

    #[test]
    fn redirects_resolve_and_only_to_usable_places() {
        let base = Url::parse("https://example.com/a/b").unwrap();
        assert_eq!(resolve(&base, "/x?y=1").unwrap().path, "/x?y=1");
        assert_eq!(
            resolve(&base, "https://other.org/z").unwrap().host,
            "other.org"
        );
        assert!(resolve(&base, "//evil.test/").is_none());
        assert!(resolve(&base, "relative").is_none());
        assert!(resolve(&base, "ftp://x/").is_none());
    }

    #[test]
    fn html_becomes_text() {
        let t = html_to_text(
            "<html><head><style>p{x:y}</style><script>alert(1)</script></head>\
             <body><h1>Hi &amp; bye</h1><p>a&nbsp;b</p></body></html>",
        );
        assert_eq!(t, "Hi & bye a b");
        assert_eq!(html_to_text("a < b"), "a");
        assert_eq!(clip("héllo", 2), "h\n[cut at 2 bytes]");
    }

    /// A one-shot local server answering each connection with the next canned response.
    fn serve(responses: Vec<String>) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for r in responses {
                let Ok((mut s, _)) = l.accept() else { return };
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                let _ = s.write_all(r.as_bytes());
            }
        });
        port
    }

    fn reply(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn local(allow: &str) -> Web {
        let mut w = Web::new(Web::parse_allow(allow).unwrap());
        w.loopback_ok = true;
        w
    }

    #[test]
    fn a_page_is_fetched_followed_and_trimmed() {
        let port = serve(vec![
            reply("302 Found", "Location: /page\r\n", ""),
            reply(
                "200 OK",
                "Content-Type: text/html\r\n",
                "<p>hello <b>world</b></p>",
            ),
        ]);
        let mut w = local("acme 127.0.0.1");
        let t = w
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap();
        assert_eq!(t, "hello world");
    }

    #[test]
    fn a_redirect_to_an_unlisted_host_is_refused() {
        let port = serve(vec![reply(
            "301 Moved",
            "Location: https://evil.test/\r\n",
            "",
        )]);
        let mut w = local("acme 127.0.0.1");
        let e = w
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("evil.test is not on this tenant's list"), "{e}");
    }

    #[test]
    fn redirect_loops_binary_pages_and_errors_are_refused() {
        let loops = (0..=MAX_REDIRECTS + 1)
            .map(|_| reply("302 Found", "Location: /again\r\n", ""))
            .collect();
        let port = serve(loops);
        let e = local("acme 127.0.0.1")
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("too many redirects"), "{e}");
        let port = serve(vec![reply("200 OK", "Content-Type: image/png\r\n", "xx")]);
        assert!(local("acme 127.0.0.1")
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap_err()
            .to_string()
            .contains("not a text page"));
        let port = serve(vec![reply("404 Not Found", "", "no")]);
        assert!(local("acme 127.0.0.1")
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap_err()
            .to_string()
            .contains("404"));
    }

    #[test]
    fn a_huge_page_is_cut() {
        let big = "a ".repeat(MAX_TEXT);
        let port = serve(vec![reply("200 OK", "Content-Type: text/plain\r\n", &big)]);
        let t = local("acme 127.0.0.1")
            .fetch("acme", &format!("http://127.0.0.1:{port}/"))
            .unwrap();
        assert!(t.len() < MAX_TEXT + 40 && t.contains("[cut at"));
    }

    #[test]
    fn every_request_is_logged_with_its_host_and_result_but_never_its_path() {
        let dir = std::env::temp_dir().join(format!("mouli-egress-{}", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        let log = Egress::open(&dir).unwrap();
        let port = serve(vec![
            reply("302 Found", "Location: /secret/path?token=abc\r\n", ""),
            reply("200 OK", "Content-Type: text/html\r\n", "<p>hi</p>"),
        ]);
        let mut w = local("acme 127.0.0.1").with_egress(Arc::clone(&log));
        w.fetch(
            "acme",
            &format!("http://127.0.0.1:{port}/start?key=hunter2"),
        )
        .unwrap();
        assert!(w.fetch("acme", "https://evil.test/x").is_err());
        assert!(w
            .fetch("beta", &format!("http://127.0.0.1:{port}/"))
            .is_err());
        let text = std::fs::read_to_string(&dir).unwrap();
        let _ = std::fs::remove_file(&dir);
        let rows: Vec<Vec<&str>> = text.lines().map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 4, "{text}");
        let cols = |i: usize| (rows[i][1], rows[i][2], rows[i][3], rows[i][4]);
        assert_eq!(cols(0), ("acme", "GET", "127.0.0.1", "302"));
        assert_eq!(cols(1), ("acme", "GET", "127.0.0.1", "200"));
        assert_eq!(
            cols(2),
            ("acme", "GET", "evil.test", "refused: not on the list")
        );
        assert_eq!(
            cols(3),
            ("beta", "GET", "127.0.0.1", "refused: not on the list")
        );
        assert!(!text.contains("hunter2") && !text.contains("token") && !text.contains("/start"));
    }
}
