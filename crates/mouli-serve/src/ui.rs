//! The built-in chat page served at `GET /`: one self-contained page (no outside files, no
//! tracking) for trying a model from a browser. It asks for an API key, keeps it in the tab's
//! session storage only, lists the models, and streams answers from `/v1/chat/completions`.
//! Model text is put on the page as text, never as HTML.
//!
//! The page is locked down with a Content-Security-Policy that allows exactly its own script and
//! style (by hash) and connections back to the same server.

use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const HTML: &str = include_str!("../assets/chat.html");
const JS: &str = include_str!("../assets/chat.js");

fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn hash_of(text: &str) -> String {
    format!("'sha256-{}'", base64(&Sha256::digest(text.as_bytes())))
}

/// Text between `<tag>` and `</tag>`.
fn inside<'a>(html: &'a str, tag: &str) -> &'a str {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let a = html.find(&open).map_or(0, |i| i + open.len());
    let b = html[a..].find(&close).map_or(html.len(), |i| a + i);
    &html[a..b]
}

/// The page and the Content-Security-Policy that goes with it.
pub fn page() -> &'static (String, String) {
    static P: OnceLock<(String, String)> = OnceLock::new();
    P.get_or_init(|| {
        let html = HTML.replace("/*JS*/", JS);
        let csp = format!(
            "default-src 'none'; script-src {}; style-src {}; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            hash_of(inside(&html, "script")),
            hash_of(inside(&html, "style")),
        );
        (html, csp)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_known_values() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn the_page_is_whole_and_its_policy_names_its_own_script() {
        let (html, csp) = page();
        assert!(html.contains("<script>") && !html.contains("/*JS*/") && html.contains("api("));
        assert!(
            csp.contains(&hash_of(inside(html, "script"))) && csp.contains("connect-src 'self'")
        );
        // No outside loads, and model text never goes through innerHTML.
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(!html.contains("innerHTML") && !html.contains("eval("));
    }
}
