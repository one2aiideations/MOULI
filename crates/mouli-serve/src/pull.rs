//! `mouli-serve pull`: fetch a `.gguf` model into the models folder.
//!
//! `pull OWNER/REPO/FILE.gguf` reads from Hugging Face; `pull https://host/path/FILE.gguf` from any
//! https address. The download goes to `FILE.gguf.part` and is renamed only when it is complete,
//! so a half-finished file is never served; an interrupted pull resumes where it stopped. When
//! the server states the file's SHA-256 (Hugging Face does, for large files) the download is
//! checked against it. Nothing is sent but the request itself: no keys, no cookies.

use mouli_http::{Client, Request, Url};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAX_REDIRECTS: usize = 5;

/// The address and the file name a spec stands for.
///
/// # Errors
/// When the spec is neither `OWNER/REPO/FILE.gguf` nor an https address, or names a file that
/// is not a plain `.gguf` file name.
pub fn resolve_spec(spec: &str) -> Result<(String, String), String> {
    let (url, last) = if spec.starts_with("https://") || spec.starts_with("http://") {
        let path = spec.split(['?', '#']).next().unwrap_or(spec);
        (
            spec.to_string(),
            path.rsplit('/').next().unwrap_or("").to_string(),
        )
    } else {
        let parts: Vec<&str> = spec.split('/').collect();
        if parts.len() < 3
            || parts
                .iter()
                .any(|p| p.is_empty() || *p == ".." || *p == ".")
        {
            return Err("give OWNER/REPO/FILE.gguf or an https address".into());
        }
        let url = format!(
            "https://huggingface.co/{}/{}/resolve/main/{}",
            parts[0],
            parts[1],
            parts[2..].join("/")
        );
        (url, parts[parts.len() - 1].to_string())
    };
    let ok = last.len() > 5
        && last.len() <= 200
        && last.to_ascii_lowercase().ends_with(".gguf")
        && !last.starts_with('.')
        && last
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !ok {
        return Err(
            "the file must be a .gguf file with a plain name (letters, digits, . _ -)".into(),
        );
    }
    Ok((url, last))
}

/// `Some(hex)` if `etag` is a quoted or bare SHA-256.
fn sha_from_etag(etag: &str) -> Option<String> {
    let t = etag.trim().trim_start_matches("W/").trim_matches('"');
    (t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit())).then(|| t.to_ascii_lowercase())
}

fn sha_of_file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Downloads `spec` into `dir`, calling `progress(done, total)` as bytes arrive. Gives the path of
/// the finished file.
///
/// # Errors
/// A message when the spec is wrong, the file exists, the server refuses or fails, the checksum
/// differs, or the file is not a GGUF file.
pub fn pull(
    client: &Client,
    spec: &str,
    dir: &Path,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<PathBuf, String> {
    let (start, name) = resolve_spec(spec)?;
    let dest = dir.join(&name);
    if dest.exists() {
        return Err(format!("{} is already there", dest.display()));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let part = dir.join(format!("{name}.part"));
    let have = std::fs::metadata(&part).map_or(0, |m| m.len());
    let mut url = Url::parse(&start).map_err(|_| "not a usable address".to_string())?;
    for hop in 0..=MAX_REDIRECTS {
        let mut req = Request::get(url.clone()).header("User-Agent", "mouli-serve");
        if have > 0 {
            req = req.header("Range", &format!("bytes={have}-"));
        }
        let mut resp = client
            .request(&req)
            .map_err(|e| format!("the request failed: {e:?}"))?;
        if (300..400).contains(&resp.status) {
            let loc = resp
                .header("location")
                .ok_or("a redirect without a place")?
                .to_string();
            if hop == MAX_REDIRECTS {
                return Err("too many redirects".into());
            }
            url = crate::web::resolve(&url, &loc).ok_or("the redirect is not usable")?;
            continue;
        }
        // 416: the .part is already everything (or more than) the file; start over.
        if resp.status == 416 {
            let _ = std::fs::remove_file(&part);
            return pull(client, spec, dir, progress);
        }
        if resp.status != 200 && resp.status != 206 {
            return Err(format!("the server said {}", resp.status));
        }
        let resumed = resp.status == 206 && have > 0;
        let expect_sha = resp.header("x-linked-etag").and_then(sha_from_etag);
        let len: Option<u64> = resp.header("content-length").and_then(|v| v.parse().ok());
        let total = len.map(|l| l + if resumed { have } else { 0 });
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(!resumed)
            .open(&part)
            .map_err(|e| format!("{}: {e}", part.display()))?;
        let mut done = if resumed { have } else { 0 };
        if resumed {
            out.seek(SeekFrom::Start(done)).map_err(|e| e.to_string())?;
        }
        let mut buf = vec![0u8; 1 << 20];
        let mut last_report = std::time::Instant::now();
        loop {
            let n = resp.body.read(&mut buf).map_err(|e| {
                format!("the download broke off: {e} (run the same command to resume)")
            })?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("{}: {e}", part.display()))?;
            done += n as u64;
            if last_report.elapsed() > std::time::Duration::from_millis(500) {
                progress(done, total);
                last_report = std::time::Instant::now();
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        drop(out);
        progress(done, total);
        if let Some(t) = total {
            if done != t {
                return Err(format!(
                    "the download stopped at {done} of {t} bytes (run the same command to resume)"
                ));
            }
        }
        let mut magic = [0u8; 4];
        std::fs::File::open(&part)
            .and_then(|mut f| f.read_exact(&mut magic))
            .map_err(|e| format!("{}: {e}", part.display()))?;
        if &magic != b"GGUF" {
            let _ = std::fs::remove_file(&part);
            return Err("that is not a GGUF file (removed)".into());
        }
        if let Some(want) = expect_sha {
            let got = sha_of_file(&part).map_err(|e| e.to_string())?;
            if got != want {
                let _ = std::fs::remove_file(&part);
                return Err("the checksum does not match what the server stated (removed)".into());
            }
        }
        std::fs::rename(&part, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
        return Ok(dest);
    }
    Err("too many redirects".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    #[test]
    fn specs_become_addresses_and_unsafe_names_are_refused() {
        let (u, f) =
            resolve_spec("bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
                .unwrap();
        assert_eq!(u, "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf");
        assert_eq!(f, "Llama-3.2-1B-Instruct-Q4_K_M.gguf");
        assert_eq!(
            resolve_spec("https://example.org/x/model.GGUF?download=1")
                .unwrap()
                .1,
            "model.GGUF"
        );
        for bad in [
            "model.gguf",
            "a/b",
            "a/b/model.bin",
            "a/b/../c.gguf",
            "a/b/.hidden.gguf",
            "https://x/y/evil name.gguf",
            "https://x/y/.gguf",
            "a//c.gguf",
        ] {
            assert!(resolve_spec(bad).is_err(), "{bad}");
        }
        assert_eq!(
            sha_from_etag(&format!("\"{}\"", "ab".repeat(32))),
            Some("ab".repeat(32))
        );
        assert_eq!(sha_from_etag("\"abc123\""), None);
    }

    /// A one-file HTTP server on loopback that understands `Range: bytes=N-`; `cut` ends the first
    /// response early, the way a dropped connection would.
    fn serve(
        body: Vec<u8>,
        etag: Option<String>,
        cut: Option<usize>,
    ) -> (String, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let h = std::thread::spawn(move || {
            let mut first = true;
            for s in l.incoming().take(3) {
                let Ok(mut s) = s else { return };
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut from = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        from = v.trim().trim_end_matches('-').parse().unwrap_or(0);
                    }
                }
                let part = &body[from.min(body.len())..];
                let status = if from > 0 {
                    "206 Partial Content"
                } else {
                    "200 OK"
                };
                let mut head = format!(
                    "HTTP/1.1 {status}\\r\\nContent-Length: {}\\r\\nConnection: close\\r\\n",
                    part.len()
                )
                .replace("\\r\\n", "\r\n");
                if let Some(e) = &etag {
                    head.push_str(&format!("x-linked-etag: \"{e}\"\r\n"));
                }
                head.push_str("\r\n");
                let _ = s.write_all(head.as_bytes());
                let send = if first {
                    cut.map_or(part.len(), |c| c.min(part.len()))
                } else {
                    part.len()
                };
                let _ = s.write_all(&part[..send]);
                first = false;
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), h)
    }

    fn model_bytes(n: usize) -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend((0..n).map(|i| (i % 251) as u8));
        v
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mouli-pull-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn client() -> Client {
        Client::system().expect("the system certificates")
    }

    #[test]
    fn a_file_downloads_checks_its_checksum_and_appears_only_when_whole() {
        let body = model_bytes(300_000);
        let sha: String = Sha256::digest(&body)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let (base, h) = serve(body.clone(), Some(sha), None);
        let dir = tmp("ok");
        let mut seen = 0;
        let p = pull(
            &client(),
            &format!("{base}/m/tiny.gguf"),
            &dir,
            &mut |d, _| seen = d,
        )
        .unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), body);
        assert_eq!(seen, body.len() as u64);
        assert!(!dir.join("tiny.gguf.part").exists());
        // Asking again does not download again.
        assert!(pull(
            &client(),
            &format!("{base}/m/tiny.gguf"),
            &dir,
            &mut |_, _| {}
        )
        .unwrap_err()
        .contains("already"));
        drop(h);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_broken_download_resumes_and_a_wrong_checksum_or_format_is_refused() {
        let body = model_bytes(500_000);
        let sha: String = Sha256::digest(&body)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let (base, _h) = serve(body.clone(), Some(sha), Some(120_000));
        let dir = tmp("resume");
        let url = format!("{base}/m/tiny.gguf");
        let e = pull(&client(), &url, &dir, &mut |_, _| {}).unwrap_err();
        assert!(e.contains("resume") || e.contains("stopped"), "{e}");
        assert!(!dir.join("tiny.gguf").exists());
        assert_eq!(
            std::fs::metadata(dir.join("tiny.gguf.part")).unwrap().len(),
            120_000
        );
        let p = pull(&client(), &url, &dir, &mut |_, _| {}).unwrap();
        assert_eq!(std::fs::read(p).unwrap(), body);
        let _ = std::fs::remove_dir_all(&dir);

        let (base, _h) = serve(body.clone(), Some("0".repeat(64)), None);
        let dir = tmp("badsum");
        let e = pull(
            &client(),
            &format!("{base}/m/tiny.gguf"),
            &dir,
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(e.contains("checksum"), "{e}");
        assert!(!dir.join("tiny.gguf").exists() && !dir.join("tiny.gguf.part").exists());
        let _ = std::fs::remove_dir_all(&dir);

        let (base, _h) = serve(b"<html>not a model</html>".to_vec(), None, None);
        let dir = tmp("notgguf");
        let e = pull(
            &client(),
            &format!("{base}/m/tiny.gguf"),
            &dir,
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(e.contains("GGUF"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
