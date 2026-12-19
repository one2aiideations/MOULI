//! `mouli-serve archive`: an offline copy of whole model repositories.
//!
//! [`pull`](crate::pull) fetches one `.gguf` file. An archive keeps everything a model needs on a
//! machine without the internet: every file of a Hugging Face repository, or those whose name
//! contains a pattern (`Q4_K_M`), saved under `DIR/OWNER__REPO/` with the repository's own
//! folders, and listed in `DIR/catalog.json` once complete. A built-in list ([`built_in`]) names
//! models that suit an 8 GB GPU, a 32 GB machine, large archives, speech (Indic voices included),
//! vision and OCR; any other repository can be named too.
//!
//! Downloads go to `FILE.part` and are renamed only when complete, so a half-finished file never
//! looks finished. Stopping (Ctrl-C) loses nothing: the next run resumes each file where it stopped.
//! A large new file is fetched over several connections at once ([`STREAMS`]), each range into its
//! own `FILE.part.N`; dropped connections are retried with growing pauses, and a server asking to
//! slow down (429) is waited for. When the repository states a file's SHA-256 (Hugging Face does for
//! large files) the finished file is checked against it.
//!
//! A token for gated repositories is sent only to the Hugging Face host itself, never along a
//! redirect to a download server, and is never shown.

use crate::web::resolve;
use mouli_http::{Client, Request, Response, Url};
use mouli_systems::gateway::json::{self, Value};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Where repositories are read from.
pub const HF: &str = "https://huggingface.co";
/// Connections used at once for one large file.
pub const STREAMS: usize = 4;
/// Files smaller than this use one connection.
pub const PARALLEL_MIN_BYTES: u64 = 64 << 20;
/// The name of the list of finished archives in the archive folder.
pub const CATALOG: &str = "catalog.json";

const MAX_REDIRECTS: usize = 5;
const RETRIES: u32 = 5;
const MAX_FILES: usize = 20_000;
const MAX_LISTING_BYTES: u64 = 64 << 20;

/// One model of the list: a repository and which of its files to keep.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    /// What people call it.
    pub name: String,
    /// `OWNER/REPO` on Hugging Face.
    pub repo: String,
    /// About how many GB the chosen files take (0 when unknown).
    pub est_gb: f64,
    /// Keep files whose path contains this (any case); empty keeps every file.
    pub pattern: String,
}

const BUILT_IN: &[(&str, &str, f64, &str)] = &[
    // Fast on an 8 GB GPU.
    ("Qwen3 8B (Q4_K_M)", "Qwen/Qwen3-8B-GGUF", 5.0, "Q4_K_M"),
    ("Phi-4 14B (Q4_K_M)", "bartowski/phi-4-GGUF", 9.0, "Q4_K_M"),
    (
        "Gemma 3 12B (Q4_K_M)",
        "bartowski/google_gemma-3-12b-it-GGUF",
        7.3,
        "Q4_K_M",
    ),
    (
        "DeepSeek-R1-Distill-Qwen-14B (Q4_K_M)",
        "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        9.0,
        "Q4_K_M",
    ),
    // GPU and 32 GB of memory together.
    (
        "Gemma 3 27B (Q4_K_M)",
        "bartowski/google_gemma-3-27b-it-GGUF",
        16.5,
        "Q4_K_M",
    ),
    (
        "Qwen3 30B-A3B MoE (Q4_K_M)",
        "Qwen/Qwen3-30B-A3B-GGUF",
        18.5,
        "Q4_K_M",
    ),
    (
        "Mistral Small 3.1 24B (Q4_K_M)",
        "bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF",
        14.5,
        "Q4_K_M",
    ),
    (
        "gpt-oss-20b (Q4_K_M)",
        "unsloth/gpt-oss-20b-GGUF",
        12.5,
        "Q4_K_M",
    ),
    // Large archives.
    (
        "Qwen3 235B-A22B (Q4_K_M)",
        "unsloth/Qwen3-235B-A22B-GGUF",
        142.0,
        "Q4_K_M",
    ),
    (
        "Llama 4 Scout 109B (Q4_K_M)",
        "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF",
        65.0,
        "Q4_K_M",
    ),
    (
        "DeepSeek-R1 671B (UD-Q2_K_XL)",
        "unsloth/DeepSeek-R1-GGUF",
        212.0,
        "UD-Q2_K_XL",
    ),
    (
        "DeepSeek-V3 671B (UD-Q4_K_XL)",
        "unsloth/DeepSeek-V3-0324-GGUF",
        378.0,
        "UD-Q4_K_XL",
    ),
    (
        "FLUX.1 Schnell (image, Q8)",
        "city96/FLUX.1-schnell-gguf",
        12.7,
        "Q8_0",
    ),
    // Speech out.
    ("Kokoro-82M (Apache 2.0)", "hexgrad/Kokoro-82M", 0.35, ""),
    (
        "Qwen3-TTS 0.6B Base (Apache 2.0)",
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        1.8,
        "",
    ),
    (
        "Qwen3-TTS 1.7B Base (Apache 2.0)",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        3.8,
        "",
    ),
    (
        "Qwen3-TTS 1.7B CustomVoice (Apache 2.0)",
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        3.8,
        "",
    ),
    (
        "Orpheus TTS 3B (Apache 2.0)",
        "canopylabs/orpheus-3b-0.1-ft",
        6.5,
        "",
    ),
    ("Dia 1.6B (Apache 2.0)", "nari-labs/Dia-1.6B", 3.5, ""),
    (
        "Zonos v0.1 Hybrid 1.6B (Apache 2.0)",
        "Zyphra/Zonos-v0.1-hybrid",
        3.5,
        "",
    ),
    (
        "Voxtral 4B TTS 2603 (CC BY-NC 4.0)",
        "mistralai/Voxtral-4B-TTS-2603",
        8.0,
        "",
    ),
    ("Piper voices (en_US)", "rhasspy/piper-voices", 1.5, "en_US"),
    ("Pocket TTS 100M (Kyutai)", "kyutai/pocket-tts", 0.4, ""),
    ("Coqui XTTS-v2 (non-commercial)", "coqui/XTTS-v2", 2.0, ""),
    // Indian languages.
    (
        "Indic-Speak, 22 Indic languages (gated)",
        "bodhan-ai/indic-speak",
        2.5,
        "",
    ),
    (
        "AI4Bharat Indic Parler-TTS (Apache 2.0)",
        "ai4bharat/indic-parler-tts",
        3.7,
        "",
    ),
    (
        "AI4Bharat IndicF5 (MIT, gated)",
        "ai4bharat/IndicF5",
        1.6,
        "",
    ),
    (
        "AI4Bharat IndicConformer 600M (speech to text, MIT)",
        "ai4bharat/indic-conformer-600m-multilingual",
        2.4,
        "",
    ),
    ("Piper voices (hi_IN)", "rhasspy/piper-voices", 0.4, "hi_IN"),
    // Vision, audio and speech to text.
    (
        "Qwen2.5-Omni-7B (audio, vision, text)",
        "Qwen/Qwen2.5-Omni-7B",
        16.0,
        "",
    ),
    (
        "Qwen2.5-VL-3B Instruct (vision, OCR)",
        "Qwen/Qwen2.5-VL-3B-Instruct",
        7.5,
        "",
    ),
    (
        "Qwen2.5-VL-7B Instruct (vision, OCR)",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        16.5,
        "",
    ),
    (
        "Gemma 3 4B IT (Q4_K_M)",
        "bartowski/google_gemma-3-4b-it-GGUF",
        2.6,
        "Q4_K_M",
    ),
    (
        "Whisper Large-v3 (speech to text)",
        "openai/whisper-large-v3",
        3.1,
        "",
    ),
    (
        "Whisper Large-v3-Turbo (speech to text)",
        "openai/whisper-large-v3-turbo",
        1.6,
        "",
    ),
    // OCR and documents.
    ("LightOnOCR-1B", "lightonai/LightOnOCR-1B-1025", 2.1, ""),
    ("Surya OCR detection", "vikp/surya_det3", 0.5, ""),
];

/// The built-in list.
#[must_use]
pub fn built_in() -> Vec<Model> {
    BUILT_IN
        .iter()
        .map(|&(name, repo, est_gb, pattern)| Model {
            name: name.into(),
            repo: repo.into(),
            est_gb,
            pattern: pattern.into(),
        })
        .collect()
}

/// Size groups, by the estimated size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Under 5 GB.
    Small,
    /// 5 to 20 GB.
    Medium,
    /// 20 to 100 GB.
    Large,
    /// 100 GB and more.
    Huge,
}

impl Tier {
    /// The group a size falls in.
    #[must_use]
    pub fn of(gb: f64) -> Tier {
        if gb < 5.0 {
            Tier::Small
        } else if gb < 20.0 {
            Tier::Medium
        } else if gb < 100.0 {
            Tier::Large
        } else {
            Tier::Huge
        }
    }

    /// `small`, `medium`, `large` or `huge`.
    #[must_use]
    pub fn parse(s: &str) -> Option<Tier> {
        match s.to_ascii_lowercase().as_str() {
            "small" => Some(Tier::Small),
            "medium" => Some(Tier::Medium),
            "large" => Some(Tier::Large),
            "huge" | "xl" => Some(Tier::Huge),
            _ => None,
        }
    }

    /// How the group is shown.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Tier::Small => "small (<5 GB)",
            Tier::Medium => "medium (5-20 GB)",
            Tier::Large => "large (20-100 GB)",
            Tier::Huge => "huge (100+ GB)",
        }
    }
}

fn plain(part: &str) -> bool {
    !part.is_empty()
        && part.len() <= 96
        && !part.starts_with('.')
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Whether `s` is `OWNER/REPO` with plain names.
#[must_use]
pub fn valid_repo(s: &str) -> bool {
    matches!(s.split_once('/'), Some((o, r)) if plain(o) && plain(r))
}

/// Whether a path from a repository listing is safe to create under the model's folder: relative,
/// no `.` or `..` parts, no backslash or control characters.
#[must_use]
pub fn safe_path(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 400
        && !s.starts_with('/')
        && !s.chars().any(|c| c.is_control() || c == '\\' || c == ':')
        && s.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
        && !s.ends_with(".part")
        && !s.rsplit('.').next().is_some_and(|x| {
            s.contains(".part.") && !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        })
}

/// One file of a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// The path inside the repository.
    pub path: String,
    /// Its size, when the listing gives it.
    pub size: Option<u64>,
    /// Its SHA-256 (lower-case hex), when the listing gives it.
    pub sha256: Option<String>,
}

fn hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn num(v: Option<&Value>) -> Option<u64> {
    match v? {
        Value::Num(n) if *n >= 0.0 && n.fract() == 0.0 && *n < 9.0e15 => Some(*n as u64),
        _ => None,
    }
}

/// The files of a Hugging Face model listing (`/api/models/OWNER/REPO?blobs=true`).
///
/// # Errors
/// When it is not such a listing, is too long, or names a path that is not safe.
pub fn parse_listing(text: &str) -> Result<Vec<RepoFile>, String> {
    let v = json::parse(text).map_err(|e| format!("the file list is not JSON: {e}"))?;
    let Some(Value::Arr(sib)) = v.get("siblings") else {
        return Err("the file list has no files".into());
    };
    if sib.len() > MAX_FILES {
        return Err(format!("the repository has more than {MAX_FILES} files"));
    }
    let mut out = Vec::with_capacity(sib.len());
    for f in sib {
        let path = f.str("rfilename").ok_or("a file without a name")?;
        if !safe_path(path) {
            return Err(format!("the repository names an unsafe path: {path:?}"));
        }
        let lfs = f.get("lfs");
        let sha256 = lfs
            .and_then(|l| l.str("sha256"))
            .filter(|s| hex64(s))
            .map(str::to_ascii_lowercase);
        let size = num(f.get("size")).or_else(|| lfs.and_then(|l| num(l.get("size"))));
        out.push(RepoFile {
            path: path.to_string(),
            size,
            sha256,
        });
    }
    Ok(out)
}

/// The files to keep: with an empty pattern all of them; otherwise the `.gguf` files whose path
/// contains the pattern (any case), or, if there are none, any file whose path contains it.
#[must_use]
pub fn select(files: &[RepoFile], pattern: &str) -> Vec<RepoFile> {
    let p = pattern.to_lowercase();
    let mut chosen: Vec<RepoFile> = if p.is_empty() {
        files.to_vec()
    } else {
        let has = |f: &&RepoFile| f.path.to_lowercase().contains(&p);
        let gguf: Vec<RepoFile> = files
            .iter()
            .filter(has)
            .filter(|f| f.path.ends_with(".gguf"))
            .cloned()
            .collect();
        if gguf.is_empty() {
            files.iter().filter(has).cloned().collect()
        } else {
            gguf
        }
    };
    chosen.sort_by(|a, b| a.path.cmp(&b.path));
    chosen
}

/// The folder a repository is kept in: `OWNER__REPO`.
#[must_use]
pub fn folder_name(repo: &str) -> String {
    repo.replace('/', "__")
}

fn encode_path(path: &str) -> String {
    let mut s = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~') {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    s
}

/// How downloads behave.
pub struct Options<'a> {
    /// The Hugging Face address ([`HF`]; a test server in tests).
    pub base: String,
    /// A token for gated repositories, sent only to `base`'s host.
    pub token: Option<String>,
    /// Connections for one large file (1 = never in parallel).
    pub streams: usize,
    /// Files below this size use one connection.
    pub parallel_min: u64,
    /// The first pause before a retry; it doubles each time (at most a minute).
    pub backoff: Duration,
    /// Set to stop: files stay as `.part` and resume next time.
    pub stop: &'a AtomicBool,
}

impl<'a> Options<'a> {
    /// The usual settings.
    #[must_use]
    pub fn new(token: Option<String>, stop: &'a AtomicBool) -> Self {
        Options {
            base: HF.into(),
            token,
            streams: STREAMS,
            parallel_min: PARALLEL_MIN_BYTES,
            backoff: Duration::from_secs(5),
            stop,
        }
    }

    fn pause(&self, attempt: u32) {
        let d = self
            .backoff
            .saturating_mul(1 << (attempt.saturating_sub(1)).min(6))
            .min(Duration::from_secs(60));
        let until = std::time::Instant::now() + d;
        while std::time::Instant::now() < until && !self.stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(50).min(d));
        }
    }
}

/// A failure, and whether trying again may help.
#[derive(Debug)]
struct Failure {
    msg: String,
    retry: bool,
}

impl Failure {
    fn retry(msg: impl Into<String>) -> Self {
        Failure {
            msg: msg.into(),
            retry: true,
        }
    }
    fn fatal(msg: impl Into<String>) -> Self {
        Failure {
            msg: msg.into(),
            retry: false,
        }
    }
}

/// GET `url` with an optional `Range`, following redirects. The token goes only to `base`'s host.
fn send(
    client: &Client,
    url: &str,
    range: Option<&str>,
    opts: &Options<'_>,
) -> Result<Response<impl Read>, Failure> {
    let home = Url::parse(&opts.base).map_err(|_| Failure::fatal("not a usable address"))?;
    let mut url = Url::parse(url).map_err(|_| Failure::fatal("not a usable address"))?;
    for _ in 0..=MAX_REDIRECTS {
        let mut req = Request::get(url.clone()).header("User-Agent", "mouli-serve");
        if let Some(r) = range {
            req = req.header("Range", r);
        }
        if let Some(t) = &opts.token {
            if url.host == home.host && url.port == home.port && url.scheme == home.scheme {
                req = req.header("Authorization", &format!("Bearer {t}"));
            }
        }
        let resp = client
            .request(&req)
            .map_err(|e| Failure::retry(format!("the request failed: {e:?}")))?;
        if (300..400).contains(&resp.status) {
            let loc = resp
                .header("location")
                .ok_or_else(|| Failure::fatal("a redirect without a place"))?
                .to_string();
            url =
                resolve(&url, &loc).ok_or_else(|| Failure::fatal("the redirect is not usable"))?;
            continue;
        }
        return Ok(resp);
    }
    Err(Failure::fatal("too many redirects"))
}

fn status_failure(status: u16) -> Failure {
    match status {
        401 | 403 => Failure::fatal(format!(
            "the server said {status}: the repository may be gated (set HF_TOKEN and accept its terms)"
        )),
        404 => Failure::fatal("the server said 404: no such repository or file"),
        429 | 500..=599 => Failure::retry(format!("the server said {status}")),
        _ => Failure::fatal(format!("the server said {status}")),
    }
}

/// The files of `repo`.
///
/// # Errors
/// When the repository name is not plain, it cannot be read, or its listing is not usable.
pub fn list_files(
    client: &Client,
    repo: &str,
    opts: &Options<'_>,
) -> Result<Vec<RepoFile>, String> {
    if !valid_repo(repo) {
        return Err(format!("{repo:?} is not OWNER/REPO"));
    }
    let url = format!("{}/api/models/{repo}?blobs=true", opts.base);
    let mut last = String::new();
    for attempt in 1..=RETRIES {
        match send(client, &url, None, opts) {
            Ok(resp) if resp.status == 200 => {
                let mut text = String::new();
                resp.body
                    .take(MAX_LISTING_BYTES)
                    .read_to_string(&mut text)
                    .map_err(|e| format!("reading the file list: {e}"))?;
                return parse_listing(&text);
            }
            Ok(resp) => {
                let f = status_failure(resp.status);
                if !f.retry {
                    return Err(f.msg);
                }
                last = f.msg;
            }
            Err(f) if !f.retry => return Err(f.msg),
            Err(f) => last = f.msg,
        }
        if opts.stop.load(Ordering::Relaxed) {
            return Err("stopped".into());
        }
        opts.pause(attempt);
    }
    Err(last)
}

/// What became of one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetched {
    /// It was already there.
    Skipped,
    /// It is now there, whole.
    Done,
    /// Stopped on request; it resumes next time.
    Stopped,
}

fn sha_of(path: &Path) -> std::io::Result<String> {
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

fn len_of(p: &Path) -> u64 {
    std::fs::metadata(p).map_or(0, |m| m.len())
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Checks the size and checksum of `part` and renames it to `dest`. A wrong file is removed.
fn finish(part: &Path, dest: &Path, file: &RepoFile, size: Option<u64>) -> Result<(), String> {
    let got = len_of(part);
    if let Some(want) = size {
        if got != want {
            let _ = std::fs::remove_file(part);
            return Err(format!(
                "{}: {got} bytes instead of {want} (removed)",
                file.path
            ));
        }
    }
    if let Some(want) = &file.sha256 {
        let have = sha_of(part).map_err(|e| format!("{}: {e}", part.display()))?;
        if &have != want {
            let _ = std::fs::remove_file(part);
            return Err(format!(
                "{}: the checksum does not match the repository's (removed)",
                file.path
            ));
        }
    }
    std::fs::rename(part, dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    for i in 0..STREAMS.max(16) {
        let _ = std::fs::remove_file(with_suffix(part, &format!(".{i}")));
    }
    Ok(())
}

/// The total size from `Content-Range: bytes A-B/TOTAL`.
fn range_total(v: &str) -> Option<u64> {
    v.rsplit('/').next()?.trim().parse().ok()
}

/// Appends bytes `from..=to` (or `from..` when `to` is `None`) of `url` to `path`, which already
/// holds the bytes before `from`. Gives the size of the whole file when the server states it.
fn append_range(
    client: &Client,
    url: &str,
    path: &Path,
    from: u64,
    to: Option<u64>,
    opts: &Options<'_>,
    done: &AtomicU64,
) -> Result<(bool, Option<u64>), Failure> {
    let range = match (from, to) {
        (0, None) => None,
        (f, None) => Some(format!("bytes={f}-")),
        (f, Some(t)) => Some(format!("bytes={f}-{t}")),
    };
    let resp = send(client, url, range.as_deref(), opts)?;
    if resp.status == 416 {
        return Err(Failure::retry("416"));
    }
    if resp.status != 200 && resp.status != 206 {
        return Err(status_failure(resp.status));
    }
    let partial = resp.status == 206;
    if range.is_some() && !partial && (from > 0 || to.is_some()) {
        if to.is_some() {
            return Err(Failure::fatal("the server does not send parts of files"));
        }
        // A whole file came back: start again from nothing.
        done.fetch_sub(from.min(done.load(Ordering::Relaxed)), Ordering::Relaxed);
    }
    let restart = !partial;
    let len: Option<u64> = resp.header("content-length").and_then(|v| v.parse().ok());
    let total = if partial {
        resp.header("content-range").and_then(range_total)
    } else {
        len
    };
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(!restart)
        .write(true)
        .truncate(restart)
        .open(path)
        .map_err(|e| Failure::fatal(format!("{}: {e}", path.display())))?;
    let mut body = resp.body;
    let mut buf = vec![0u8; 1 << 20];
    let mut got = 0u64;
    loop {
        if opts.stop.load(Ordering::Relaxed) {
            return Ok((false, total));
        }
        let n = body
            .read(&mut buf)
            .map_err(|e| Failure::retry(format!("the download broke off: {e}")))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| Failure::fatal(format!("{}: {e}", path.display())))?;
        got += n as u64;
        done.fetch_add(n as u64, Ordering::Relaxed);
    }
    out.flush()
        .map_err(|e| Failure::fatal(format!("{}: {e}", path.display())))?;
    if let Some(l) = len {
        if got != l {
            return Err(Failure::retry("the download broke off"));
        }
    }
    Ok((true, total))
}

/// One connection: resumes `part` until it is whole, retrying broken connections.
fn single(
    client: &Client,
    url: &str,
    part: &Path,
    size: Option<u64>,
    opts: &Options<'_>,
    done: &AtomicU64,
) -> Result<(bool, Option<u64>), String> {
    let mut size = size;
    let mut last = String::from("no attempt");
    // Only attempts that gain nothing count towards giving up.
    let mut attempt = 0;
    while attempt < RETRIES {
        if opts.stop.load(Ordering::Relaxed) {
            return Ok((false, size));
        }
        let mut have = len_of(part);
        if let Some(s) = size {
            if have == s {
                return Ok((true, size));
            }
            if have > s {
                let _ = std::fs::remove_file(part);
                have = 0;
            }
        }
        done.store(have, Ordering::Relaxed);
        match append_range(client, url, part, have, None, opts, done) {
            Ok((true, total)) => {
                let whole = total.or(size);
                size = whole;
                if whole.is_none_or(|t| len_of(part) == t) {
                    return Ok((true, whole));
                }
                last = "the download broke off".into();
            }
            Ok((false, total)) => return Ok((false, total.or(size))),
            Err(f) if f.msg == "416" => {
                // The .part is already everything, or more: check it, or start again.
                if size.is_some_and(|s| s == have) {
                    return Ok((true, size));
                }
                let _ = std::fs::remove_file(part);
                last = "the partial file did not fit; started again".into();
            }
            Err(f) if !f.retry => return Err(f.msg),
            Err(f) => last = f.msg,
        }
        if len_of(part) <= have {
            attempt += 1;
            opts.pause(attempt);
        }
    }
    Err(format!("{last} (run the same command to resume)"))
}

/// Several connections, each fetching one range into `part.N`, then joined into `part`.
/// `None` when the server does not take ranges or the file is small: use [`single`].
fn parallel(
    client: &Client,
    url: &str,
    part: &Path,
    opts: &Options<'_>,
    done: &AtomicU64,
    report: &mut dyn FnMut(u64, Option<u64>, usize),
) -> Option<Result<bool, String>> {
    // Ask for one byte: a 206 answer shows the server sends parts, and states the size.
    let probe = send(client, url, Some("bytes=0-0"), opts).ok()?;
    if probe.status != 206 {
        return None;
    }
    let size = probe.header("content-range").and_then(range_total)?;
    drop(probe);
    if size < opts.parallel_min || opts.streams < 2 {
        return None;
    }
    let n = opts.streams as u64;
    let each = size.div_ceil(n);
    let ranges: Vec<(u64, u64)> = (0..n)
        .map(|i| (i * each, ((i + 1) * each).min(size) - 1))
        .filter(|(a, b)| a <= b)
        .collect();
    let chunks: Vec<PathBuf> = (0..ranges.len())
        .map(|i| with_suffix(part, &format!(".{i}")))
        .collect();
    for ((a, b), c) in ranges.iter().zip(&chunks) {
        if len_of(c) > b - a + 1 {
            let _ = std::fs::remove_file(c);
        }
    }
    let counters: Vec<AtomicU64> = chunks.iter().map(|c| AtomicU64::new(len_of(c))).collect();
    let results = std::thread::scope(|s| {
        let handles: Vec<_> = ranges
            .iter()
            .zip(&chunks)
            .zip(&counters)
            .map(|(((a, b), c), counter)| {
                s.spawn(move || -> Result<bool, String> {
                    let want = b - a + 1;
                    let mut last = String::new();
                    let mut attempt = 0;
                    while attempt < RETRIES {
                        if opts.stop.load(Ordering::Relaxed) {
                            return Ok(false);
                        }
                        let have = len_of(c);
                        counter.store(have, Ordering::Relaxed);
                        if have >= want {
                            return Ok(true);
                        }
                        match append_range(client, url, c, a + have, Some(*b), opts, counter) {
                            Ok((false, _)) => return Ok(false),
                            Ok((true, _)) if len_of(c) >= want => return Ok(true),
                            Ok((true, _)) => last = "the download broke off".into(),
                            Err(f) if !f.retry => return Err(f.msg),
                            Err(f) => last = f.msg,
                        }
                        if len_of(c) <= have {
                            attempt += 1;
                            opts.pause(attempt);
                        }
                    }
                    Err(last)
                })
            })
            .collect();
        while !handles
            .iter()
            .all(std::thread::ScopedJoinHandle::is_finished)
        {
            std::thread::sleep(Duration::from_millis(250));
            let sum = counters.iter().map(|c| c.load(Ordering::Relaxed)).sum();
            done.store(sum, Ordering::Relaxed);
            report(sum, Some(size), ranges.len());
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("a download thread failed".into()))
            })
            .collect::<Vec<_>>()
    });
    let sum = counters.iter().map(|c| c.load(Ordering::Relaxed)).sum();
    report(sum, Some(size), ranges.len());
    let mut all = true;
    for r in results {
        match r {
            Ok(true) => {}
            Ok(false) => all = false,
            Err(e) => return Some(Err(format!("{e} (run the same command to resume)"))),
        }
    }
    if !all {
        return Some(Ok(false));
    }
    let joined = (|| -> std::io::Result<()> {
        let mut out = std::fs::File::create(part)?;
        for c in &chunks {
            std::io::copy(&mut std::fs::File::open(c)?, &mut out)?;
        }
        out.flush()
    })();
    if let Err(e) = joined {
        let _ = std::fs::remove_file(part);
        return Some(Err(format!("{}: {e}", part.display())));
    }
    for c in &chunks {
        let _ = std::fs::remove_file(c);
    }
    Some(Ok(true))
}

/// Fetches one repository file to `dest`, calling `report(done, total, connections)` as it goes.
///
/// # Errors
/// A message when the server refuses, the connection keeps failing, or the file is not what the
/// repository states.
pub fn fetch_file(
    client: &Client,
    repo: &str,
    file: &RepoFile,
    dest: &Path,
    opts: &Options<'_>,
    report: &mut dyn FnMut(u64, Option<u64>, usize),
) -> Result<Fetched, String> {
    if dest.exists() {
        return Ok(Fetched::Skipped);
    }
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let url = format!(
        "{}/{repo}/resolve/main/{}",
        opts.base,
        encode_path(&file.path)
    );
    let part = with_suffix(dest, ".part");
    let done = AtomicU64::new(0);
    // A file already begun on one connection carries on that way.
    if !part.exists() {
        if let Some(r) = parallel(client, &url, &part, opts, &done, report) {
            return match r? {
                true => finish(&part, dest, file, file.size).map(|()| Fetched::Done),
                false => Ok(Fetched::Stopped),
            };
        }
    }
    let (whole, size) = std::thread::scope(|s| {
        let worker = s.spawn(|| single(client, &url, &part, file.size, opts, &done));
        while !worker.is_finished() {
            std::thread::sleep(Duration::from_millis(250));
            report(done.load(Ordering::Relaxed), file.size, 1);
        }
        worker
            .join()
            .unwrap_or_else(|_| Err("the download thread failed".into()))
    })?;
    report(done.load(Ordering::Relaxed), size, 1);
    if !whole {
        return Ok(Fetched::Stopped);
    }
    finish(&part, dest, file, size.or(file.size)).map(|()| Fetched::Done)
}

/// How an archive run went for one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    /// Files chosen.
    pub files: usize,
    /// Files fetched now.
    pub fetched: usize,
    /// Files that were already there.
    pub skipped: usize,
    /// Whether every chosen file is there.
    pub complete: bool,
}

/// What [`archive`] reports as it goes.
pub struct Progress<'a> {
    /// The file being fetched.
    pub file: &'a str,
    /// Its number, from 1.
    pub index: usize,
    /// How many files are chosen.
    pub count: usize,
    /// Bytes of it so far.
    pub done: u64,
    /// Its size, when known.
    pub total: Option<u64>,
    /// Connections in use.
    pub streams: usize,
}

/// Keeps a copy of `model` under `dir/OWNER__REPO/`, then records it in `dir/catalog.json`.
///
/// # Errors
/// When the repository cannot be listed, nothing matches, or a file fails.
pub fn archive(
    client: &Client,
    model: &Model,
    dir: &Path,
    opts: &Options<'_>,
    report: &mut dyn FnMut(&Progress<'_>),
) -> Result<Summary, String> {
    let files = select(&list_files(client, &model.repo, opts)?, &model.pattern);
    if files.is_empty() {
        return Err(format!(
            "no file of {} matches {:?}",
            model.repo, model.pattern
        ));
    }
    let folder = dir.join(folder_name(&model.repo));
    let mut s = Summary {
        files: files.len(),
        fetched: 0,
        skipped: 0,
        complete: false,
    };
    for (i, f) in files.iter().enumerate() {
        if opts.stop.load(Ordering::Relaxed) {
            return Ok(s);
        }
        let dest = folder.join(&f.path);
        let mut tell = |done, total, streams| {
            report(&Progress {
                file: &f.path,
                index: i + 1,
                count: files.len(),
                done,
                total,
                streams,
            });
        };
        match fetch_file(client, &model.repo, f, &dest, opts, &mut tell)? {
            Fetched::Skipped => s.skipped += 1,
            Fetched::Done => s.fetched += 1,
            Fetched::Stopped => return Ok(s),
        }
    }
    s.complete = true;
    record(dir, model, &folder, files.len())?;
    Ok(s)
}

fn bytes_under(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else {
        return 0;
    };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => bytes_under(&e.path()),
            Ok(t) if t.is_file() && !e.file_name().to_string_lossy().contains(".part") => {
                e.metadata().map_or(0, |m| m.len())
            }
            _ => 0,
        })
        .sum()
}

/// `YYYY-MM-DD HH:MM:SS` in UTC.
#[must_use]
pub fn utc_stamp(t: SystemTime) -> String {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// Records a finished model in `dir/catalog.json` (keyed by repository, like the Python
/// archiver's file, so both read the same catalogue).
///
/// # Errors
/// When the catalogue cannot be written.
pub fn record(dir: &Path, model: &Model, folder: &Path, files: usize) -> Result<(), String> {
    let path = dir.join(CATALOG);
    let mut entries = match std::fs::read_to_string(&path).ok().map(|t| json::parse(&t)) {
        Some(Ok(Value::Obj(m))) => m,
        _ => Vec::new(),
    };
    let gb = (bytes_under(folder) as f64 / f64::from(1u32 << 30) * 100.0).round() / 100.0;
    let entry = json::obj(vec![
        ("name", json::s(&model.name)),
        ("repo", json::s(&model.repo)),
        (
            "pattern",
            json::s(if model.pattern.is_empty() {
                "ALL FILES"
            } else {
                &model.pattern
            }),
        ),
        ("local_path", json::s(&folder.to_string_lossy())),
        ("files_count", Value::Num(files as f64)),
        ("size_gb", Value::Num(gb)),
        ("updated_at", json::s(&utc_stamp(SystemTime::now()))),
    ]);
    match entries.iter_mut().find(|(k, _)| *k == model.repo) {
        Some((_, v)) => *v = entry,
        None => entries.push((model.repo.clone(), entry)),
    }
    let tmp = dir.join(format!("{CATALOG}.tmp"));
    std::fs::write(&tmp, Value::Obj(entries).to_json())
        .and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// A queue file's folder, and each model with whether it is ticked.
pub type Queue = (Option<String>, Vec<(Model, bool)>);

/// A queue file as the Python archiver saves it (`models_queue.json`): its folder, and each model
/// with whether it is ticked.
///
/// # Errors
/// When it is not such a file or names a repository that is not `OWNER/REPO`.
pub fn parse_queue(text: &str) -> Result<Queue, String> {
    let v = json::parse(text).map_err(|e| format!("not JSON: {e}"))?;
    let dir = v.str("download_dir").map(str::to_string);
    let Some(Value::Arr(ms)) = v.get("models") else {
        return Err("no \"models\" list".into());
    };
    let mut out = Vec::new();
    for m in ms {
        let repo = m.str("repo").ok_or("a model without \"repo\"")?;
        if !valid_repo(repo) {
            return Err(format!("{repo:?} is not OWNER/REPO"));
        }
        let est_gb = match m.get("est_gb") {
            Some(Value::Num(n)) if n.is_finite() && *n >= 0.0 => *n,
            _ => 0.0,
        };
        out.push((
            Model {
                name: m.str("name").unwrap_or(repo).to_string(),
                repo: repo.to_string(),
                est_gb,
                pattern: m.str("pattern").unwrap_or("").to_string(),
            },
            m.bool("selected").unwrap_or(true),
        ));
    }
    Ok((dir, out))
}

/// `HH:MM:SS`, or `--:--:--` when unknown or past 99 hours.
#[must_use]
pub fn eta(secs: f64) -> String {
    if !(secs > 0.0 && secs <= 99.0 * 3600.0) {
        return "--:--:--".into();
    }
    let s = secs as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;

    #[test]
    fn the_list_names_and_paths_are_checked() {
        let all = built_in();
        assert!(all.len() > 30);
        assert!(all.iter().all(|m| valid_repo(&m.repo) && m.est_gb > 0.0));
        assert_eq!(Tier::of(0.35), Tier::Small);
        assert_eq!(Tier::of(5.0), Tier::Medium);
        assert_eq!(Tier::of(65.0), Tier::Large);
        assert_eq!(Tier::of(378.0), Tier::Huge);
        assert_eq!(Tier::parse("XL"), Some(Tier::Huge));
        for bad in ["a", "a/b/c", "../b", "a/.b", "a b/c", "/a"] {
            assert!(!valid_repo(bad), "{bad}");
        }
        for ok in [
            "model.gguf",
            "onnx/model.onnx",
            ".gitattributes",
            "en/en_US/x.json",
        ] {
            assert!(safe_path(ok), "{ok}");
        }
        for bad in [
            "",
            "/etc/passwd",
            "a/../../x",
            "./x",
            "a//b",
            "a\\b",
            "c:x",
            "x.gguf.part",
            "x.gguf.part.2",
            "a\nb",
        ] {
            assert!(!safe_path(bad), "{bad:?}");
        }
        assert_eq!(encode_path("a b/c+d.gguf"), "a%20b/c%2Bd.gguf");
        assert_eq!(folder_name("Qwen/Qwen3-8B-GGUF"), "Qwen__Qwen3-8B-GGUF");
        assert_eq!(eta(3725.0), "01:02:05");
        assert_eq!(eta(0.0), "--:--:--");
        assert_eq!(utc_stamp(UNIX_EPOCH), "1970-01-01 00:00:00");
        assert_eq!(
            utc_stamp(UNIX_EPOCH + Duration::from_secs(1_766_102_400 + 3661)),
            "2025-12-19 01:01:01"
        );
    }

    #[test]
    fn listings_parse_and_patterns_choose_like_the_python_archiver() {
        let sha = "ab".repeat(32);
        let text = format!(
            r#"{{"id":"o/r","siblings":[
                {{"rfilename":"README.md","size":10}},
                {{"rfilename":"m-Q4_K_M.gguf","size":500,"lfs":{{"sha256":"{sha}","size":500}}}},
                {{"rfilename":"m-Q8_0.gguf"}},
                {{"rfilename":"q4_k_m/notes.txt"}}]}}"#
        );
        let files = parse_listing(&text).unwrap();
        assert_eq!(files.len(), 4);
        assert_eq!(files[1].size, Some(500));
        assert_eq!(files[1].sha256.as_deref(), Some(sha.as_str()));
        assert_eq!(files[2].size, None);
        let names =
            |p: &str| -> Vec<String> { select(&files, p).into_iter().map(|f| f.path).collect() };
        assert_eq!(names("Q4_K_M"), ["m-Q4_K_M.gguf"]);
        assert_eq!(names("notes"), ["q4_k_m/notes.txt"]);
        assert_eq!(names("").len(), 4);
        assert!(names("Q2").is_empty());
        assert!(parse_listing(r#"{"siblings":[{"rfilename":"../x"}]}"#).is_err());
        assert!(parse_listing(r#"{"error":"nope"}"#).is_err());

        let (dir, q) = parse_queue(
            r#"{"download_dir":"/data/m","models":[
                {"name":"A","repo":"o/a","est_gb":1.5,"pattern":"Q4","selected":false},
                {"repo":"o/b"}]}"#,
        )
        .unwrap();
        assert_eq!(dir.as_deref(), Some("/data/m"));
        assert_eq!(q[0].0.est_gb, 1.5);
        assert!(!q[0].1 && q[1].1);
        assert_eq!(q[1].0.name, "o/b");
        assert!(parse_queue(r#"{"models":[{"repo":"../x"}]}"#).is_err());
    }

    /// A small Hugging Face stand-in on loopback: `/api/models/o/r` lists `files`,
    /// `/o/r/resolve/main/PATH` serves them with `Range` support. `cut` ends the first answer for a
    /// file after that many bytes, the way a dropped connection would. It records whether each
    /// request carried a token.
    struct Hub {
        base: String,
        tokens: Arc<std::sync::Mutex<Vec<(String, bool)>>>,
    }

    fn hub(files: Vec<(String, Vec<u8>)>, cut: Option<usize>, ranges: bool) -> Hub {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let tokens = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = tokens.clone();
        let cut_once = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { return };
                let files = files.clone();
                let seen = seen.clone();
                let cut_once = cut_once.clone();
                std::thread::spawn(move || {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut first = String::new();
                    let _ = r.read_line(&mut first);
                    let path = first.split(' ').nth(1).unwrap_or("/").to_string();
                    let mut range: Option<(usize, Option<usize>)> = None;
                    let mut auth = false;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        let low = line.to_ascii_lowercase();
                        if let Some(v) = low.strip_prefix("range: bytes=") {
                            let (a, b) = v.trim().split_once('-').unwrap();
                            range = Some((a.parse().unwrap(), b.parse().ok()));
                        }
                        if low.starts_with("authorization: bearer ") {
                            auth = true;
                        }
                    }
                    seen.lock().unwrap().push((path.clone(), auth));
                    let reply = |s: &mut std::net::TcpStream,
                                 status: &str,
                                 extra: &str,
                                 body: &[u8]| {
                        let head = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n",
                            body.len()
                        );
                        let _ = s.write_all(head.as_bytes());
                        let _ = s.write_all(body);
                    };
                    if path.starts_with("/api/models/o/r") {
                        let list: Vec<String> = files
                            .iter()
                            .map(|(n, b)| {
                                let sha: String = Sha256::digest(b)
                                    .iter()
                                    .map(|x| format!("{x:02x}"))
                                    .collect();
                                format!(
                                    r#"{{"rfilename":"{n}","size":{},"lfs":{{"sha256":"{sha}"}}}}"#,
                                    b.len()
                                )
                            })
                            .collect();
                        let body = format!(r#"{{"siblings":[{}]}}"#, list.join(","));
                        reply(&mut s, "200 OK", "", body.as_bytes());
                        return;
                    }
                    if let Some(rest) = path.strip_prefix("/redirect/") {
                        // A download server elsewhere: the token must not follow.
                        let to = format!("/o/r/resolve/main/{rest}");
                        reply(&mut s, "302 Found", &format!("Location: {to}\r\n"), b"");
                        return;
                    }
                    let Some(name) = path.strip_prefix("/o/r/resolve/main/") else {
                        reply(&mut s, "404 Not Found", "", b"");
                        return;
                    };
                    let Some((_, body)) = files.iter().find(|(n, _)| n == name) else {
                        reply(&mut s, "404 Not Found", "", b"");
                        return;
                    };
                    let (status, from, to) = match range {
                        Some((a, b)) if ranges => {
                            if a >= body.len() {
                                reply(&mut s, "416 Range Not Satisfiable", "", b"");
                                return;
                            }
                            (
                                "206 Partial Content",
                                a,
                                b.unwrap_or(body.len() - 1).min(body.len() - 1),
                            )
                        }
                        _ => ("200 OK", 0, body.len() - 1),
                    };
                    let part = &body[from..=to];
                    let extra = if status.starts_with("206") {
                        format!("Content-Range: bytes {from}-{to}/{}\r\n", body.len())
                    } else {
                        String::new()
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{extra}\r\n",
                        part.len()
                    );
                    let _ = s.write_all(head.as_bytes());
                    let send = match cut {
                        Some(c) if cut_once.lock().unwrap().insert((name.to_string(), from)) => {
                            c.min(part.len())
                        }
                        _ => part.len(),
                    };
                    let _ = s.write_all(&part[..send]);
                });
            }
        });
        Hub {
            base: format!("http://127.0.0.1:{port}"),
            tokens,
        }
    }

    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mouli-archive-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn client() -> Client {
        Client::system().expect("the system certificates")
    }

    fn opts<'a>(base: &str, stop: &'a AtomicBool) -> Options<'a> {
        Options {
            base: base.into(),
            token: Some("secret".into()),
            streams: 4,
            parallel_min: 1000,
            backoff: Duration::from_millis(10),
            stop,
        }
    }

    #[test]
    fn a_repository_is_archived_in_parallel_and_resumed_after_drops() {
        let big = bytes(250_003, 7);
        let small = bytes(300, 9);
        let files = vec![
            ("m-Q4_K_M.gguf".to_string(), big.clone()),
            ("sub/config.json".to_string(), small.clone()),
            ("m-Q8_0.gguf".to_string(), bytes(5000, 1)),
        ];
        // Every first answer for a range breaks off after 10 kB.
        let h = hub(files, Some(10_000), true);
        let stop = AtomicBool::new(false);
        let o = opts(&h.base, &stop);
        let dir = tmp("par");
        let model = Model {
            name: "M".into(),
            repo: "o/r".into(),
            est_gb: 0.1,
            pattern: String::new(),
        };
        let mut streams_seen = 0;
        let s = archive(&client(), &model, &dir, &o, &mut |p| {
            streams_seen = streams_seen.max(p.streams);
        })
        .unwrap();
        assert_eq!((s.files, s.fetched, s.skipped, s.complete), (3, 3, 0, true));
        assert_eq!(streams_seen, 4);
        let folder = dir.join("o__r");
        assert_eq!(std::fs::read(folder.join("m-Q4_K_M.gguf")).unwrap(), big);
        assert_eq!(
            std::fs::read(folder.join("sub/config.json")).unwrap(),
            small
        );
        let leftovers: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".part"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let cat = json::parse(&std::fs::read_to_string(dir.join(CATALOG)).unwrap()).unwrap();
        let e = cat.get("o/r").unwrap();
        assert_eq!(e.str("pattern"), Some("ALL FILES"));
        assert_eq!(e.get("files_count"), Some(&Value::Num(3.0)));
        // The token went only to the hub itself.
        assert!(h.tokens.lock().unwrap().iter().all(|(_, auth)| *auth));

        // Again: nothing to fetch.
        let s = archive(&client(), &model, &dir, &o, &mut |_| {}).unwrap();
        assert_eq!((s.fetched, s.skipped, s.complete), (0, 3, true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn without_ranges_one_connection_restarts_and_a_wrong_file_is_refused() {
        let body = bytes(40_000, 3);
        let h = hub(vec![("a.gguf".into(), body.clone())], None, false);
        let stop = AtomicBool::new(false);
        let o = opts(&h.base, &stop);
        let dir = tmp("single");
        // A stale .part from another version of the file: the server sends the whole file again.
        std::fs::create_dir_all(dir.join("o__r")).unwrap();
        std::fs::write(dir.join("o__r/a.gguf.part"), b"old bytes").unwrap();
        let model = Model {
            name: "A".into(),
            repo: "o/r".into(),
            est_gb: 0.0,
            pattern: "a.gguf".into(),
        };
        let s = archive(&client(), &model, &dir, &o, &mut |_| {}).unwrap();
        assert!(s.complete);
        assert_eq!(std::fs::read(dir.join("o__r/a.gguf")).unwrap(), body);

        // The repository states a checksum the bytes do not have.
        let file = RepoFile {
            path: "a.gguf".into(),
            size: Some(body.len() as u64),
            sha256: Some("0".repeat(64)),
        };
        let dest = dir.join("other/a.gguf");
        let e = fetch_file(&client(), "o/r", &file, &dest, &o, &mut |_, _, _| {}).unwrap_err();
        assert!(e.contains("checksum"), "{e}");
        assert!(!dest.exists() && !with_suffix(&dest, ".part").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_keeps_the_parts_and_the_token_does_not_follow_a_redirect() {
        let body = bytes(100_000, 5);
        let h = hub(vec![("a.gguf".into(), body.clone())], None, true);
        let stop = AtomicBool::new(true);
        let o = opts(&h.base, &stop);
        let dir = tmp("stop");
        let file = RepoFile {
            path: "a.gguf".into(),
            size: Some(body.len() as u64),
            sha256: None,
        };
        let dest = dir.join("a.gguf");
        let got = fetch_file(&client(), "o/r", &file, &dest, &o, &mut |_, _, _| {}).unwrap();
        assert_eq!(got, Fetched::Stopped);
        assert!(!dest.exists());
        stop.store(false, Ordering::Relaxed);
        let got = fetch_file(&client(), "o/r", &file, &dest, &o, &mut |_, _, _| {}).unwrap();
        assert_eq!(got, Fetched::Done);
        assert_eq!(std::fs::read(&dest).unwrap(), body);

        // A redirect to another host: emulate by pointing `base` at a different address
        // (`localhost` rather than 127.0.0.1) so the hub's host differs from it.
        let other = Options {
            base: h.base.replace("127.0.0.1", "localhost"),
            ..opts(&h.base, &stop)
        };
        h.tokens.lock().unwrap().clear();
        let mut r = send(
            &client(),
            &format!("{}/redirect/a.gguf", h.base),
            None,
            &other,
        )
        .unwrap();
        let mut sink = Vec::new();
        r.body.read_to_end(&mut sink).unwrap();
        assert_eq!(sink, body);
        assert!(h.tokens.lock().unwrap().iter().all(|(_, auth)| !auth));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
