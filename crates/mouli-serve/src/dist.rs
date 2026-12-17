//! One model across several machines (pipeline parallelism).
//!
//! The network is a stack of layers. Each machine runs `mouli-serve stage` for a range of them,
//! holding only those layers' keys and values (and its model file is memory-mapped, so layers
//! it never runs are never read into memory). The machine that serves the API runs
//! `mouli-serve serve --pipeline ADDR,ADDR,...`: it embeds each token, sends the hidden state
//! through the stages in order, and gets the logits back from the last one. This makes a model
//! that does not fit in one machine's memory run on several. It does not make one request
//! faster: the stages work one after another, and every token costs a round trip to each.
//!
//! The wire format is written here from scratch. A connection starts with a challenge-response
//! on a shared secret (both sides prove they know it without sending it) that also gives a
//! key for this connection. Every frame after that is sealed with ChaCha20-Poly1305 (RFC 8439)
//! under that key, with a nonce made of the direction and a counter, so the hidden states (which
//! follow from the prompt) are encrypted, and a frame cannot be altered, replayed, reordered or
//! dropped unnoticed. There is no forward secrecy: anyone who learns the shared secret and
//! recorded the traffic can read it, so keep the secret in a file only the server can read and
//! change it when staff or machines change. A prompt is sent a chunk at a time, not a token at a
//! time, so a long prompt costs a few round trips per stage.

use mouli_crypto::aead;
use mouli_crypto::hmac::hmac_sha256;
use mouli_llm::backend::{Backend, BackendError, Cpu, Decoder, DevicePlan, MatSource, Weights};
use mouli_llm::{Model, Session};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

const MAGIC: &[u8; 10] = b"MOULIPIPE1";
/// The largest frame accepted, before any memory is set aside for it.
const MAX_FRAME: usize = 16 << 20;
/// Bytes the cipher adds to a frame.
const SEAL: usize = 16;
const NONCE: usize = 16;
/// The most tokens one step may carry.
const MAX_STEP_TOKENS: usize = 256;
/// The shortest shared secret accepted.
pub const MIN_SECRET: usize = 16;

const M_OPEN: u8 = 1;
const M_OPENED: u8 = 2;
const M_STEP: u8 = 3;
const M_INFO: u8 = 8;
const M_INFOR: u8 = 9;
const M_HIDDEN: u8 = 4;
const M_LOGITS: u8 = 5;
const M_DONE: u8 = 6;
const M_OTHER_MODEL: u8 = 254;
const M_ERROR: u8 = 255;

/// Reads a shared secret from a file: its text without surrounding white space.
///
/// # Errors
/// The file cannot be read or the secret is shorter than [`MIN_SECRET`] bytes.
pub fn read_secret(path: &str) -> Result<Vec<u8>, String> {
    let t = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let s = t.trim().as_bytes().to_vec();
    if s.len() < MIN_SECRET {
        return Err(format!(
            "{path}: the shared secret must be at least {MIN_SECRET} characters"
        ));
    }
    Ok(s)
}

/// Compares two tags without stopping at the first difference.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn random(n: usize) -> std::io::Result<Vec<u8>> {
    let mut v = vec![0u8; n];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut v)?;
    Ok(v)
}

/// A hash of what makes two copies of a model the same network, so a stage never answers for a
/// different one.
#[must_use]
pub fn fingerprint(config: &mouli_llm::Config) -> [u8; 32] {
    Sha256::digest(format!("{config:?}").as_bytes()).into()
}

fn bad(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.into())
}

/// A connection after the handshake: frames in both directions, each tagged.
struct Chan<S> {
    s: S,
    key: [u8; 32],
    /// 0 when this side is the coordinator, 1 for a stage.
    side: u8,
    sent: u64,
    got: u64,
}

fn nonce(dir: u8, seq: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[0] = dir;
    n[4..].copy_from_slice(&seq.to_le_bytes());
    n
}

impl<S: Read + Write> Chan<S> {
    fn send(&mut self, payload: &[u8]) -> std::io::Result<()> {
        if payload.len() > MAX_FRAME {
            return Err(bad("frame too large"));
        }
        let len = ((payload.len() + SEAL) as u32).to_le_bytes();
        let sealed = aead::seal(&self.key, &nonce(self.side, self.sent), &len, payload);
        self.sent += 1;
        let mut out = Vec::with_capacity(4 + sealed.len());
        out.extend_from_slice(&len);
        out.extend_from_slice(&sealed);
        self.s.write_all(&out)?;
        self.s.flush()
    }

    fn recv(&mut self) -> std::io::Result<Vec<u8>> {
        let mut len = [0u8; 4];
        self.s.read_exact(&mut len)?;
        let n = u32::from_le_bytes(len) as usize;
        if !(SEAL..=MAX_FRAME + SEAL).contains(&n) {
            return Err(bad("frame too large"));
        }
        let mut sealed = vec![0u8; n];
        self.s.read_exact(&mut sealed)?;
        let plain = aead::open(&self.key, &nonce(1 - self.side, self.got), &len, &sealed)
            .ok_or_else(|| bad("a frame failed its check"))?;
        self.got += 1;
        Ok(plain)
    }
}

/// The coordinator's side of the handshake.
fn connect_chan<S: Read + Write>(mut s: S, secret: &[u8]) -> std::io::Result<Chan<S>> {
    let nc = random(NONCE)?;
    let mut hello = MAGIC.to_vec();
    hello.extend_from_slice(&nc);
    s.write_all(&hello)?;
    let mut reply = [0u8; NONCE + 32];
    s.read_exact(&mut reply)?;
    let (ns, proof) = reply.split_at(NONCE);
    let want = hmac_sha256(secret, &[b"srv", &nc[..], ns].concat());
    if !same(proof, &want) {
        return Err(bad("the stage does not know the shared secret"));
    }
    s.write_all(&hmac_sha256(secret, &[b"cli", ns, &nc[..]].concat()))?;
    s.flush()?;
    Ok(Chan {
        s,
        key: hmac_sha256(secret, &[b"key", &nc[..], ns].concat()),
        side: 0,
        sent: 0,
        got: 0,
    })
}

/// A stage's side of the handshake.
fn accept_chan<S: Read + Write>(mut s: S, secret: &[u8]) -> std::io::Result<Chan<S>> {
    let mut hello = [0u8; MAGIC.len() + NONCE];
    s.read_exact(&mut hello)?;
    if &hello[..MAGIC.len()] != MAGIC {
        return Err(bad("not a pipeline connection"));
    }
    let nc = &hello[MAGIC.len()..];
    let ns = random(NONCE)?;
    let mut reply = ns.clone();
    reply.extend_from_slice(&hmac_sha256(secret, &[b"srv", nc, &ns[..]].concat()));
    s.write_all(&reply)?;
    s.flush()?;
    let mut proof = [0u8; 32];
    s.read_exact(&mut proof)?;
    if !same(
        &proof,
        &hmac_sha256(secret, &[b"cli", &ns[..], nc].concat()),
    ) {
        return Err(bad("the coordinator does not know the shared secret"));
    }
    Ok(Chan {
        s,
        key: hmac_sha256(secret, &[b"key", nc, &ns[..]].concat()),
        side: 1,
        sent: 0,
        got: 0,
    })
}

fn put_f32(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn get_f32(b: &[u8], n: usize) -> Option<Vec<f32>> {
    if b.len() != n * 4 {
        return None;
    }
    Some(
        (0..n)
            .map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]))
            .collect(),
    )
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
}

/// What a stage serves.
#[derive(Debug, Clone)]
pub struct StageConfig {
    /// The layers this stage runs.
    pub layers: Range<usize>,
    /// The longest context a connection may ask for.
    pub max_ctx: usize,
    /// Connections served at once.
    pub max_connections: usize,
    /// The model's name, told to anyone who asks (`pipeline-check`).
    pub name: String,
    /// The shared secret.
    pub secret: Vec<u8>,
    /// How long a connection may be silent before it is closed.
    pub idle: Duration,
}

/// Serves stage connections on `listener` until `stop` is set (and one more connection arrives
/// to wake the accept).
///
/// # Errors
/// The layer range does not fit the model, or the listener fails.
pub fn serve_stage(
    listener: &TcpListener,
    model: &Model,
    cfg: &StageConfig,
    stop: &AtomicBool,
) -> Result<(), String> {
    let c = model.config();
    if c.gemma4.is_some() {
        return Err("this model cannot be split into stages".into());
    }
    if cfg.layers.start >= cfg.layers.end || cfg.layers.end > c.n_layer {
        return Err(format!(
            "layers {}-{} do not fit a model with {} layers",
            cfg.layers.start, cfg.layers.end, c.n_layer
        ));
    }
    let active = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for conn in listener.incoming() {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            let Ok(conn) = conn else { continue };
            if active.fetch_add(1, Ordering::SeqCst) >= cfg.max_connections {
                active.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            let active = &active;
            scope.spawn(move || {
                if let Err(e) = serve_connection(conn, model, cfg) {
                    if e.kind() != std::io::ErrorKind::UnexpectedEof {
                        eprintln!("mouli-serve stage: connection ended: {e}");
                    }
                }
                active.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    Ok(())
}

fn reply_error<S: Read + Write>(ch: &mut Chan<S>, code: u8, msg: &str) -> std::io::Result<()> {
    let mut m = vec![code];
    m.extend_from_slice(msg.as_bytes());
    ch.send(&m)
}

fn serve_connection(conn: TcpStream, model: &Model, cfg: &StageConfig) -> std::io::Result<()> {
    let _ = conn.set_nodelay(true);
    conn.set_read_timeout(Some(Duration::from_secs(5)))?;
    conn.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut ch = accept_chan(conn, &cfg.secret)?;
    ch.s.set_read_timeout(Some(Duration::from_secs(30)))?;
    let open = ch.recv()?;
    let c = model.config();
    if open.first() == Some(&M_INFO) {
        let mut r = vec![M_INFOR];
        for v in [
            cfg.layers.start,
            cfg.layers.end,
            usize::from(cfg.layers.end == c.n_layer),
            c.n_embd,
            c.n_vocab,
            c.n_layer,
        ] {
            r.extend_from_slice(&(v as u32).to_le_bytes());
        }
        r.extend_from_slice(cfg.name.as_bytes());
        ch.send(&r)?;
        return Ok(());
    }
    if open.first() != Some(&M_OPEN) || open.len() != 1 + 4 + 32 {
        reply_error(&mut ch, M_ERROR, "expected an open request")?;
        return Ok(());
    }
    let ctx = u32_at(&open, 1).unwrap_or(0) as usize;
    if !same(&open[5..], &fingerprint(c)) {
        reply_error(
            &mut ch,
            M_OTHER_MODEL,
            "this stage serves a different model",
        )?;
        return Ok(());
    }
    if ctx == 0 || ctx > cfg.max_ctx || ctx > c.n_ctx {
        reply_error(
            &mut ch,
            M_ERROR,
            &format!(
                "context {ctx} is not allowed here (at most {})",
                cfg.max_ctx.min(c.n_ctx)
            ),
        )?;
        return Ok(());
    }
    let mut session = Session::new_cpu(model, ctx).map_err(|e| bad(format!("{e:?}")))?;
    let head = cfg.layers.end == c.n_layer;
    let mut hello = vec![M_OPENED];
    for v in [
        cfg.layers.start,
        cfg.layers.end,
        usize::from(head),
        c.n_embd,
        c.n_vocab,
        c.n_layer,
    ] {
        hello.extend_from_slice(&(v as u32).to_le_bytes());
    }
    ch.send(&hello)?;
    ch.s.set_read_timeout(Some(cfg.idle))?;
    loop {
        let m = match ch.recv() {
            Ok(m) => m,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::UnexpectedEof
                        | std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Ok(())
            }
            Err(e) => return Err(e),
        };
        if m.first() != Some(&M_STEP) || m.len() < 10 {
            reply_error(&mut ch, M_ERROR, "expected a step")?;
            return Ok(());
        }
        let pos0 = u32_at(&m, 1).unwrap_or(0) as usize;
        let n = u32_at(&m, 5).unwrap_or(0) as usize;
        let want = m[9] != 0;
        if n == 0 || n > MAX_STEP_TOKENS {
            reply_error(&mut ch, M_ERROR, "a step holds 1 to 256 tokens")?;
            return Ok(());
        }
        let Some(mut xs) = get_f32(&m[10..], n * c.n_embd) else {
            reply_error(&mut ch, M_ERROR, "the hidden states have the wrong size")?;
            return Ok(());
        };
        let mut reply = None;
        let mut failed = None;
        for (i, x) in xs.chunks_mut(c.n_embd).enumerate() {
            let last = i == n - 1;
            match session.run_stage(cfg.layers.clone(), x, pos0 + i, head && want && last) {
                Ok(Some(logits)) => {
                    let mut r = vec![M_LOGITS];
                    put_f32(&mut r, logits);
                    reply = Some(r);
                }
                Ok(None) => {}
                Err(e) => {
                    failed = Some(format!("{e:?}"));
                    break;
                }
            }
        }
        if let Some(e) = failed {
            reply_error(&mut ch, M_ERROR, &e)?;
            return Ok(());
        }
        match reply {
            Some(r) => ch.send(&r)?,
            None if head => ch.send(&[M_DONE])?,
            None => {
                let mut r = vec![M_HIDDEN];
                put_f32(&mut r, &xs);
                ch.send(&r)?;
            }
        }
    }
}

/// The machine that serves the API: it sends each token's hidden state down the stages.
#[derive(Debug)]
pub struct Pipeline {
    stages: Vec<String>,
    secret: Vec<u8>,
}

impl Pipeline {
    /// A pipeline through the stages at these addresses (`host:port`), in any order: each says
    /// which layers it runs.
    ///
    /// # Errors
    /// No address is given or the secret is too short.
    pub fn new(stages: Vec<String>, secret: Vec<u8>) -> Result<Self, String> {
        if stages.is_empty() {
            return Err("--pipeline needs at least one stage address".into());
        }
        if secret.len() < MIN_SECRET {
            return Err(format!(
                "the shared secret must be at least {MIN_SECRET} characters"
            ));
        }
        Ok(Pipeline { stages, secret })
    }

    fn open_stage(&self, addr: &str, ctx: usize, fp: &[u8; 32]) -> Result<Opened, BackendError> {
        let dev = |e: String| BackendError::Device(format!("stage {addr}: {e}"));
        let sock = addr
            .to_socket_addrs()
            .map_err(|e| dev(e.to_string()))?
            .next()
            .ok_or_else(|| dev("no address".into()))?;
        let s = TcpStream::connect_timeout(&sock, Duration::from_secs(10))
            .map_err(|e| dev(e.to_string()))?;
        let _ = s.set_nodelay(true);
        s.set_read_timeout(Some(Duration::from_secs(120)))
            .and_then(|()| s.set_write_timeout(Some(Duration::from_secs(30))))
            .map_err(|e| dev(e.to_string()))?;
        let mut ch = connect_chan(s, &self.secret).map_err(|e| dev(e.to_string()))?;
        let mut open = vec![M_OPEN];
        open.extend_from_slice(&(ctx as u32).to_le_bytes());
        open.extend_from_slice(fp);
        ch.send(&open).map_err(|e| dev(e.to_string()))?;
        let r = ch.recv().map_err(|e| dev(e.to_string()))?;
        match r.first() {
            Some(&M_OPENED) if r.len() == 1 + 6 * 4 => {
                let f = |i: usize| u32_at(&r, 1 + 4 * i).unwrap_or(0) as usize;
                Ok(Opened::Ready {
                    chan: ch,
                    layers: f(0)..f(1),
                    head: f(2) != 0,
                    n_embd: f(3),
                    n_vocab: f(4),
                    n_layer: f(5),
                })
            }
            Some(&M_OTHER_MODEL) => Ok(Opened::OtherModel),
            Some(&M_ERROR) => Err(dev(String::from_utf8_lossy(&r[1..]).into_owned())),
            _ => Err(dev("an unexpected answer".into())),
        }
    }
}

enum Opened {
    Ready {
        chan: Chan<TcpStream>,
        layers: Range<usize>,
        head: bool,
        n_embd: usize,
        n_vocab: usize,
        n_layer: usize,
    },
    OtherModel,
}

impl Backend for Pipeline {
    fn name(&self) -> &str {
        "pipeline"
    }

    fn matvec(&self, w: &Weights<'_>, x: &[f32], out: &mut [f32]) -> Result<(), BackendError> {
        Cpu.matvec(w, x, out)
    }

    fn matmat(
        &self,
        w: &Weights<'_>,
        xs: &[f32],
        t: usize,
        out: &mut [f32],
    ) -> Result<(), BackendError> {
        Cpu.matmat(w, xs, t, out)
    }

    fn decoder(
        &self,
        plan: &DevicePlan,
        _source: &dyn MatSource,
        max_ctx: usize,
    ) -> Result<Option<Box<dyn Decoder>>, BackendError> {
        let fp = fingerprint(&plan.config);
        let mut ready = Vec::new();
        for addr in &self.stages {
            match self.open_stage(addr, max_ctx, &fp)? {
                Opened::OtherModel => return Ok(None),
                Opened::Ready {
                    chan,
                    layers,
                    head,
                    n_embd,
                    n_vocab,
                    n_layer,
                } => {
                    if n_embd != plan.config.n_embd
                        || n_vocab != plan.config.n_vocab
                        || n_layer != plan.config.n_layer
                    {
                        return Err(BackendError::Device(format!(
                            "stage {addr} reports a different shape than the model"
                        )));
                    }
                    ready.push((layers, head, chan, addr.clone()));
                }
            }
        }
        ready.sort_by_key(|(l, _, _, _)| l.start);
        let mut next = 0;
        for (l, _, _, _) in &ready {
            if l.start != next {
                return Err(BackendError::Device(format!(
                    "the stages leave layers {next}-{} unserved or serve some twice",
                    l.start
                )));
            }
            next = l.end;
        }
        let covers = next == plan.config.n_layer && ready.last().is_some_and(|(_, h, _, _)| *h);
        if !covers {
            return Err(BackendError::Device(format!(
                "the stages cover layers 0-{next} of {}",
                plan.config.n_layer
            )));
        }
        Ok(Some(Box::new(Remote {
            hops: ready
                .into_iter()
                .map(|(layers, _, chan, addr)| Hop { chan, addr, layers })
                .collect(),
            n_embd: plan.config.n_embd,
            n_vocab: plan.config.n_vocab,
        })))
    }
}

/// One stage as a session sees it.
struct Hop {
    chan: Chan<TcpStream>,
    addr: String,
    layers: Range<usize>,
}

/// A session spread over the stages: one connection to each.
struct Remote {
    hops: Vec<Hop>,
    n_embd: usize,
    n_vocab: usize,
}

impl Remote {
    /// Sends `n` consecutive tokens' hidden states (`xs`, the first at `pos0`) through every
    /// stage. With `want`, the last token's logits come back.
    fn run(
        &mut self,
        xs: &[f32],
        pos0: usize,
        n: usize,
        want: bool,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        if n == 0 || n > MAX_STEP_TOKENS || xs.len() != n * self.n_embd {
            return Err(BackendError::Device(
                "the hidden states have the wrong size".into(),
            ));
        }
        let mut hidden = xs.to_vec();
        let last = self.hops.len().saturating_sub(1);
        for (i, hop) in self.hops.iter_mut().enumerate() {
            let down = |e: std::io::Error| {
                BackendError::Device(format!(
                    "stage {} (layers {}-{}) is not answering: {e}",
                    hop.addr, hop.layers.start, hop.layers.end
                ))
            };
            let mut m = vec![M_STEP];
            m.extend_from_slice(&(pos0 as u32).to_le_bytes());
            m.extend_from_slice(&(n as u32).to_le_bytes());
            m.push(u8::from(want && i == last));
            put_f32(&mut m, &hidden);
            hop.chan.send(&m).map_err(down)?;
            let r = hop.chan.recv().map_err(down)?;
            match (r.first(), i == last) {
                (Some(&M_HIDDEN), false) => {
                    hidden = get_f32(&r[1..], n * self.n_embd).ok_or_else(|| {
                        BackendError::Device(format!("stage {} sent a bad hidden state", hop.addr))
                    })?;
                }
                (Some(&M_LOGITS), true) if want => {
                    return get_f32(&r[1..], self.n_vocab).map(Some).ok_or_else(|| {
                        BackendError::Device(format!("stage {} sent bad logits", hop.addr))
                    });
                }
                (Some(&M_DONE), true) if !want => return Ok(None),
                (Some(&M_ERROR), _) => {
                    return Err(BackendError::Device(format!(
                        "stage {} (layers {}-{}): {}",
                        hop.addr,
                        hop.layers.start,
                        hop.layers.end,
                        String::from_utf8_lossy(&r[1..])
                    )))
                }
                _ => {
                    return Err(BackendError::Device(format!(
                        "stage {} gave an unexpected answer",
                        hop.addr
                    )))
                }
            }
        }
        Err(BackendError::Device("the pipeline has no stages".into()))
    }
}

impl Decoder for Remote {
    fn forward(&mut self, x: &[f32], pos: usize, logits: &mut [f32]) -> Result<(), BackendError> {
        let l = self
            .run(x, pos, 1, true)?
            .ok_or_else(|| BackendError::Device("no logits came back".into()))?;
        if logits.len() != l.len() {
            return Err(BackendError::Device(
                "the logits have the wrong size".into(),
            ));
        }
        logits.copy_from_slice(&l);
        Ok(())
    }

    fn advance(&mut self, x: &[f32], pos: usize) -> Result<(), BackendError> {
        self.run(x, pos, 1, false).map(|_| ())
    }

    fn advance_many(&mut self, xs: &[f32], pos0: usize, n: usize) -> Result<(), BackendError> {
        self.run(xs, pos0, n, false).map(|_| ())
    }
}

/// What a stage says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageInfo {
    /// Where it was asked.
    pub addr: String,
    /// The model it serves.
    pub model: String,
    /// The layers it runs.
    pub layers: Range<usize>,
    /// Layers in the whole model.
    pub n_layer: usize,
    /// Whether it ends the network (output head).
    pub head: bool,
}

impl Pipeline {
    /// Asks every stage who it is. Each entry is the stage's answer or why it did not give one.
    #[must_use]
    pub fn inspect(&self) -> Vec<Result<StageInfo, String>> {
        self.stages
            .iter()
            .map(|addr| {
                let dev = |e: String| format!("{addr}: {e}");
                let sock = addr
                    .to_socket_addrs()
                    .map_err(|e| dev(e.to_string()))?
                    .next()
                    .ok_or_else(|| dev("no address".into()))?;
                let s = TcpStream::connect_timeout(&sock, Duration::from_secs(5))
                    .map_err(|e| dev(format!("cannot connect ({e})")))?;
                s.set_read_timeout(Some(Duration::from_secs(10)))
                    .and_then(|()| s.set_write_timeout(Some(Duration::from_secs(10))))
                    .map_err(|e| dev(e.to_string()))?;
                let mut ch = connect_chan(s, &self.secret).map_err(|e| dev(e.to_string()))?;
                ch.send(&[M_INFO]).map_err(|e| dev(e.to_string()))?;
                let r = ch.recv().map_err(|e| dev(e.to_string()))?;
                if r.first() != Some(&M_INFOR) || r.len() < 1 + 24 {
                    return Err(dev("an unexpected answer".into()));
                }
                let f = |i: usize| u32_at(&r, 1 + 4 * i).unwrap_or(0) as usize;
                Ok(StageInfo {
                    addr: addr.clone(),
                    model: String::from_utf8_lossy(&r[25..]).into_owned(),
                    layers: f(0)..f(1),
                    n_layer: f(5),
                    head: f(2) != 0,
                })
            })
            .collect()
    }

    /// A readable report on the pipeline and whether it can serve: every stage answers, they
    /// serve one model, and together they cover every layer once.
    #[must_use]
    pub fn report(&self) -> (String, bool) {
        let mut lines = Vec::new();
        let mut good = Vec::new();
        for r in self.inspect() {
            match r {
                Ok(i) => {
                    lines.push(format!(
                        "  {}: {} layers {}-{} of {}{}",
                        i.addr,
                        i.model,
                        i.layers.start,
                        i.layers.end,
                        i.n_layer,
                        if i.head { " (output head)" } else { "" }
                    ));
                    good.push(i);
                }
                Err(e) => lines.push(format!("  DOWN {e}")),
            }
        }
        let mut ok = good.len() == self.stages.len() && !good.is_empty();
        if ok {
            good.sort_by_key(|i| i.layers.start);
            if good.iter().any(|i| i.model != good[0].model) {
                lines.push("  the stages serve different models".into());
                ok = false;
            }
            let mut next = 0;
            for i in &good {
                if i.layers.start != next {
                    lines.push(format!(
                        "  layers {next}-{} are not served once",
                        i.layers.start
                    ));
                    ok = false;
                    break;
                }
                next = i.layers.end;
            }
            if ok && !(next == good[0].n_layer && good.last().is_some_and(|i| i.head)) {
                lines.push(format!(
                    "  the stages cover layers 0-{next} of {}",
                    good[0].n_layer
                ));
                ok = false;
            }
        }
        lines.push(if ok {
            "the pipeline is complete".into()
        } else {
            "the pipeline cannot serve as it is".into()
        });
        (lines.join("\n"), ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A listener on a free port and the address to reach it.
    fn pair() -> (TcpListener, String) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap().to_string();
        (l, a)
    }

    const SECRET: &[u8] = b"a shared secret of enough length";

    #[test]
    fn two_sides_with_the_same_secret_talk_and_frames_carry_their_bytes() {
        let (l, addr) = pair();
        let server = std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            let mut ch = accept_chan(s, SECRET).unwrap();
            let m = ch.recv().unwrap();
            let mut back = m.clone();
            back.reverse();
            ch.send(&back).unwrap();
            let m2 = ch.recv().unwrap();
            ch.send(&m2).unwrap();
        });
        let mut c = connect_chan(TcpStream::connect(&addr).unwrap(), SECRET).unwrap();
        c.send(b"hello").unwrap();
        assert_eq!(c.recv().unwrap(), b"olleh");
        c.send(&[]).unwrap();
        assert_eq!(c.recv().unwrap(), Vec::<u8>::new());
        server.join().unwrap();
    }

    #[test]
    fn a_wrong_secret_is_refused_by_both_sides() {
        let (l, addr) = pair();
        let server = std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            accept_chan(s, b"the stage has another secret!!").is_err()
        });
        let c = connect_chan(TcpStream::connect(&addr).unwrap(), SECRET);
        assert!(c.is_err());
        assert!(server.join().unwrap());
    }

    #[test]
    fn a_stranger_that_speaks_something_else_is_refused() {
        let (l, addr) = pair();
        let server = std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            accept_chan(s, SECRET).is_err()
        });
        let mut s = TcpStream::connect(&addr).unwrap();
        s.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        assert!(server.join().unwrap());
    }

    #[test]
    fn a_changed_or_replayed_frame_is_caught() {
        // A frame as the coordinator would write it, read by a stage at different counts.
        let key = [7u8; 32];
        let payload = b"hidden state".to_vec();
        let len = ((payload.len() + SEAL) as u32).to_le_bytes();
        let sealed = aead::seal(&key, &nonce(0, 0), &len, &payload);
        let mut frame = len.to_vec();
        frame.extend_from_slice(&sealed);
        let read_one = |bytes: Vec<u8>, got: u64| {
            let mut ch = Chan {
                s: Duplex(std::io::Cursor::new(bytes), Vec::new()),
                key,
                side: 1,
                sent: 0,
                got,
            };
            ch.recv()
        };
        assert_eq!(read_one(frame.clone(), 0).unwrap(), payload);
        assert!(
            read_one(frame.clone(), 1).is_err(),
            "a replay at another count"
        );
        let mut flipped = frame.clone();
        flipped[5] ^= 1;
        assert!(read_one(flipped, 0).is_err(), "a changed byte");
        let mut cut = frame.clone();
        cut.truncate(frame.len() - 3);
        assert!(read_one(cut, 0).is_err(), "a cut-short frame");
        let huge = (MAX_FRAME as u32 + 1).to_le_bytes().to_vec();
        assert!(read_one(huge, 0).is_err(), "a frame larger than the limit");
        // Nothing readable is on the wire.
        assert!(
            !frame.windows(6).any(|w| w == b"hidden"),
            "the bytes are sealed"
        );
    }

    /// A reader with somewhere to write, for a channel test without a socket.
    struct Duplex(std::io::Cursor<Vec<u8>>, Vec<u8>);
    impl Read for Duplex {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(b)
        }
    }
    impl Write for Duplex {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.1.write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn floats_round_trip_and_a_wrong_length_is_refused() {
        let v = [1.5f32, -0.25, 3.0e9, 0.0];
        let mut b = Vec::new();
        put_f32(&mut b, &v);
        assert_eq!(get_f32(&b, 4).unwrap(), v);
        assert!(get_f32(&b, 3).is_none());
        assert!(get_f32(&b[..b.len() - 1], 4).is_none());
    }

    #[test]
    fn secrets_must_be_long_enough_and_a_pipeline_needs_stages() {
        let d = std::env::temp_dir().join(format!("mouli-dist-secret-{}", std::process::id()));
        std::fs::write(&d, "short\n").unwrap();
        assert!(read_secret(d.to_str().unwrap()).is_err());
        std::fs::write(&d, "a secret that is long enough\n").unwrap();
        assert_eq!(
            read_secret(d.to_str().unwrap()).unwrap(),
            b"a secret that is long enough"
        );
        let _ = std::fs::remove_file(&d);
        assert!(Pipeline::new(vec![], SECRET.to_vec()).is_err());
        assert!(Pipeline::new(vec!["a:1".into()], b"short".to_vec()).is_err());
        assert!(Pipeline::new(vec!["a:1".into()], SECRET.to_vec()).is_ok());
    }
}
