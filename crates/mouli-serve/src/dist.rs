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

use mouli_crypto::hmac::hmac_sha256;
use mouli_crypto::{aead, x25519};
use mouli_llm::backend::{Backend, BackendError, Cpu, Decoder, DevicePlan, MatSource, Weights};
use mouli_llm::{Model, Session};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::{SocketAddr, UdpSocket};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::time::Instant;

const MAGIC: &[u8; 10] = b"MOULIPIPE2";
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
const M_PICKS: u8 = 7;
const M_DONE: u8 = 6;
const M_OTHER_MODEL: u8 = 254;
pub(crate) const M_ERROR: u8 = 255;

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
pub(crate) fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

pub(crate) fn random(n: usize) -> std::io::Result<Vec<u8>> {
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

pub(crate) fn bad(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.into())
}

/// A connection after the handshake: frames in both directions, each tagged.
pub(crate) struct Chan<S> {
    pub(crate) s: S,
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
    pub(crate) fn send(&mut self, payload: &[u8]) -> std::io::Result<()> {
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

    pub(crate) fn recv(&mut self) -> std::io::Result<Vec<u8>> {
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

/// A fresh key pair for one connection (the private half is never reused or stored).
fn ephemeral() -> std::io::Result<([u8; 32], [u8; 32])> {
    let mut sk = [0u8; 32];
    sk.copy_from_slice(&random(32)?);
    Ok((sk, x25519::public_key(&sk)))
}

/// The coordinator's side of the handshake. The shared secret proves who each side is; a fresh
/// Diffie-Hellman exchange makes the session key, so a recording of the traffic stays unreadable
/// even if the secret leaks later.
pub(crate) fn connect_chan<S: Read + Write>(mut s: S, secret: &[u8]) -> std::io::Result<Chan<S>> {
    let nc = random(NONCE)?;
    let (sk, cpub) = ephemeral()?;
    let mut hello = MAGIC.to_vec();
    hello.extend_from_slice(&nc);
    hello.extend_from_slice(&cpub);
    s.write_all(&hello)?;
    let mut reply = [0u8; NONCE + 32 + 32];
    s.read_exact(&mut reply)?;
    let (ns, rest) = reply.split_at(NONCE);
    let (spub, proof) = rest.split_at(32);
    let t = [&nc[..], ns, &cpub[..], spub].concat();
    let want = hmac_sha256(secret, &[b"srv", &t[..]].concat());
    if !same(proof, &want) {
        return Err(bad("the stage does not know the shared secret"));
    }
    let spub: [u8; 32] = spub.try_into().map_err(|_| bad("bad key"))?;
    let dh = x25519::shared_secret(&sk, &spub).ok_or_else(|| bad("a bad key exchange"))?;
    s.write_all(&hmac_sha256(secret, &[b"cli", &t[..]].concat()))?;
    s.flush()?;
    Ok(Chan {
        s,
        key: hmac_sha256(secret, &[b"key", &t[..], &dh[..]].concat()),
        side: 0,
        sent: 0,
        got: 0,
    })
}

/// A stage's side of the handshake.
pub(crate) fn accept_chan<S: Read + Write>(mut s: S, secret: &[u8]) -> std::io::Result<Chan<S>> {
    let mut hello = [0u8; MAGIC.len() + NONCE + 32];
    // The magic first, so a stranger who sends something shorter is refused at once.
    s.read_exact(&mut hello[..MAGIC.len()])?;
    if &hello[..MAGIC.len()] != MAGIC {
        return Err(bad("not a pipeline connection"));
    }
    s.read_exact(&mut hello[MAGIC.len()..])?;
    let nc = &hello[MAGIC.len()..MAGIC.len() + NONCE];
    let cpub: [u8; 32] = hello[MAGIC.len() + NONCE..]
        .try_into()
        .map_err(|_| bad("bad key"))?;
    let ns = random(NONCE)?;
    let (sk, spub) = ephemeral()?;
    let t = [nc, &ns[..], &cpub[..], &spub[..]].concat();
    let mut reply = ns.clone();
    reply.extend_from_slice(&spub);
    reply.extend_from_slice(&hmac_sha256(secret, &[b"srv", &t[..]].concat()));
    s.write_all(&reply)?;
    s.flush()?;
    let mut proof = [0u8; 32];
    s.read_exact(&mut proof)?;
    if !same(&proof, &hmac_sha256(secret, &[b"cli", &t[..]].concat())) {
        return Err(bad("the coordinator does not know the shared secret"));
    }
    let dh = x25519::shared_secret(&sk, &cpub).ok_or_else(|| bad("a bad key exchange"))?;
    Ok(Chan {
        s,
        key: hmac_sha256(secret, &[b"key", &t[..], &dh[..]].concat()),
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
#[derive(Clone)]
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
    /// Run the layers on this device (a GPU) when it can; the CPU otherwise. The model must have
    /// been given the same backend with `Model::set_backend`.
    pub device: Option<Arc<dyn Backend>>,
    /// Answer discovery probes (see [`discover`]) on this UDP port.
    pub discover_port: Option<u16>,
}

/// Where a stage's layers run for one connection.
enum Compute<'m> {
    Cpu(Box<Session<'m>>),
    Dev(Box<dyn Decoder>),
}

impl Compute<'_> {
    /// Runs the stage's layers on `x` at `pos`; with `want`, returns the logits too.
    fn step(
        &mut self,
        layers: &Range<usize>,
        x: &mut [f32],
        pos: usize,
        want: bool,
        n_vocab: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        match self {
            Compute::Cpu(s) => s
                .run_stage(layers.clone(), x, pos, want)
                .map(|o| o.map(<[f32]>::to_vec))
                .map_err(|e| format!("{e:?}")),
            Compute::Dev(d) => {
                if want {
                    let mut l = vec![0.0f32; n_vocab];
                    d.stage(x, pos, Some(&mut l)).map_err(|e| e.to_string())?;
                    Ok(Some(l))
                } else {
                    d.stage(x, pos, None).map_err(|e| e.to_string())?;
                    Ok(None)
                }
            }
        }
    }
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
    let tcp_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    std::thread::scope(|scope| {
        if let Some(port) = cfg.discover_port {
            match UdpSocket::bind(("0.0.0.0", port)) {
                Ok(sock) => {
                    let mut id = [0u8; 8];
                    if let Ok(r) = random(8) {
                        id.copy_from_slice(&r);
                    }
                    let info = StageAnnounce {
                        id,
                        tcp_port,
                        model: cfg.name.clone(),
                        layers: cfg.layers.clone(),
                        n_layer: c.n_layer,
                    };
                    let secret = &cfg.secret;
                    scope.spawn(move || answer_probes(&sock, secret, &info, stop));
                }
                Err(e) => eprintln!("mouli-serve stage: discovery on UDP {port} is off: {e}"),
            }
        }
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
    let head = cfg.layers.end == c.n_layer;
    let device = match &cfg.device {
        Some(_) => model
            .open_stage_decoder(cfg.layers.clone(), head, ctx)
            .map_err(|e| bad(format!("{e:?}")))?,
        None => None,
    };
    let mut session = match device {
        Some(d) => Compute::Dev(d),
        None => Compute::Cpu(Box::new(
            Session::new_cpu(model, ctx).map_err(|e| bad(format!("{e:?}")))?,
        )),
    };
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
        // 0: no answer wanted; 1: the last token's logits; 2: the greedy pick after each token.
        let want = m[9];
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
        let mut picks: Vec<u8> = Vec::new();
        for (i, x) in xs.chunks_mut(c.n_embd).enumerate() {
            let last = i == n - 1;
            let logits_here = head && (want == 2 || (want == 1 && last));
            match session.step(&cfg.layers, x, pos0 + i, logits_here, c.n_vocab) {
                Ok(Some(logits)) if want == 2 => {
                    let best = logits
                        .iter()
                        .enumerate()
                        .fold(
                            (0usize, f32::MIN),
                            |m, (k, &v)| if v > m.1 { (k, v) } else { m },
                        )
                        .0;
                    picks.extend_from_slice(&(best as u32).to_le_bytes());
                    if last {
                        let mut r = vec![M_PICKS];
                        r.extend_from_slice(&picks);
                        reply = Some(r);
                    }
                }
                Ok(Some(logits)) => {
                    let mut r = vec![M_LOGITS];
                    put_f32(&mut r, &logits);
                    reply = Some(r);
                }
                Ok(None) => {}
                Err(e) => {
                    failed = Some(e);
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
    stages: Stages,
    secret: Vec<u8>,
}

/// Where the stage list comes from.
#[derive(Debug)]
enum Stages {
    /// Given by the operator.
    Fixed(Vec<String>),
    /// Found on the local network, again whenever the last look is old.
    Found {
        ports: Vec<u16>,
        last: Mutex<Option<(Instant, Vec<String>)>>,
    },
}

/// How long a discovery result is used before looking again.
const DISCOVERY_AGE: Duration = Duration::from_secs(10);
/// How long a discovery waits for answers.
const DISCOVERY_WAIT: Duration = Duration::from_millis(1500);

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
        Ok(Pipeline {
            stages: Stages::Fixed(stages),
            secret,
        })
    }

    /// A pipeline whose stages are found on the local network: any stage started with the same
    /// secret and listening for probes on one of `ports` joins. The list is looked up again
    /// whenever it is older than ten seconds and a model is opened, so a stage that is started
    /// or stopped is noticed by the next request that needs a new session.
    ///
    /// # Errors
    /// The secret is too short or no port is given.
    pub fn discovering(ports: Vec<u16>, secret: Vec<u8>) -> Result<Self, String> {
        if ports.is_empty() {
            return Err("discovery needs a port".into());
        }
        if secret.len() < MIN_SECRET {
            return Err(format!(
                "the shared secret must be at least {MIN_SECRET} characters"
            ));
        }
        Ok(Pipeline {
            stages: Stages::Found {
                ports,
                last: Mutex::new(None),
            },
            secret,
        })
    }

    /// The stage addresses now: the given list, or what discovery finds.
    fn addrs(&self) -> Vec<String> {
        match &self.stages {
            Stages::Fixed(v) => v.clone(),
            Stages::Found { ports, last } => {
                let Ok(mut g) = last.lock() else {
                    return Vec::new();
                };
                if let Some((at, v)) = g.as_ref() {
                    if at.elapsed() < DISCOVERY_AGE && !v.is_empty() {
                        return v.clone();
                    }
                }
                let v = discover(&self.secret, ports, DISCOVERY_WAIT);
                *g = Some((Instant::now(), v.clone()));
                v
            }
        }
    }

    /// Drops what discovery found, so the next use looks again.
    fn forget(&self) {
        if let Stages::Found { last, .. } = &self.stages {
            if let Ok(mut g) = last.lock() {
                *g = None;
            }
        }
    }
}

fn open_stage_with(
    secret: &[u8],
    addr: &str,
    ctx: usize,
    fp: &[u8; 32],
) -> Result<Opened, BackendError> {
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
    let mut ch = connect_chan(s, secret).map_err(|e| dev(e.to_string()))?;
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
        let r = self.open_decoder(plan, max_ctx);
        if r.is_err() {
            // What discovery found may be stale: look again next time.
            self.forget();
        }
        r
    }
}

impl Pipeline {
    fn open_decoder(
        &self,
        plan: &DevicePlan,
        max_ctx: usize,
    ) -> Result<Option<Box<dyn Decoder>>, BackendError> {
        let fp = fingerprint(&plan.config);
        let mut ready = Vec::new();
        let addrs = self.addrs();
        if addrs.is_empty() {
            return Err(BackendError::Device(
                "no pipeline stage answered (is `mouli-serve stage` running with the same secret?)"
                    .into(),
            ));
        }
        for addr in &addrs {
            match open_stage_with(&self.secret, addr, max_ctx, &fp)? {
                // A stage of another model is not part of this one's pipeline.
                Opened::OtherModel => {}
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
        if ready.is_empty() {
            return Ok(None);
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
        // What each stage was sent is kept so a stage that goes away can be replaced and brought
        // up to date; not for a context so long that this would take too much memory.
        let keep = max_ctx * plan.config.n_embd * 4 <= REPLAY_LIMIT;
        Ok(Some(Box::new(Remote {
            hops: ready
                .into_iter()
                .map(|(layers, _, chan, addr)| Hop {
                    chan,
                    addr,
                    layers,
                    sent: Vec::new(),
                    keep,
                })
                .collect(),
            n_embd: plan.config.n_embd,
            n_vocab: plan.config.n_vocab,
            again: Again {
                secret: self.secret.clone(),
                ctx: max_ctx,
                fp,
                source: match &self.stages {
                    Stages::Fixed(v) => Source::Fixed(v.clone()),
                    Stages::Found { ports, .. } => Source::Ports(ports.clone()),
                },
            },
        })))
    }
}

/// The most memory kept per stage to replay its input after a replacement.
const REPLAY_LIMIT: usize = 256 << 20;
/// How long a lost stage is waited for (or searched for) before the request fails.
const RECOVERY_TIME: Duration = Duration::from_secs(30);
/// Prompt tokens replayed to a replacement stage in one step.
const REPLAY_CHUNK: usize = 64;

/// One stage as a session sees it.
struct Hop {
    chan: Chan<TcpStream>,
    addr: String,
    layers: Range<usize>,
    /// The hidden states this stage has been given, position by position, so a replacement can
    /// be brought up to date. Empty and unused when `keep` is false.
    sent: Vec<f32>,
    keep: bool,
}

/// Where to look for a replacement stage.
enum Source {
    Fixed(Vec<String>),
    Ports(Vec<u16>),
}

/// What it takes to open a connection to a replacement stage.
struct Again {
    secret: Vec<u8>,
    ctx: usize,
    fp: [u8; 32],
    source: Source,
}

/// A session spread over the stages: one connection to each.
struct Remote {
    hops: Vec<Hop>,
    n_embd: usize,
    n_vocab: usize,
    again: Again,
}

/// What came back from one exchange with a stage.
enum Exchange {
    /// The stage answered.
    Reply(Vec<u8>),
    /// The connection failed: the stage may be gone.
    Lost(std::io::Error),
}

fn exchange(hop: &mut Hop, pos0: usize, n: usize, want: u8, hidden: &[f32]) -> Exchange {
    let mut m = vec![M_STEP];
    m.extend_from_slice(&(pos0 as u32).to_le_bytes());
    m.extend_from_slice(&(n as u32).to_le_bytes());
    m.push(want);
    put_f32(&mut m, hidden);
    if let Err(e) = hop.chan.send(&m) {
        return Exchange::Lost(e);
    }
    match hop.chan.recv() {
        Ok(r) => Exchange::Reply(r),
        Err(e) => Exchange::Lost(e),
    }
}

impl Remote {
    /// Finds a stage for `hop`'s layers (the same one back again, or another that serves them),
    /// gives it everything `hop` had been sent, and makes it the hop's connection.
    fn replace(&self, hop: &mut Hop, n_embd: usize) -> Result<(), String> {
        let end = Instant::now() + RECOVERY_TIME;
        loop {
            let addrs = match &self.again.source {
                Source::Fixed(v) => v.clone(),
                Source::Ports(p) => discover(&self.again.secret, p, DISCOVERY_WAIT),
            };
            for addr in addrs {
                let Ok(Opened::Ready {
                    chan, layers, head, ..
                }) = open_stage_with(&self.again.secret, &addr, self.again.ctx, &self.again.fp)
                else {
                    continue;
                };
                let _ = head;
                if layers != hop.layers {
                    continue;
                }
                let mut fresh = Hop {
                    chan,
                    addr: addr.clone(),
                    layers: layers.clone(),
                    sent: Vec::new(),
                    keep: false,
                };
                let have = hop.sent.len() / n_embd;
                let mut at = 0;
                let mut ok = true;
                while at < have {
                    let n = (have - at).min(REPLAY_CHUNK);
                    let part = &hop.sent[at * n_embd..(at + n) * n_embd];
                    match exchange(&mut fresh, at, n, 0, part) {
                        Exchange::Reply(r) if matches!(r.first(), Some(&(M_HIDDEN | M_DONE))) => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    at += n;
                }
                if ok {
                    eprintln!(
                        "mouli-serve: stage {} was replaced by {addr} ({have} positions replayed)",
                        hop.addr
                    );
                    hop.chan = fresh.chan;
                    hop.addr = addr;
                    return Ok(());
                }
            }
            if Instant::now() >= end {
                return Err(format!(
                    "no stage for layers {}-{} came back within {} s",
                    hop.layers.start,
                    hop.layers.end,
                    RECOVERY_TIME.as_secs()
                ));
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    /// Sends `n` consecutive tokens' hidden states (`xs`, the first at `pos0`) through every
    /// stage. With `want`, the last token's logits come back. A stage that stops answering is
    /// replaced and brought up to date, and the step goes on.
    fn run(
        &mut self,
        xs: &[f32],
        pos0: usize,
        n: usize,
        want: bool,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        self.run_as(xs, pos0, n, u8::from(want))
    }

    /// [`Remote::run`] asking for the greedy pick after each of the `n` tokens (as token numbers).
    fn run_picks(&mut self, xs: &[f32], pos0: usize, n: usize) -> Result<Vec<u32>, BackendError> {
        let r = self
            .run_as(xs, pos0, n, 2)?
            .ok_or_else(|| BackendError::Device("no picks came back".into()))?;
        Ok(r.iter().map(|&v| v as u32).collect())
    }

    /// `want` is 0 (nothing back), 1 (the last token's logits) or 2 (the pick after each token,
    /// returned as floats holding token numbers, exact up to 16 million).
    fn run_as(
        &mut self,
        xs: &[f32],
        pos0: usize,
        n: usize,
        want: u8,
    ) -> Result<Option<Vec<f32>>, BackendError> {
        if n == 0 || n > MAX_STEP_TOKENS || xs.len() != n * self.n_embd {
            return Err(BackendError::Device(
                "the hidden states have the wrong size".into(),
            ));
        }
        let n_embd = self.n_embd;
        let mut hidden = xs.to_vec();
        let last = self.hops.len().saturating_sub(1);
        for i in 0..self.hops.len() {
            // Going back to an earlier position overwrites the cache there: forget what came after.
            let mut hops = std::mem::take(&mut self.hops);
            let hop = &mut hops[i];
            if hop.keep {
                if hop.sent.len() >= pos0 * n_embd {
                    hop.sent.truncate(pos0 * n_embd);
                } else {
                    // A gap: this stage cannot be replayed from here on.
                    hop.keep = false;
                    hop.sent = Vec::new();
                }
            }
            let mut tries = 0;
            let reply = loop {
                match exchange(hop, pos0, n, if i == last { want } else { 0 }, &hidden) {
                    Exchange::Reply(r) => break Ok(r),
                    Exchange::Lost(e) => {
                        tries += 1;
                        if !hop.keep || tries > 3 {
                            break Err(BackendError::Device(format!(
                                "stage {} (layers {}-{}) is not answering: {e}",
                                hop.addr, hop.layers.start, hop.layers.end
                            )));
                        }
                        if let Err(why) = self.replace(hop, n_embd) {
                            break Err(BackendError::Device(format!(
                                "stage {} (layers {}-{}) is gone: {e}; {why}",
                                hop.addr, hop.layers.start, hop.layers.end
                            )));
                        }
                    }
                }
            };
            let outcome = reply.and_then(|r| match (r.first(), i == last) {
                (Some(&M_HIDDEN), false) => {
                    if hop.keep {
                        hop.sent.extend_from_slice(&hidden);
                    }
                    hidden = get_f32(&r[1..], n * n_embd).ok_or_else(|| {
                        BackendError::Device(format!("stage {} sent a bad hidden state", hop.addr))
                    })?;
                    Ok(None)
                }
                (Some(&M_PICKS), true) if want == 2 && r.len() == 1 + n * 4 => {
                    if hop.keep {
                        hop.sent.extend_from_slice(&hidden);
                    }
                    let ids = (0..n)
                        .map(|k| {
                            let b = &r[1 + 4 * k..5 + 4 * k];
                            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32
                        })
                        .collect();
                    Ok(Some(Some(ids)))
                }
                (Some(&M_LOGITS), true) if want == 1 => {
                    if hop.keep {
                        hop.sent.extend_from_slice(&hidden);
                    }
                    get_f32(&r[1..], self.n_vocab)
                        .map(|l| Some(Some(l)))
                        .ok_or_else(|| {
                            BackendError::Device(format!("stage {} sent bad logits", hop.addr))
                        })
                }
                (Some(&M_DONE), true) if want == 0 => {
                    if hop.keep {
                        hop.sent.extend_from_slice(&hidden);
                    }
                    Ok(Some(None))
                }
                (Some(&M_ERROR), _) => Err(BackendError::Device(format!(
                    "stage {} (layers {}-{}): {}",
                    hop.addr,
                    hop.layers.start,
                    hop.layers.end,
                    String::from_utf8_lossy(&r[1..])
                ))),
                _ => Err(BackendError::Device(format!(
                    "stage {} gave an unexpected answer",
                    hop.addr
                ))),
            });
            self.hops = hops;
            match outcome? {
                None => {}
                Some(done) => return Ok(done),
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

    /// Checking guesses costs the output head for every guessed token, which only pays when a
    /// round trip over the network costs more than that (a slow link); on a fast network it
    /// makes things slower. So it is off unless `MOULI_PIPELINE_SPECULATE=1`.
    fn supports_picks(&self) -> bool {
        std::env::var_os("MOULI_PIPELINE_SPECULATE").is_some_and(|v| v == "1")
    }

    fn forward_picks(
        &mut self,
        xs: &[f32],
        pos0: usize,
        n: usize,
    ) -> Result<Vec<u32>, BackendError> {
        self.run_picks(xs, pos0, n)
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
        self.addrs()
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

    /// A readable report on the pipeline and whether it can serve: every stage answers, and for
    /// each model the stages together cover every layer once.
    #[must_use]
    pub fn report(&self) -> (String, bool) {
        let results = self.inspect();
        let total = results.len();
        let mut lines = Vec::new();
        let mut good = Vec::new();
        for r in results {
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
        let mut ok = total > 0 && good.len() == total;
        let mut models: Vec<String> = good.iter().map(|i| i.model.clone()).collect();
        models.sort();
        models.dedup();
        for m in &models {
            let mut mine: Vec<&StageInfo> = good.iter().filter(|i| &i.model == m).collect();
            mine.sort_by_key(|i| i.layers.start);
            let mut next = 0;
            let mut problem = None;
            for i in &mine {
                if i.layers.start != next {
                    problem = Some(format!(
                        "layers {next}-{} are not served once",
                        i.layers.start
                    ));
                    break;
                }
                next = i.layers.end;
            }
            if problem.is_none()
                && !(next == mine[0].n_layer && mine.last().is_some_and(|i| i.head))
            {
                problem = Some(format!(
                    "the stages cover layers 0-{next} of {}",
                    mine[0].n_layer
                ));
            }
            if let Some(p) = problem {
                lines.push(format!("  {m}: {p}"));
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

// ---- Finding stages on the local network -------------------------------------------------

const PROBE: &[u8; 10] = b"MOULIDISC1";
const ANSWER: &[u8; 10] = b"MOULIDISR1";
/// A probe is padded to this size; an answer is never larger, so a probe cannot be used to make
/// a bigger packet go somewhere else.
const DATAGRAM: usize = 128;
/// The default UDP port a stage listens on for probes.
pub const DISCOVERY_PORT: u16 = 8091;

/// What a stage tells a probe.
struct StageAnnounce {
    id: [u8; 8],
    tcp_port: u16,
    model: String,
    layers: Range<usize>,
    n_layer: usize,
}

fn probe_proof(secret: &[u8], nonce: &[u8]) -> [u8; 32] {
    hmac_sha256(secret, &[b"probe", nonce].concat())
}

fn answer_body(a: &StageAnnounce, nonce: &[u8]) -> Vec<u8> {
    let mut name: Vec<u8> = a.model.bytes().take(40).collect();
    let mut b = ANSWER.to_vec();
    b.extend_from_slice(nonce);
    b.extend_from_slice(&a.id);
    b.extend_from_slice(&a.tcp_port.to_le_bytes());
    for v in [a.n_layer, a.layers.start, a.layers.end] {
        b.extend_from_slice(&(v as u32).to_le_bytes());
    }
    b.push(name.len() as u8);
    b.append(&mut name);
    b
}

/// A stage's side: answers probes that prove the shared secret, until `stop`.
fn answer_probes(sock: &UdpSocket, secret: &[u8], info: &StageAnnounce, stop: &AtomicBool) {
    let _ = sock.set_read_timeout(Some(Duration::from_millis(500)));
    let mut buf = [0u8; 512];
    while !stop.load(Ordering::SeqCst) {
        let Ok((n, from)) = sock.recv_from(&mut buf) else {
            continue;
        };
        let nonce_at = PROBE.len();
        if n != DATAGRAM || &buf[..PROBE.len()] != PROBE {
            continue;
        }
        let nonce = &buf[nonce_at..nonce_at + NONCE];
        let proof = &buf[nonce_at + NONCE..nonce_at + NONCE + 32];
        if !same(proof, &probe_proof(secret, nonce)) {
            continue;
        }
        let mut reply = answer_body(info, nonce);
        let mac = hmac_sha256(secret, &[b"answer", &reply[..]].concat());
        reply.extend_from_slice(&mac);
        debug_assert!(reply.len() <= DATAGRAM);
        let _ = sock.send_to(&reply, from);
    }
}

/// Asks the local network which stages are there: sends an authenticated probe to the broadcast
/// address (and to this machine) on each of `ports` and collects the answers for `wait`. Only
/// stages that know `secret` answer, and only answers that prove it are believed. Broadcasts do
/// not cross routers: stages on other networks need `--pipeline ADDR,ADDR`.
#[must_use]
pub fn discover(secret: &[u8], ports: &[u16], wait: Duration) -> Vec<String> {
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return Vec::new();
    };
    let _ = sock.set_broadcast(true);
    let Ok(nonce) = random(NONCE) else {
        return Vec::new();
    };
    let mut probe = PROBE.to_vec();
    probe.extend_from_slice(&nonce);
    probe.extend_from_slice(&probe_proof(secret, &nonce));
    probe.resize(DATAGRAM, 0);
    for &p in ports {
        for target in ["255.255.255.255", "127.0.0.1"] {
            let _ = sock.send_to(&probe, (target, p));
        }
    }
    let end = Instant::now() + wait;
    let mut found: Vec<([u8; 8], Vec<SocketAddr>)> = Vec::new();
    let mut buf = [0u8; 512];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let _ = sock.set_read_timeout(Some(left));
        let Ok((n, from)) = sock.recv_from(&mut buf) else {
            break;
        };
        if n < ANSWER.len() + NONCE + 8 + 2 + 12 + 1 + 32 || &buf[..ANSWER.len()] != ANSWER {
            continue;
        }
        let body = &buf[..n - 32];
        if !same(
            &buf[n - 32..n],
            &hmac_sha256(secret, &[b"answer", body].concat()),
        ) {
            continue;
        }
        if &body[ANSWER.len()..ANSWER.len() + NONCE] != nonce.as_slice() {
            continue;
        }
        let at = ANSWER.len() + NONCE;
        let id: [u8; 8] = body[at..at + 8].try_into().unwrap_or([0; 8]);
        let port = u16::from_le_bytes([body[at + 8], body[at + 9]]);
        let addr = SocketAddr::new(from.ip(), port);
        // The same stage answers a probe once per way it can be reached (this machine, the
        // network); keep each way, in the order the answers came, and use the first that works.
        match found.iter_mut().find(|(i, _)| *i == id) {
            Some((_, ways)) => ways.push(addr),
            None => found.push((id, vec![addr])),
        }
    }
    let mut out: Vec<String> = found
        .into_iter()
        .filter_map(|(_, ways)| {
            ways.into_iter()
                .find(|a| TcpStream::connect_timeout(a, Duration::from_millis(500)).is_ok())
                .map(|a| a.to_string())
        })
        .collect();
    out.sort();
    out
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

    /// A cheap deterministic generator for the fuzz tests.
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn random_and_bent_handshakes_never_panic_or_succeed() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut good = MAGIC.to_vec();
        good.extend_from_slice(&[7u8; NONCE + 32]);
        for round in 0..3000 {
            let mut bytes = if round % 3 == 0 {
                (0..(xorshift(&mut st) % 120) as usize)
                    .map(|_| xorshift(&mut st) as u8)
                    .collect()
            } else {
                good.clone()
            };
            if round % 3 == 2 && !bytes.is_empty() {
                let at = (xorshift(&mut st) as usize) % bytes.len();
                bytes[at] ^= 1 << (xorshift(&mut st) % 8);
            }
            // The proof the stage waits for is missing or wrong, so every attempt must end in an error.
            let r = accept_chan(Duplex(std::io::Cursor::new(bytes), Vec::new()), SECRET);
            assert!(r.is_err(), "round {round} was let in");
        }
    }

    #[test]
    fn random_frames_after_a_good_handshake_are_errors_not_panics() {
        let mut st = 0x1234_5678_9abc_def1u64;
        for round in 0..3000 {
            let n = (xorshift(&mut st) % 200) as usize;
            let bytes: Vec<u8> = (0..n).map(|_| xorshift(&mut st) as u8).collect();
            let mut ch = Chan {
                s: Duplex(std::io::Cursor::new(bytes), Vec::new()),
                key: [3u8; 32],
                side: 1,
                sent: 0,
                got: 0,
            };
            assert!(
                ch.recv().is_err(),
                "round {round}: random bytes passed the check"
            );
        }
        // And the message parsers take any bytes.
        for _ in 0..3000 {
            let n = (xorshift(&mut st) % 64) as usize;
            let b: Vec<u8> = (0..n).map(|_| xorshift(&mut st) as u8).collect();
            let _ = get_f32(&b, (xorshift(&mut st) % 20) as usize);
            let _ = u32_at(&b, (xorshift(&mut st) % 80) as usize);
        }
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

    /// A stage that answers probes on a free UDP port, for as long as the returned flag is false.
    fn announcing(
        secret: &'static [u8],
        port_tcp: u16,
        layers: Range<usize>,
    ) -> (u16, std::sync::Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = sock.local_addr().unwrap().port();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let s2 = std::sync::Arc::clone(&stop);
        let h = std::thread::spawn(move || {
            let info = StageAnnounce {
                id: [port_tcp as u8; 8],
                tcp_port: port_tcp,
                model: "tiny-model".into(),
                layers,
                n_layer: 4,
            };
            answer_probes(&sock, secret, &info, &s2);
        });
        (port, stop, h)
    }

    #[test]
    fn stages_with_the_secret_are_found_and_others_stay_silent() {
        // Real listeners: a stage that cannot be connected to is not reported.
        let (l1, l2) = (
            TcpListener::bind("127.0.0.1:0").unwrap(),
            TcpListener::bind("127.0.0.1:0").unwrap(),
        );
        let (t1, t2) = (
            l1.local_addr().unwrap().port(),
            l2.local_addr().unwrap().port(),
        );
        let (p1, stop1, h1) = announcing(SECRET, t1, 0..2);
        let (p2, stop2, h2) = announcing(SECRET, t2, 2..4);
        let found = discover(SECRET, &[p1, p2], Duration::from_millis(600));
        let mut want = vec![format!("127.0.0.1:{t1}"), format!("127.0.0.1:{t2}")];
        want.sort();
        assert_eq!(found, want);
        let wrong = discover(
            b"a different secret entirely!!",
            &[p1, p2],
            Duration::from_millis(400),
        );
        assert!(
            wrong.is_empty(),
            "a probe without the secret gets no answer"
        );
        // A port nobody listens on finds nothing, and does not hang.
        let t = Instant::now();
        assert!(discover(SECRET, &[1], Duration::from_millis(300)).is_empty());
        assert!(t.elapsed() < Duration::from_secs(3));
        for (s, h) in [(stop1, h1), (stop2, h2)] {
            s.store(true, Ordering::SeqCst);
            h.join().unwrap();
        }
    }

    #[test]
    fn an_answer_is_never_bigger_than_a_probe_and_forged_answers_are_ignored() {
        let a = StageAnnounce {
            id: [1; 8],
            tcp_port: 1,
            model: "x".repeat(200),
            layers: 0..1,
            n_layer: 1,
        };
        let body = answer_body(&a, &[0u8; NONCE]);
        assert!(body.len() + 32 <= DATAGRAM, "{}", body.len());
        // Someone answers a probe with a forged answer: a made-up proof is not believed.
        let fake = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = fake.local_addr().unwrap().port();
        fake.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let h = std::thread::spawn(move || {
            let mut buf = [0u8; 512];
            let (_, from) = fake.recv_from(&mut buf).unwrap();
            let mut r = answer_body(&a, &buf[10..26]);
            r.extend_from_slice(&[7u8; 32]);
            fake.send_to(&r, from).unwrap();
        });
        assert!(discover(SECRET, &[port], Duration::from_millis(500)).is_empty());
        h.join().unwrap();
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
