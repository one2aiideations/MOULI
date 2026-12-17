//! Weights from other machines. A machine that has a model file can seed it (`mouli-serve seed`);
//! a stage that has nothing on disk fetches just the header and the tensors of its own layers,
//! in 1 MiB chunks, each checked against a SHA-256 list before it is written.
//!
//! The stage keeps a file of the model's full size with only the chunks it needs filled in (a
//! sparse file), so the engine opens it like any other model and, since a stage only reads its own
//! layers, never touches the empty parts. Chunks already there and correct are not fetched again, so
//! a stopped download resumes and a new layer range adds only what is missing.
//!
//! All traffic uses the same encrypted, authenticated channel as the pipeline. The chunk list
//! can also be pinned: `--weights-sha256 ROOT` makes the stage refuse any file whose list does not
//! hash to `ROOT`, so a machine that holds a different or altered model cannot supply it.

use crate::dist::{accept_chan, bad, connect_chan, same, Chan, M_ERROR};
use mouli_llm::gguf::{parse_header_only, Gguf};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Read;
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

/// Bytes in a chunk.
pub const CHUNK: u32 = 1 << 20;
const M_MANIFEST: u8 = 20;
const M_MANIFEST_REPLY: u8 = 21;
const M_CHUNK: u8 = 22;
const M_CHUNK_REPLY: u8 = 23;
/// Largest model size accepted (1 PiB), so sizes cannot overflow later arithmetic.
const MAX_SIZE: u64 = 1 << 50;

/// A model file's size, where its tensor data starts, and the SHA-256 of each chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// File size in bytes.
    pub size: u64,
    /// Bytes per chunk (the last chunk may be shorter).
    pub chunk: u32,
    /// Where the tensor data starts (the end of the header).
    pub data_start: u64,
    /// SHA-256 of each chunk, in order.
    pub hashes: Vec<[u8; 32]>,
}

impl Manifest {
    /// One hash over everything in the manifest: what `--weights-sha256` pins.
    #[must_use]
    pub fn root(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"mouli-weights-1");
        h.update(self.size.to_le_bytes());
        h.update(self.chunk.to_le_bytes());
        h.update(self.data_start.to_le_bytes());
        for x in &self.hashes {
            h.update(x);
        }
        h.finalize().into()
    }

    fn encode(&self) -> Vec<u8> {
        let mut o = vec![M_MANIFEST_REPLY];
        o.extend_from_slice(&self.size.to_le_bytes());
        o.extend_from_slice(&self.chunk.to_le_bytes());
        o.extend_from_slice(&self.data_start.to_le_bytes());
        o.extend_from_slice(&(self.hashes.len() as u32).to_le_bytes());
        for x in &self.hashes {
            o.extend_from_slice(x);
        }
        o
    }

    fn decode(b: &[u8]) -> Option<Manifest> {
        if b.first() != Some(&M_MANIFEST_REPLY) || b.len() < 25 {
            return None;
        }
        let size = u64::from_le_bytes(b[1..9].try_into().ok()?);
        let chunk = u32::from_le_bytes(b[9..13].try_into().ok()?);
        let data_start = u64::from_le_bytes(b[13..21].try_into().ok()?);
        let n = u32::from_le_bytes(b[21..25].try_into().ok()?) as usize;
        if size == 0 || size > MAX_SIZE || !(4096..=8 << 20).contains(&chunk) || data_start > size {
            return None;
        }
        if n as u64 != size.div_ceil(u64::from(chunk)) || b.len() != 25 + n * 32 {
            return None;
        }
        let hashes = (0..n)
            .map(|k| <[u8; 32]>::try_from(&b[25 + k * 32..57 + k * 32]).unwrap_or([0; 32]))
            .collect();
        Some(Manifest {
            size,
            chunk,
            data_start,
            hashes,
        })
    }

    /// Reads a whole model file and hashes it.
    ///
    /// # Errors
    /// The file cannot be read, or is not a GGUF file.
    pub fn build(path: &Path) -> std::io::Result<Manifest> {
        let mut f = std::fs::File::open(path)?;
        let size = f.metadata()?.len();
        if size == 0 || size > MAX_SIZE {
            return Err(bad("the file has an impossible size"));
        }
        let data_start = header_end(&f, size)?;
        let mut hashes = Vec::new();
        let mut buf = vec![0u8; CHUNK as usize];
        let mut left = size;
        while left > 0 {
            let n = left.min(u64::from(CHUNK)) as usize;
            f.read_exact(&mut buf[..n])?;
            hashes.push(Sha256::digest(&buf[..n]).into());
            left -= n as u64;
        }
        Ok(Manifest {
            size,
            chunk: CHUNK,
            data_start,
            hashes,
        })
    }

    /// The byte range of chunk `i`.
    fn span(&self, i: usize) -> Range<u64> {
        let a = i as u64 * u64::from(self.chunk);
        a..(a + u64::from(self.chunk)).min(self.size)
    }
}

/// Where a model file's header ends: the header is parsed from a growing prefix of the file.
fn header_end(f: &std::fs::File, size: u64) -> std::io::Result<u64> {
    let mut want = 4u64 << 20;
    loop {
        let n = want.min(size) as usize;
        let mut buf = vec![0u8; n];
        f.read_exact_at(&mut buf, 0)?;
        match parse_header_only(&buf) {
            Ok(g) => return Ok(g.data_start),
            Err(e) => {
                if n as u64 >= size || want >= 1 << 30 {
                    return Err(bad(format!("not a model file: {e:?}")));
                }
                want *= 4;
            }
        }
    }
}

/// The byte ranges of a model file a stage running `layers` reads: its layers' tensors, the output
/// tensors when it ends the network (the token table too, which a model without a separate output
/// matrix uses for it), and the small tensors that belong to no layer.
#[must_use]
pub fn wanted(g: &Gguf, layers: &Range<usize>, n_layer: usize) -> Vec<Range<u64>> {
    let head = layers.end == n_layer;
    let tied = g.tensor("output.weight").is_none();
    let mut out = Vec::new();
    for t in g.tensors() {
        let keep = if let Some(rest) = t.name.strip_prefix("blk.") {
            rest.split('.')
                .next()
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| layers.contains(&n))
        } else if t.name == "token_embd.weight" {
            head && tied
        } else if t.name.starts_with("output") {
            head
        } else {
            true
        };
        if keep {
            if let Ok(r) = t.data_range(g.data_start) {
                out.push(r);
            }
        }
    }
    out
}

fn plain_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

/// What a seeding server shares.
pub struct SeedConfig {
    /// The folder with `NAME.gguf` files.
    pub dir: PathBuf,
    /// The shared secret.
    pub secret: Vec<u8>,
    /// Connections served at once.
    pub max_connections: usize,
}

type Cache = Mutex<HashMap<String, (u64, SystemTime, Arc<Manifest>)>>;

fn manifest_for(
    cfg: &SeedConfig,
    cache: &Cache,
    build: &Mutex<()>,
    name: &str,
) -> std::io::Result<Arc<Manifest>> {
    let path = cfg.dir.join(format!("{name}.gguf"));
    let meta = std::fs::metadata(&path)?;
    let stamp = (
        meta.len(),
        meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
    );
    let fresh = || -> Option<Arc<Manifest>> {
        let c = cache.lock().ok()?;
        c.get(name)
            .filter(|(l, m, _)| (*l, *m) == stamp)
            .map(|(_, _, m)| Arc::clone(m))
    };
    if let Some(m) = fresh() {
        return Ok(m);
    }
    // One file is hashed at a time; a second request for it waits and then finds it done.
    let _one = build.lock().map_err(|_| bad("poisoned"))?;
    if let Some(m) = fresh() {
        return Ok(m);
    }
    eprintln!("mouli-serve seed: hashing {name}");
    let m = Arc::new(Manifest::build(&path)?);
    eprintln!(
        "mouli-serve seed: {name}: {} chunks, root {}",
        m.hashes.len(),
        hex(&m.root())
    );
    cache
        .lock()
        .map_err(|_| bad("poisoned"))?
        .insert(name.to_string(), (stamp.0, stamp.1, Arc::clone(&m)));
    Ok(m)
}

/// Hex text of bytes.
#[must_use]
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Reads a 64-digit hex text into 32 bytes.
#[must_use]
pub fn unhex(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(o)
}

fn seed_connection(
    conn: TcpStream,
    cfg: &SeedConfig,
    cache: &Cache,
    build: &Mutex<()>,
) -> std::io::Result<()> {
    let _ = conn.set_nodelay(true);
    conn.set_read_timeout(Some(Duration::from_secs(5)))?;
    conn.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut ch = accept_chan(conn, &cfg.secret)?;
    ch.s.set_read_timeout(Some(Duration::from_secs(120)))?;
    let mut open: HashMap<String, std::fs::File> = HashMap::new();
    loop {
        let m = ch.recv()?;
        let fail = |ch: &mut Chan<TcpStream>, msg: &str| {
            let mut e = vec![M_ERROR];
            e.extend_from_slice(msg.as_bytes());
            ch.send(&e)
        };
        match m.first() {
            Some(&M_MANIFEST) => {
                let name = String::from_utf8_lossy(&m[1..]).to_string();
                if !plain_name(&name) {
                    fail(&mut ch, "a model name is letters, digits and _ . - only")?;
                    continue;
                }
                match manifest_for(cfg, cache, build, &name) {
                    Ok(man) => ch.send(&man.encode())?,
                    Err(e) => fail(&mut ch, &format!("no such model here ({e})"))?,
                }
            }
            Some(&M_CHUNK) if m.len() > 5 => {
                let idx = u32::from_le_bytes([m[1], m[2], m[3], m[4]]) as usize;
                let name = String::from_utf8_lossy(&m[5..]).to_string();
                if !plain_name(&name) {
                    fail(&mut ch, "bad model name")?;
                    continue;
                }
                let man = match manifest_for(cfg, cache, build, &name) {
                    Ok(x) => x,
                    Err(e) => {
                        fail(&mut ch, &format!("no such model here ({e})"))?;
                        continue;
                    }
                };
                if idx >= man.hashes.len() {
                    fail(&mut ch, "no such chunk")?;
                    continue;
                }
                if !open.contains_key(&name) {
                    open.insert(
                        name.clone(),
                        std::fs::File::open(cfg.dir.join(format!("{name}.gguf")))?,
                    );
                }
                let span = man.span(idx);
                let mut out = vec![0u8; 1 + (span.end - span.start) as usize];
                out[0] = M_CHUNK_REPLY;
                if let Some(f) = open.get(&name) {
                    f.read_exact_at(&mut out[1..], span.start)?;
                }
                // The file changed since it was hashed: say so rather than send bytes that
                // would fail the receiver's check.
                if Sha256::digest(&out[1..])[..] != man.hashes[idx][..] {
                    fail(&mut ch, "the file changed while it was being served")?;
                    continue;
                }
                ch.send(&out)?;
            }
            _ => fail(&mut ch, "expected a manifest or chunk request")?,
        }
    }
}

/// Shares the model files in `cfg.dir` until `stop` is set.
///
/// # Errors
/// Never in practice; kept for symmetry with the stage server.
pub fn serve_seed(
    listener: &TcpListener,
    cfg: &SeedConfig,
    stop: &AtomicBool,
) -> Result<(), String> {
    let cache: Cache = Mutex::new(HashMap::new());
    let build = Mutex::new(());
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
            let (active, cache, build) = (&active, &cache, &build);
            scope.spawn(move || {
                if let Err(e) = seed_connection(conn, cfg, cache, build) {
                    if e.kind() != std::io::ErrorKind::UnexpectedEof {
                        eprintln!("mouli-serve seed: connection ended: {e}");
                    }
                }
                active.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    Ok(())
}

/// What to fetch and from where.
pub struct Fetch<'a> {
    /// `host:port` of each machine that seeds this model; chunks are taken from all of them at once.
    pub peers: &'a [String],
    /// The shared secret.
    pub secret: &'a [u8],
    /// The model's name (the file without `.gguf`).
    pub name: &'a str,
    /// The layers this stage will run.
    pub layers: Range<usize>,
    /// Where to keep the partial file (`NAME.gguf` inside).
    pub cache_dir: &'a Path,
    /// If set, the manifest must hash to this.
    pub pin: Option<[u8; 32]>,
}

/// What a fetch did.
#[derive(Debug)]
pub struct Fetched {
    /// The file to open.
    pub path: PathBuf,
    /// Chunks downloaded now.
    pub downloaded: usize,
    /// Chunks that were already there and correct.
    pub reused: usize,
    /// The root of the chunk list, to pin next time.
    pub root: [u8; 32],
}

fn dial(addr: &str, secret: &[u8]) -> std::io::Result<Chan<TcpStream>> {
    let sa = addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| bad(format!("cannot resolve {addr}")))?;
    let s = TcpStream::connect_timeout(&sa, Duration::from_secs(5))?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    connect_chan(s, secret)
}

fn ask_manifest(ch: &mut Chan<TcpStream>, name: &str) -> std::io::Result<Manifest> {
    let mut m = vec![M_MANIFEST];
    m.extend_from_slice(name.as_bytes());
    ch.send(&m)?;
    let r = ch.recv()?;
    if r.first() == Some(&M_ERROR) {
        return Err(bad(format!("{}", String::from_utf8_lossy(&r[1..]))));
    }
    Manifest::decode(&r).ok_or_else(|| bad("a malformed chunk list"))
}

/// One chunk, checked against `want`.
fn ask_chunk(
    ch: &mut Chan<TcpStream>,
    name: &str,
    i: usize,
    want: &[u8; 32],
    len: usize,
) -> std::io::Result<Vec<u8>> {
    let mut m = vec![M_CHUNK];
    m.extend_from_slice(&(i as u32).to_le_bytes());
    m.extend_from_slice(name.as_bytes());
    ch.send(&m)?;
    let r = ch.recv()?;
    if r.first() == Some(&M_ERROR) {
        return Err(bad(format!("{}", String::from_utf8_lossy(&r[1..]))));
    }
    if r.first() != Some(&M_CHUNK_REPLY) || r.len() != 1 + len {
        return Err(bad("a chunk of the wrong size"));
    }
    if !same(&Sha256::digest(&r[1..]), want) {
        return Err(bad(format!("chunk {i} failed its hash check")));
    }
    Ok(r[1..].to_vec())
}

/// Downloads what a stage needs and returns the path to open.
///
/// # Errors
/// No peer could be reached, a peer holds another file than the one pinned or than the others, or
/// not every needed chunk could be had.
pub fn fetch(plan: &Fetch<'_>) -> Result<Fetched, String> {
    if !plain_name(plan.name) {
        return Err("a model name is letters, digits and _ . - only".into());
    }
    if plan.peers.is_empty() {
        return Err("no peers to fetch from".into());
    }
    let mut first = None;
    let mut last_err = String::new();
    for p in plan.peers {
        let r = dial(p, plan.secret).and_then(|mut c| ask_manifest(&mut c, plan.name));
        match r {
            Ok(m) => {
                first = Some(m);
                break;
            }
            Err(e) => last_err = format!("{p}: {e}"),
        }
    }
    let man = first.ok_or_else(|| format!("no peer could give the chunk list ({last_err})"))?;
    let root = man.root();
    if let Some(pin) = plan.pin {
        if !same(&pin, &root) {
            return Err(format!(
                "the model offered hashes to {} but --weights-sha256 says {}",
                hex(&root),
                hex(&pin)
            ));
        }
    }
    std::fs::create_dir_all(plan.cache_dir)
        .map_err(|e| format!("{}: {e}", plan.cache_dir.display()))?;
    let path = plan.cache_dir.join(format!("{}.gguf", plan.name));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if file.metadata().map_err(|e| e.to_string())?.len() != man.size {
        file.set_len(man.size).map_err(|e| e.to_string())?;
    }
    let file = Arc::new(file);
    let mut stats = (0usize, 0usize);
    // The header first: it says which tensors the layers are.
    let head: Vec<usize> = (0..man.span_of(0..man.data_start.max(1))).collect();
    get_chunks(plan, &man, &file, &head, &mut stats)?;
    let mut hdr = vec![0u8; man.data_start as usize];
    file.read_exact_at(&mut hdr, 0).map_err(|e| e.to_string())?;
    let g = parse_header_only(&hdr)
        .map_err(|e| format!("the downloaded header is not a model: {e:?}"))?;
    if g.data_start != man.data_start {
        return Err("the header and the chunk list disagree about where the data starts".into());
    }
    let n_layer = g.arch_u32("block_count").map_err(|e| format!("{e:?}"))? as usize;
    if plan.layers.start >= plan.layers.end || plan.layers.end > n_layer {
        return Err(format!(
            "layers {}-{} do not fit a model with {n_layer} layers",
            plan.layers.start, plan.layers.end
        ));
    }
    let mut need: HashSet<usize> = HashSet::new();
    for r in wanted(&g, &plan.layers, n_layer) {
        if r.end > man.size {
            return Err("a tensor lies outside the file".into());
        }
        if r.end > r.start {
            need.extend(man.chunks_of(&r));
        }
    }
    let mut need: Vec<usize> = need.into_iter().collect();
    need.sort_unstable();
    get_chunks(plan, &man, &file, &need, &mut stats)?;
    Ok(Fetched {
        path,
        downloaded: stats.0,
        reused: stats.1,
        root,
    })
}

impl Manifest {
    /// How many chunks the first `r.end` bytes touch.
    fn span_of(&self, r: Range<u64>) -> usize {
        r.end.div_ceil(u64::from(self.chunk)) as usize
    }

    /// The chunk numbers a byte range touches.
    fn chunks_of(&self, r: &Range<u64>) -> Range<usize> {
        (r.start / u64::from(self.chunk)) as usize..r.end.div_ceil(u64::from(self.chunk)) as usize
    }
}

/// Makes sure the listed chunks are in the file and correct.
fn get_chunks(
    plan: &Fetch<'_>,
    man: &Manifest,
    file: &Arc<std::fs::File>,
    list: &[usize],
    stats: &mut (usize, usize),
) -> Result<(), String> {
    let mut todo = VecDeque::new();
    for &i in list {
        let span = man.span(i);
        let mut buf = vec![0u8; (span.end - span.start) as usize];
        let ok = file.read_exact_at(&mut buf, span.start).is_ok()
            && same(&Sha256::digest(&buf), &man.hashes[i]);
        if ok {
            stats.1 += 1;
        } else {
            todo.push_back(i);
        }
    }
    if todo.is_empty() {
        return Ok(());
    }
    let total = todo.len();
    eprintln!(
        "mouli-serve stage: fetching {total} chunks ({} MB)",
        total * (CHUNK as usize >> 20)
    );
    let queue = Mutex::new(todo);
    let done = AtomicU64::new(0);
    let want_root = man.root();
    std::thread::scope(|scope| {
        for peer in plan.peers {
            let (queue, done, file) = (&queue, &done, Arc::clone(file));
            scope.spawn(move || {
                let Ok(mut ch) = dial(peer, plan.secret) else {
                    return;
                };
                // A peer holding a different file than the first one is ignored.
                match ask_manifest(&mut ch, plan.name) {
                    Ok(m) if same(&m.root(), &want_root) => {}
                    _ => return,
                }
                loop {
                    let Some(i) = queue.lock().ok().and_then(|mut q| q.pop_front()) else {
                        return;
                    };
                    let span = man.span(i);
                    let got = ask_chunk(
                        &mut ch,
                        plan.name,
                        i,
                        &man.hashes[i],
                        (span.end - span.start) as usize,
                    )
                    .and_then(|d| file.write_all_at(&d, span.start));
                    if got.is_err() {
                        if let Ok(mut q) = queue.lock() {
                            q.push_back(i);
                        }
                        return;
                    }
                    let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                    if n % 256 == 0 {
                        eprintln!("mouli-serve stage: {n}/{total} chunks");
                    }
                }
            });
        }
    });
    let left = queue.lock().map_or(total, |q| q.len());
    stats.0 += total - left;
    if left > 0 {
        return Err(format!(
            "{left} of {total} chunks could not be had from any peer"
        ));
    }
    file.sync_data().map_err(|e| e.to_string())?;
    Ok(())
}

/// Hashes `data` the way chunk lists do, for tests and tools.
#[must_use]
pub fn chunk_hash(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mouli_llm::gguf::{GgmlType, GgufWriter, Value};
    use std::sync::atomic::AtomicBool;

    /// A small model file: four layers of two tensors each, a token table, an output norm and an
    /// output matrix, every tensor filled with its own byte so mix-ups show.
    fn tiny() -> Vec<u8> {
        let mut g = GgufWriter::new();
        g.add_metadata("general.architecture", Value::String("llama".into()));
        g.add_metadata("llama.block_count", Value::U32(4));
        let t = |g: &mut GgufWriter, n: &str, fill: u8| {
            g.add_tensor(n, &[64, 16384], GgmlType::F32, vec![fill; 64 * 16384 * 4])
                .unwrap();
        };
        t(&mut g, "token_embd.weight", 1);
        for l in 0..4u8 {
            t(&mut g, &format!("blk.{l}.attn_q.weight"), 10 + l);
            t(&mut g, &format!("blk.{l}.ffn_up.weight"), 20 + l);
        }
        t(&mut g, "output_norm.weight", 2);
        t(&mut g, "output.weight", 3);
        g.finish().unwrap()
    }

    fn seed(dir: &Path) -> (String, Arc<AtomicBool>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let cfg = SeedConfig {
            dir: dir.to_path_buf(),
            secret: b"a shared secret 0123".to_vec(),
            max_connections: 8,
        };
        let s2 = Arc::clone(&stop);
        std::thread::spawn(move || {
            let _ = serve_seed(&l, &cfg, &s2);
        });
        (addr, stop)
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mouli-weights-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn plan<'a>(peers: &'a [String], dir: &'a Path, layers: Range<usize>) -> Fetch<'a> {
        Fetch {
            peers,
            secret: b"a shared secret 0123",
            name: "tiny",
            layers,
            cache_dir: dir,
            pin: None,
        }
    }

    #[test]
    fn a_stage_gets_its_own_layers_and_nothing_else() {
        let base = scratch("own");
        let (src, dst) = (base.join("src"), base.join("dst"));
        std::fs::create_dir_all(&src).unwrap();
        let bytes = tiny();
        std::fs::write(src.join("tiny.gguf"), &bytes).unwrap();
        let (addr, stop) = seed(&src);
        let peers = [addr];
        let got = fetch(&plan(&peers, &dst, 1..3)).unwrap();
        let local = std::fs::read(&got.path).unwrap();
        assert_eq!(local.len(), bytes.len());
        let g = mouli_llm::gguf::parse(&bytes).unwrap();
        let slice = |d: &[u8], n: &str| {
            let r = g.tensor(n).unwrap().data_range(g.data_start).unwrap();
            d[r.start as usize..r.end as usize].to_vec()
        };
        for n in ["blk.1.attn_q.weight", "blk.2.ffn_up.weight"] {
            assert_eq!(slice(&local, n), slice(&bytes, n), "{n}");
        }
        // Layers outside 1..3, the token table and the output are not there.
        for n in [
            "blk.0.attn_q.weight",
            "blk.3.ffn_up.weight",
            "token_embd.weight",
            "output.weight",
        ] {
            // Chunks cut across tensor edges, so only the middle of each tensor is checked.
            let t = slice(&local, n);
            let edge = CHUNK as usize;
            assert!(
                t[edge..t.len() - edge].iter().all(|&b| b == 0),
                "{n} should be empty"
            );
        }
        assert_eq!(
            &local[..g.data_start as usize],
            &bytes[..g.data_start as usize]
        );
        assert!(got.downloaded > 0 && got.downloaded < bytes.len() / CHUNK as usize);
        // A second run needs nothing; a different range adds only what is missing.
        let again = fetch(&plan(&peers, &dst, 1..3)).unwrap();
        assert_eq!(again.downloaded, 0);
        let more = fetch(&plan(&peers, &dst, 3..4)).unwrap();
        assert!(more.downloaded > 0);
        let local = std::fs::read(&more.path).unwrap();
        assert_eq!(
            slice(&local, "output.weight"),
            slice(&bytes, "output.weight")
        );
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(peers[0].as_str());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn damage_on_disk_is_found_and_repaired_and_a_wrong_pin_is_refused() {
        let base = scratch("bits");
        let (src, dst) = (base.join("src"), base.join("dst"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("tiny.gguf"), tiny()).unwrap();
        let (addr, stop) = seed(&src);
        let peers = [addr.clone(), addr];
        let first = fetch(&plan(&peers, &dst, 0..1)).unwrap();
        // Flip a byte inside layer 0's data.
        let mut local = std::fs::read(&first.path).unwrap();
        let g = mouli_llm::gguf::parse(&tiny()).unwrap();
        let r = g
            .tensor("blk.0.attn_q.weight")
            .unwrap()
            .data_range(g.data_start)
            .unwrap();
        local[r.start as usize + 5] ^= 0xff;
        std::fs::write(&first.path, &local).unwrap();
        let fixed = fetch(&plan(&peers, &dst, 0..1)).unwrap();
        assert_eq!(fixed.downloaded, 1);
        assert_eq!(
            std::fs::read(&fixed.path).unwrap()[r.start as usize + 5],
            10
        );
        // The root printed once can be pinned; any other value is refused.
        let mut p = plan(&peers, &dst, 0..1);
        p.pin = Some(first.root);
        assert!(fetch(&p).is_ok());
        p.pin = Some([7; 32]);
        assert!(fetch(&p).unwrap_err().contains("--weights-sha256"));
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(peers[0].as_str());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn strangers_bad_names_and_missing_models_get_nothing() {
        let base = scratch("deny");
        std::fs::create_dir_all(&base).unwrap();
        let (addr, stop) = seed(&base);
        let peers = [addr];
        let mut p = plan(&peers, &base, 0..1);
        assert!(fetch(&p).is_err(), "no such model");
        p.secret = b"another secret 12345";
        assert!(fetch(&p).is_err(), "wrong secret");
        p.name = "../etc/passwd";
        assert!(fetch(&p).unwrap_err().contains("letters"));
        assert_eq!(unhex(&hex(&[9; 32])), Some([9; 32]));
        assert_eq!(unhex("zz"), None);
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(peers[0].as_str());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn random_bytes_never_make_a_manifest_or_crash_the_seed() {
        let mut st = 0xdead_beef_cafe_f00du64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for _ in 0..5000 {
            let n = (next() % 120) as usize;
            let mut b: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            if !b.is_empty() {
                b[0] = M_MANIFEST_REPLY;
            }
            let _ = Manifest::decode(&b);
        }
        // A seed that is sent nonsense inside a good connection answers with errors and stays up.
        let base = scratch("fuzz");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("tiny.gguf"), tiny()).unwrap();
        let (addr, stop) = seed(&base);
        let mut ch = dial(&addr, b"a shared secret 0123").unwrap();
        for i in 0..300u32 {
            let n = (next() % 40) as usize;
            let mut m: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            if i % 2 == 0 && !m.is_empty() {
                m[0] = if i % 4 == 0 { M_CHUNK } else { M_MANIFEST };
            }
            ch.send(&m).unwrap();
            let r = ch.recv().unwrap();
            assert_eq!(
                r.first(),
                Some(&M_ERROR),
                "message {i} was answered with data"
            );
        }
        assert!(
            ask_manifest(&mut ch, "tiny").is_ok(),
            "still serving after the noise"
        );
        stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(addr.as_str());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_manifest_that_lies_about_its_size_is_refused() {
        let m = Manifest {
            size: 3 << 20,
            chunk: CHUNK,
            data_start: 100,
            hashes: vec![[1; 32]; 3],
        };
        assert_eq!(Manifest::decode(&m.encode()), Some(m.clone()));
        let mut short = m.encode();
        short.truncate(short.len() - 32);
        assert!(Manifest::decode(&short).is_none());
        let mut wrong = m.clone();
        wrong.hashes.pop();
        assert!(Manifest::decode(&wrong.encode()).is_none());
        let mut tiny_chunk = m;
        tiny_chunk.chunk = 16;
        assert!(Manifest::decode(&tiny_chunk.encode()).is_none());
        assert_ne!(chunk_hash(b"a"), chunk_hash(b"b"));
    }
}
