//! `mouli-serve`: run the server, or make an API key.
//!
//! ```text
//! mouli-serve keygen NAME KEYFILE [--tenant T --user U --role R]
//!                                          print a new key once; add its hash to KEYFILE.
//!                                          With tenant, user and role the key may also use /v1/agent/
//!                                          as that person
//! mouli-serve serve --models DIR --keys KEYFILE [--bind 127.0.0.1:8080] [--per-minute 60]
//!                   [--ram-gb N] [--context N] [--stream]
//!                   [--agent [--files DIR] [--web-allow FILE [--secrets FILE] [--egress-log FILE]] [--state DIR]] [--sandbox]
//!                   [--upstream NAME=URL[#MODEL] ...] [--upstream-key-file FILE] [--fallback NAME]
//! ```

use mouli_llm::plan::Budget;
use mouli_serve::agent::AgentConfig;
use mouli_serve::api::{Config, Server};
use mouli_serve::auth::{
    hex, key_line, key_line_for, with_expiry, with_models, Identity, KeyStore,
};
use mouli_serve::browser::Browser;
use mouli_serve::engine::Engine;
use mouli_serve::fit;
use mouli_serve::tools::Files;
use mouli_serve::web::Web;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_CONNECTIONS: usize = 128;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
/// A whole request (head and body) must arrive within this, however slowly it is sent.
const REQUEST_READ_LIMIT: Duration = Duration::from_secs(30);

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn keygen(name: &str, file: &str, args: &[String]) -> Result<(), String> {
    let mut raw = [0u8; 24];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut raw))
        .map_err(|e| format!("no random source: {e}"))?;
    let key = format!("mk-{}", hex(&raw));
    let line = match (
        flag(args, "--tenant"),
        flag(args, "--user"),
        flag(args, "--role"),
    ) {
        (None, None, None) => key_line(name, &key),
        (Some(tenant), Some(user), Some(role)) => {
            key_line_for(name, &key, &Identity { tenant, user, role })
        }
        _ => return Err("give --tenant, --user and --role together, or none of them".into()),
    };
    let line = match flag(args, "--models") {
        Some(list) => {
            let names: Vec<String> = list.split(',').map(str::to_string).collect();
            let checked = with_models(&line, &names);
            // The same check the server makes when it reads the file.
            KeyStore::parse(&checked).map_err(|_| {
                "--models needs model names (letters, digits, _ . -) separated by commas"
                    .to_string()
            })?;
            checked
        }
        None => line,
    };
    let line = match flag(args, "--days") {
        Some(d) => {
            let days: u64 = d.parse().map_err(|_| "--days must be a whole number")?;
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |t| t.as_secs());
            with_expiry(&line, now + days.saturating_mul(86_400))
        }
        None => line,
    };
    // Check the name before touching the file.
    let existing = std::fs::read_to_string(file).unwrap_or_default();
    KeyStore::parse(&format!("{existing}\n{line}\n"))?;
    let mut f = std::fs::OpenOptions::new()
        .mode(0o600)
        .create(true)
        .append(true)
        .open(file)
        .map_err(|e| format!("{file}: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("{file}: {e}"))?;
    println!("{key}");
    eprintln!("Key for '{name}' (shown once, only its hash is saved in {file}).");
    Ok(())
}

/// `list KEYFILE`: who has a key, what each may use and when it expires. Never shows a key or hash.
fn list_keys(file: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let store = KeyStore::parse(&text).map_err(|e| format!("{file}: {e}"))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |t| t.as_secs());
    for line in store.describe(now) {
        println!("{line}");
    }
    if store.is_empty() {
        eprintln!("No keys in {file}.");
    }
    Ok(())
}

/// `revoke NAME KEYFILE`: removes a key. A running server notices within a couple of seconds.
fn revoke(name: &str, file: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let left = KeyStore::without(&text, name)
        .ok_or_else(|| format!("no key called '{name}' in {file}"))?;
    let tmp = format!("{file}.tmp");
    std::fs::write(&tmp, left).map_err(|e| format!("{tmp}: {e}"))?;
    std::fs::rename(&tmp, file).map_err(|e| format!("{file}: {e}"))?;
    eprintln!("Key '{name}' removed from {file}.");
    Ok(())
}

/// `fit MODEL-OR-FOLDER [--ram-gb N] [--gpu-gb N] [--context N] [--slots N] [--stream]`: will it run here?
fn fit_command(args: &[String]) -> Result<(), String> {
    let target = args
        .first()
        .ok_or("fit needs a .gguf file or a folder of them")?;
    let gib = |v: f64| (v * (1u64 << 30) as f64) as u64;
    let num = |name: &str| -> Result<Option<f64>, String> {
        flag(args, name)
            .map(|v| {
                v.parse::<f64>()
                    .map_err(|_| format!("{name} must be a number"))
            })
            .transpose()
    };
    let mut budget = match num("--ram-gb")? {
        Some(gb) => Budget::ram_only(gib(gb)),
        None => Budget::detect_ram().ok_or("cannot read this machine's memory; give --ram-gb")?,
    };
    if let Some(gb) = num("--gpu-gb")? {
        budget.gpu = Some(gib(gb));
    }
    budget.stream_from_disk = args.iter().any(|a| a == "--stream");
    let context = num("--context")?.map(|c| c as usize);
    let mut speed = fit::measured_speed();
    if let Some(g) = num("--gpu-gbps")? {
        speed.gpu_gbps = Some(g);
    }
    let slots = num("--slots")?.map_or(1, |n| n as usize);
    let rows = fit::check_all(&PathBuf::from(target), &budget, &speed, context, slots)?;
    print!("{}", fit::table(&rows, &budget, &speed));
    Ok(())
}

/// `pull OWNER/REPO/FILE.gguf | https://ADDRESS/FILE.gguf [--models DIR]`: downloads a model.
fn pull_command(args: &[String]) -> Result<(), String> {
    let spec = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .ok_or("pull needs OWNER/REPO/FILE.gguf or an https address")?;
    let dir = flag(args, "--models").unwrap_or_else(|| "models".to_string());
    let client = mouli_http::Client::system()
        .map_err(|e| format!("cannot read the system certificates: {e:?}"))?;
    let mut shown = 0u64;
    let path = mouli_serve::pull::pull(
        &client,
        spec,
        std::path::Path::new(&dir),
        &mut |done, total| {
            if done / (64 << 20) != shown / (64 << 20) || total == Some(done) {
                match total {
                    Some(t) => eprintln!("  {} of {} MiB", done >> 20, t >> 20),
                    None => eprintln!("  {} MiB", done >> 20),
                }
            }
            shown = done;
        },
    )?;
    eprintln!(
        "Saved {}. Serve it with: mouli-serve serve --models {dir} --keys KEYFILE",
        path.display()
    );
    Ok(())
}

/// `archive list|get ...`: an offline copy of whole model repositories (see `mouli_serve::archive`).
fn archive_command(args: &[String]) -> Result<(), String> {
    use mouli_serve::archive::{self, Model, Options, Tier};
    let values = |name: &str| -> Vec<String> {
        args.iter()
            .enumerate()
            .filter(|(_, a)| *a == name)
            .filter_map(|(i, _)| args.get(i + 1).cloned())
            .collect()
    };
    let tiers: Vec<Tier> = values("--tier")
        .iter()
        .flat_map(|t| t.split(','))
        .map(|t| Tier::parse(t).ok_or(format!("--tier {t}: use small, medium, large or huge")))
        .collect::<Result<_, _>>()?;
    let in_tiers = |m: &Model| tiers.is_empty() || tiers.contains(&Tier::of(m.est_gb));
    let list = archive::built_in();
    match args.first().map(String::as_str) {
        Some("list") => {
            let mut last = None;
            for m in list.iter().filter(|m| in_tiers(m)) {
                let t = Tier::of(m.est_gb);
                if last != Some(t) {
                    println!("{}:", t.label());
                    last = Some(t);
                }
                let filter = if m.pattern.is_empty() {
                    "all files"
                } else {
                    &m.pattern
                };
                println!(
                    "  {:<52} ~{:>6.1} GB  {} [{filter}]",
                    m.name, m.est_gb, m.repo
                );
            }
            Ok(())
        }
        Some("get") => {
            let skip = [
                "--pattern",
                "--dir",
                "--streams",
                "--tier",
                "--queue",
                "--token-file",
            ];
            let mut names = Vec::new();
            let mut i = 1;
            while i < args.len() {
                if skip.contains(&args[i].as_str()) {
                    i += 2;
                } else {
                    names.push(args[i].clone());
                    i += 1;
                }
            }
            let pattern = flag(args, "--pattern");
            let mut dir = flag(args, "--dir");
            let mut chosen: Vec<Model> = Vec::new();
            if let Some(q) = flag(args, "--queue") {
                let text = std::fs::read_to_string(&q).map_err(|e| format!("{q}: {e}"))?;
                let (qdir, models) = archive::parse_queue(&text).map_err(|e| format!("{q}: {e}"))?;
                dir = dir.or(qdir);
                chosen.extend(
                    models
                        .into_iter()
                        .filter(|(m, ticked)| *ticked && in_tiers(m))
                        .map(|(m, _)| m),
                );
            }
            for n in &names {
                if n == "all" {
                    chosen.extend(list.iter().filter(|m| in_tiers(m)).cloned());
                    continue;
                }
                let found: Vec<&Model> = list
                    .iter()
                    .filter(|m| m.repo.eq_ignore_ascii_case(n) || m.name.eq_ignore_ascii_case(n))
                    .collect();
                if found.is_empty() {
                    if !archive::valid_repo(n) {
                        return Err(format!(
                            "{n:?} is not in the list (see `archive list`) and not OWNER/REPO"
                        ));
                    }
                    chosen.push(Model {
                        name: n.clone(),
                        repo: n.clone(),
                        est_gb: 0.0,
                        pattern: String::new(),
                    });
                } else {
                    chosen.extend(found.into_iter().cloned());
                }
            }
            if let Some(p) = &pattern {
                for m in &mut chosen {
                    if &m.pattern != p {
                        m.pattern.clone_from(p);
                        // The estimate was for the list's own choice of files.
                        m.est_gb = 0.0;
                    }
                }
            }
            // The same repository and files named twice (a repository with two list entries
            // and one --pattern, or a name given twice) is fetched once.
            let mut seen = std::collections::HashSet::new();
            chosen.retain(|m| seen.insert((m.repo.to_ascii_lowercase(), m.pattern.clone())));
            if chosen.is_empty() {
                return Err("archive get needs NAME, OWNER/REPO, all or --queue FILE".into());
            }
            let token = match flag(args, "--token-file") {
                Some(f) => Some(
                    std::fs::read_to_string(&f)
                        .map_err(|e| format!("{f}: {e}"))?
                        .trim()
                        .to_string(),
                ),
                None => std::env::var("HF_TOKEN").ok(),
            }
            .filter(|t| !t.is_empty());
            let dir = PathBuf::from(dir.unwrap_or_else(|| {
                std::env::var("HOME").map_or("offline_models".into(), |h| format!("{h}/offline_models"))
            }));
            let streams = match flag(args, "--streams") {
                Some(s) => s
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=16).contains(n))
                    .ok_or("--streams takes 1 to 16")?,
                None => archive::STREAMS,
            };
            std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let client = mouli_http::Client::system()
                .map_err(|e| format!("cannot read the system certificates: {e:?}"))?;
            // Ctrl-C or SIGTERM pauses: files stay as .part and the next run resumes them.
            static STOP: AtomicBool = AtomicBool::new(false);
            if let Some(set) = block_stop_signals() {
                std::thread::spawn(move || {
                    if set.wait().is_ok() {
                        STOP.store(true, Ordering::SeqCst);
                        eprintln!("\nPausing; run the same command to resume.");
                    }
                });
            }
            let mut opts = Options::new(token, &STOP);
            opts.streams = streams;
            let est: f64 = chosen.iter().map(|m| m.est_gb).sum();
            eprintln!(
                "{} model(s), about {est:.1} GB, into {}",
                chosen.len(),
                dir.display()
            );
            let mut failed = 0;
            for m in &chosen {
                eprintln!("{} ({})", m.name, m.repo);
                let started = std::time::Instant::now();
                let mut last = (std::time::Instant::now(), 0u64, 0.0f64, String::new());
                let r = archive::archive(&client, m, &dir, &opts, &mut |p| {
                    if p.file != last.3 {
                        last = (std::time::Instant::now(), 0, 0.0, p.file.to_string());
                    }
                    let dt = last.0.elapsed().as_secs_f64();
                    if p.done == last.1 || (dt < 2.0 && p.total != Some(p.done)) {
                        return;
                    }
                    let inst = (p.done.saturating_sub(last.1)) as f64 / dt.max(1e-3);
                    let speed = if last.2 == 0.0 { inst } else { 0.7 * last.2 + 0.3 * inst };
                    let (pct, left) = match p.total {
                        Some(t) if t > 0 => (
                            p.done as f64 * 100.0 / t as f64,
                            t.saturating_sub(p.done) as f64,
                        ),
                        _ => (0.0, 0.0),
                    };
                    let gb = |b: u64| b as f64 / f64::from(1u32 << 30);
                    eprintln!(
                        "  [{}/{}] {} {pct:.1}% ({:.2}/{:.2} GB) {:.1} MB/s x{} ETA {}",
                        p.index,
                        p.count,
                        p.file,
                        gb(p.done),
                        gb(p.total.unwrap_or(0)),
                        speed / f64::from(1u32 << 20),
                        p.streams,
                        archive::eta(if speed > 0.0 { left / speed } else { 0.0 })
                    );
                    last = (std::time::Instant::now(), p.done, speed, last.3.clone());
                });
                match r {
                    Ok(s) if s.complete => eprintln!(
                        "  done: {} fetched, {} already there ({:.0} s)",
                        s.fetched,
                        s.skipped,
                        started.elapsed().as_secs_f64()
                    ),
                    Ok(s) => {
                        eprintln!("  paused after {} of {} files", s.fetched + s.skipped, s.files);
                        break;
                    }
                    Err(e) => {
                        eprintln!("  failed: {e}");
                        failed += 1;
                    }
                }
                if STOP.load(Ordering::SeqCst) {
                    break;
                }
            }
            if failed > 0 {
                return Err(format!("{failed} model(s) failed; run again to retry"));
            }
            Ok(())
        }
        _ => Err("usage: mouli-serve archive list [--tier T] | archive get NAME|OWNER/REPO|all ... [--pattern P] [--dir DIR] [--streams N] [--tier T] [--queue FILE] [--token-file FILE]".into()),
    }
}

/// How long a stop request waits for answers in progress before the process leaves.
const STOP_GRACE: Duration = Duration::from_secs(30);

/// Blocks SIGTERM and SIGINT (what `systemctl stop`, `docker stop` and Ctrl-C send) in this thread
/// and every thread it starts later, so call it before any thread exists. [`watch_stop`] then
/// turns them into a polite request.
fn block_stop_signals() -> Option<nix::sys::signal::SigSet> {
    use nix::sys::signal::{SigSet, Signal};
    let mut set = SigSet::empty();
    set.add(Signal::SIGTERM);
    set.add(Signal::SIGINT);
    set.thread_block().ok().map(|()| set)
}

/// One thread waits for the blocked signals, sets `stopping`, and opens one connection to the
/// server's own address so the accept loop wakes up and notices.
fn watch_stop(set: nix::sys::signal::SigSet, stopping: Arc<AtomicBool>, bind: &str) {
    let addr = bind
        .replace("0.0.0.0", "127.0.0.1")
        .replace("[::]", "[::1]");
    std::thread::spawn(move || {
        if set.wait().is_ok() {
            stopping.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(addr);
        }
    });
}

#[cfg(feature = "gpu")]
fn open_gpu() -> Result<Arc<dyn mouli_llm::backend::Backend>, String> {
    let gpu = mouli_gpu::Gpu::new()
        .map_err(|e| format!("--gpu: {e}"))?
        .decoder_only();
    let i = gpu.info();
    eprintln!("mouli-serve: GPU {} ({}, {})", i.name, i.api, i.kind);
    Ok(Arc::new(gpu))
}

#[cfg(not(feature = "gpu"))]
fn open_gpu() -> Result<Arc<dyn mouli_llm::backend::Backend>, String> {
    Err("--gpu: this build has no GPU support (build with `--features gpu`)".into())
}

/// A pipeline from `ADDR,ADDR` (stages named), or `auto` / `auto:PORT,PORT` (stages found on the
/// local network).
fn pipeline_from(spec: &str, secret: Vec<u8>) -> Result<mouli_serve::dist::Pipeline, String> {
    use mouli_serve::dist::{Pipeline, DISCOVERY_PORT};
    if let Some(rest) = spec.strip_prefix("auto") {
        let ports = match rest.strip_prefix(':') {
            None if rest.is_empty() => vec![DISCOVERY_PORT],
            Some(p) => p
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse::<u16>()
                        .map_err(|_| format!("{s}: not a port"))
                })
                .collect::<Result<_, _>>()?,
            None => return Err("use `auto` or `auto:PORT[,PORT]`".into()),
        };
        return Pipeline::discovering(ports, secret);
    }
    let stages = spec
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    Pipeline::new(stages, secret)
}

/// `pipeline-check ADDR,ADDR --pipeline-secret-file FILE`: ask each stage who it is.
fn pipeline_check(args: &[String]) -> Result<(), String> {
    let list = args
        .first()
        .ok_or("usage: mouli-serve pipeline-check ADDR,ADDR --pipeline-secret-file FILE")?;
    let secret = mouli_serve::dist::read_secret(
        &flag(args, "--pipeline-secret-file").ok_or("--pipeline-secret-file FILE is required")?,
    )?;
    let (report, ok) = pipeline_from(list, secret)?.report();
    println!("{report}");
    if ok {
        Ok(())
    } else {
        Err("the pipeline is not complete".into())
    }
}

/// Refuses layers that cannot fit: the weights of these layers and the key/value cache of a full
/// context must fit in this machine's memory (`MemTotal`), and a warning says when they do not fit
/// in what is free now.
fn stage_memory_check(
    model: &mouli_llm::Model,
    layers: std::ops::Range<usize>,
    max_ctx: usize,
) -> Result<(), String> {
    let g = model.gguf();
    let c = model.config();
    let weights: u64 = mouli_serve::weights::wanted(g, &layers, c.n_layer)
        .iter()
        .map(|r| r.end - r.start)
        .sum();
    // Keys and values, 4 bytes each, for every layer, position and kv head.
    let cache = (layers.len() * 2 * c.n_head_kv * c.head_dim * max_ctx.min(c.n_ctx) * 4) as u64;
    let need = weights + cache;
    let mem = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = |k: &str| -> Option<u64> {
        mem.lines()
            .find_map(|l| {
                l.strip_prefix(k)?
                    .trim_start_matches(':')
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .map(|v| v * 1024)
    };
    let mb = |b: u64| b >> 20;
    if let Some(total) = kb("MemTotal") {
        if need > total {
            return Err(format!(
                "layers {}-{} need about {} MB ({} MB of weights, {} MB of key/value cache at a context of {}) and this machine has {} MB in all: give this stage fewer layers or a smaller --context",
                layers.start, layers.end, mb(need), mb(weights), mb(cache), max_ctx.min(c.n_ctx), mb(total)
            ));
        }
    }
    if let Some(free) = kb("MemAvailable") {
        if need > free {
            eprintln!(
                "mouli-serve stage: warning: these layers need about {} MB and {} MB is free now; it may swap or be slow",
                mb(need), mb(free)
            );
        }
    }
    Ok(())
}

/// `seed`: share model files with stages that have none (see `mouli_serve::weights`).
fn seed_command(args: &[String]) -> Result<(), String> {
    let expanded = mouli_serve::config::expand(args)?;
    let args = &expanded[..];
    let dir = flag(args, "--models").ok_or("--models DIR is required")?;
    let secret = mouli_serve::dist::read_secret(
        &flag(args, "--pipeline-secret-file").ok_or("--pipeline-secret-file FILE is required")?,
    )?;
    let bind = flag(args, "--bind").unwrap_or_else(|| "127.0.0.1:8093".into());
    let listener = TcpListener::bind(&bind).map_err(|e| format!("binding {bind}: {e}"))?;
    eprintln!("mouli-serve seed: sharing {dir}/*.gguf on {bind} (encrypted and authenticated; each model is hashed the first time it is asked for)");
    mouli_serve::weights::serve_seed(
        &listener,
        &mouli_serve::weights::SeedConfig {
            dir: PathBuf::from(dir),
            secret,
            max_connections: 16,
        },
        &AtomicBool::new(false),
    )
}

/// `stage`: run some layers of a model for a pipeline (see `mouli_serve::dist`).
fn stage_command(args: &[String]) -> Result<(), String> {
    let expanded = mouli_serve::config::expand(args)?;
    let args = &expanded[..];
    let fetch_from = flag(args, "--fetch-from");
    let dir = match (&fetch_from, flag(args, "--models")) {
        (_, Some(d)) => d,
        (Some(_), None) => {
            flag(args, "--stage-cache").ok_or("--stage-cache DIR is required with --fetch-from")?
        }
        (None, None) => {
            return Err(
                "--models DIR is required (or --fetch-from ADDR with --stage-cache DIR)".into(),
            )
        }
    };
    let name = flag(args, "--model").ok_or("--model NAME is required")?;
    let layers =
        flag(args, "--layers").ok_or("--layers FIRST-LAST is required (LAST is not run)")?;
    let (a, b) = layers
        .split_once('-')
        .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
        .ok_or("--layers must look like 0-16: the first layer, a dash, the layer after the last")?;
    let secret = mouli_serve::dist::read_secret(
        &flag(args, "--pipeline-secret-file").ok_or("--pipeline-secret-file FILE is required")?,
    )?;
    let bind = flag(args, "--bind").unwrap_or_else(|| "127.0.0.1:8090".into());
    let num = |f: &str, d: usize| -> Result<usize, String> {
        flag(args, f).map_or(Ok(d), |v| {
            v.parse().map_err(|_| format!("{f} must be a whole number"))
        })
    };
    let cfg = mouli_serve::dist::StageConfig {
        layers: a..b,
        name: name.clone(),
        max_ctx: num("--context", 4096)?,
        max_connections: num("--max-connections", 16)?,
        secret,
        idle: Duration::from_secs(num("--idle-seconds", 3600)? as u64),
        device: if args.iter().any(|a| a == "--gpu") {
            Some(open_gpu()?)
        } else {
            None
        },
        discover_port: if args.iter().any(|a| a == "--no-discover") {
            None
        } else {
            Some(
                u16::try_from(num(
                    "--discover-port",
                    usize::from(mouli_serve::dist::DISCOVERY_PORT),
                )?)
                .map_err(|_| "--discover-port must be a port number")?,
            )
        },
    };
    if !name
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
    {
        return Err("--model must be a plain file name without .gguf".into());
    }
    let mut path = PathBuf::from(&dir).join(format!("{name}.gguf"));
    if let Some(from) = &fetch_from {
        // Nothing on disk is needed: fetch the header and this stage's layers from peers.
        let cache = PathBuf::from(flag(args, "--stage-cache").unwrap_or_else(|| dir.clone()));
        let peers: Vec<String> = from.split(',').map(|p| p.trim().to_string()).collect();
        let pin = match flag(args, "--weights-sha256") {
            Some(h) => {
                Some(mouli_serve::weights::unhex(&h).ok_or("--weights-sha256 is 64 hex digits")?)
            }
            None => None,
        };
        let got = mouli_serve::weights::fetch(&mouli_serve::weights::Fetch {
            peers: &peers,
            secret: &cfg.secret,
            name: &name,
            layers: a..b,
            cache_dir: &cache,
            pin,
        })?;
        eprintln!(
            "mouli-serve stage: weights ready ({} chunks fetched, {} already there; pin with --weights-sha256 {})",
            got.downloaded,
            got.reused,
            mouli_serve::weights::hex(&got.root)
        );
        path = got.path;
    }
    let mut model =
        mouli_llm::Model::open(&path).map_err(|e| format!("{}: {e:?}", path.display()))?;
    stage_memory_check(&model, a..b, cfg.max_ctx)?;
    if let Some(d) = &cfg.device {
        model.set_backend(Arc::clone(d));
        let head = b == model.config().n_layer;
        match model.open_stage_decoder(a..b, head, 1) {
            Ok(Some(_)) => eprintln!("mouli-serve stage: layers {a}-{b} run on {}", d.name()),
            Ok(None) => eprintln!(
                "mouli-serve stage: the device cannot run these layers; they run on the CPU"
            ),
            Err(e) => return Err(format!("opening the device: {e:?}")),
        }
    }
    let listener = TcpListener::bind(&bind).map_err(|e| format!("binding {bind}: {e}"))?;
    eprintln!(
        "mouli-serve stage: {name} layers {a}-{b} of {}, listening on {bind} (frames are encrypted and authenticated)",
        model.config().n_layer
    );
    mouli_serve::dist::serve_stage(&listener, &model, &cfg, &AtomicBool::new(false))
}

fn serve(args: &[String]) -> Result<(), String> {
    let expanded = mouli_serve::config::expand(args)?;
    let args = &expanded[..];
    let stop_signals = block_stop_signals();
    let models = flag(args, "--models").ok_or("--models DIR is required")?;
    let no_auth = args.iter().any(|a| a == "--no-auth");
    let keys_path = flag(args, "--keys");
    if keys_path.is_none() && !no_auth {
        return Err("--keys KEYFILE is required (or --no-auth, for this computer only)".into());
    }
    let bind = flag(args, "--bind").unwrap_or_else(|| "127.0.0.1:8080".into());
    if no_auth {
        let loopback =
            bind.starts_with("127.") || bind.starts_with("[::1]") || bind.starts_with("localhost:");
        if !loopback && !args.iter().any(|a| a == "--allow-open-network") {
            return Err(format!(
                "--no-auth lets anyone who can reach {bind} use the model; bind to 127.0.0.1, or add --allow-open-network if the network itself is trusted"
            ));
        }
    }
    let mut cfg = Config::default();
    if let Some(p) = flag(args, "--per-minute") {
        cfg.per_minute = p.parse().map_err(|_| "--per-minute must be a number")?;
    }
    if let Some(v) = flag(args, "--daily-tokens") {
        cfg.daily_tokens = v
            .parse()
            .map_err(|_| "--daily-tokens must be a whole number")?;
    }
    cfg.ui = !args.iter().any(|a| a == "--no-ui");
    if let Some(v) = flag(args, "--queue-wait") {
        let secs: u64 = v.parse().map_err(|_| "--queue-wait must be seconds")?;
        cfg.queue.wait = std::time::Duration::from_secs(secs);
    }
    if let Some(v) = flag(args, "--queue-per-key") {
        cfg.queue.per_key = v.parse().map_err(|_| "--queue-per-key must be a number")?;
    }
    if let Some(v) = flag(args, "--queue-total") {
        cfg.queue.total = v.parse().map_err(|_| "--queue-total must be a number")?;
    }
    let keys = match &keys_path {
        Some(keys_path) => {
            let k = KeyStore::parse(
                &std::fs::read_to_string(keys_path).map_err(|e| format!("{keys_path}: {e}"))?,
            )?;
            if k.is_empty() && !no_auth {
                return Err(format!(
                    "{keys_path} has no keys; make one with `mouli-serve keygen NAME {keys_path}`"
                ));
            }
            k
        }
        None => KeyStore::parse("")?,
    };
    let mut engine = Engine::open(&PathBuf::from(&models))?;
    if let Some(gb) = flag(args, "--ram-gb") {
        let gb: f64 = gb.parse().map_err(|_| "--ram-gb must be a number")?;
        engine.set_memory(Budget::ram_only((gb * (1u64 << 30) as f64) as u64));
    }
    if args.iter().any(|a| a == "--stream") {
        engine.allow_streaming(true);
    }
    let fit_budget = match flag(args, "--ram-gb") {
        Some(gb) => {
            Budget::ram_only((gb.parse::<f64>().unwrap_or(0.0) * (1u64 << 30) as f64) as u64)
        }
        None => Budget::detect_ram().unwrap_or_else(|| Budget::ram_only(8 << 30)),
    };
    let fit_dir = PathBuf::from(&models);
    let fit_stream = args.iter().any(|a| a == "--stream");
    let fit_context = flag(args, "--context").and_then(|c| c.parse::<usize>().ok());
    let fit_slots = flag(args, "--slots")
        .and_then(|c| c.parse::<usize>().ok())
        .unwrap_or(1);
    if let Some(n) = flag(args, "--context") {
        engine.set_cache_tokens(n.parse().map_err(|_| "--context must be a whole number")?);
    }
    if let Some(n) = flag(args, "--slots") {
        let n: usize = n
            .parse()
            .ok()
            .filter(|n| (1..=16).contains(n))
            .ok_or("--slots must be a number from 1 to 16")?;
        engine.set_slots(n);
    }
    let pipeline = flag(args, "--pipeline");
    if args.iter().any(|a| a == "--gpu") {
        if pipeline.is_some() {
            return Err("--gpu and --pipeline cannot be used together (run `stage --gpu` on the machines that hold the layers)".into());
        }
        engine.set_device(open_gpu()?);
    }
    if let Some(list) = pipeline {
        let secret_file = flag(args, "--pipeline-secret-file")
            .ok_or("--pipeline needs --pipeline-secret-file FILE")?;
        let secret = mouli_serve::dist::read_secret(&secret_file)?;
        let pipe = pipeline_from(&list, secret)?;
        let (report, ok) = pipe.report();
        eprintln!(
            "mouli-serve: pipeline{}\n{report}",
            if ok {
                ""
            } else {
                " (not complete; a model it cannot run goes to this machine's CPU)"
            }
        );
        engine.set_device(Arc::new(pipe));
    }
    let agent = args.iter().any(|a| a == "--agent");
    let listener = TcpListener::bind(&bind).map_err(|e| format!("binding {bind}: {e}"))?;
    let stopping = Arc::new(AtomicBool::new(false));
    if let Some(set) = stop_signals {
        watch_stop(set, Arc::clone(&stopping), &bind);
    }
    eprintln!(
        "mouli-serve: {} key(s), models from {models}, listening on http://{bind}",
        keys.len()
    );
    let mut remotes = Vec::new();
    let key = match flag(args, "--upstream-key-file") {
        Some(f) => Some(
            std::fs::read_to_string(&f)
                .map_err(|e| format!("{f}: {e}"))?
                .trim()
                .to_string(),
        )
        .filter(|k| !k.is_empty()),
        None => None,
    };
    for (i, a) in args.iter().enumerate() {
        if a == "--upstream" {
            let spec = args
                .get(i + 1)
                .ok_or("--upstream needs NAME=https://host/v1")?;
            remotes.push(mouli_serve::upstream::Upstream::parse(spec, key.clone())?);
        }
    }
    let client = if remotes.is_empty() {
        mouli_http::Client::new(Default::default())
    } else {
        mouli_http::Client::system()
            .map_err(|e| format!("cannot read the system certificates: {e:?}"))?
    };
    for r in &remotes {
        eprintln!(
            "mouli-serve: model {} is served by another server; its chats leave this computer",
            r.name
        );
    }
    let router =
        mouli_serve::upstream::Router::new(engine, remotes, flag(args, "--fallback"), client)?;
    let mut server = Server::new(keys, cfg, router);
    if let Some(p) = &keys_path {
        server.watch_keys(PathBuf::from(p));
    }
    if no_auth {
        server.allow_without_key();
        eprintln!("mouli-serve: --no-auth: no key is needed; everyone who can reach {bind} uses the model as 'local'");
    }
    if let Some(origin) = flag(args, "--cors-origin") {
        mouli_serve::http::set_cors(&origin)?;
    }
    if let Some(log) = flag(args, "--log") {
        server
            .set_log(std::path::Path::new(&log))
            .map_err(|e| format!("{log}: {e}"))?;
    }
    // Planned once, on the first request: reading headers and timing memory takes under a second.
    let cached: Arc<std::sync::OnceLock<String>> = Arc::new(std::sync::OnceLock::new());
    server.set_fit(Arc::new(move || {
        cached
            .get_or_init(|| {
                let speed = fit::measured_speed();
                let mut budget = fit_budget.clone();
                budget.stream_from_disk = fit_stream;
                match fit::check_all(&fit_dir, &budget, &speed, fit_context, fit_slots) {
                    Ok(rows) => fit::to_json(&rows, &budget, &speed),
                    Err(e) => {
                        format!("{{\"error\":{{\"type\":\"server_error\",\"message\":{e:?}}}}}")
                    }
                }
            })
            .clone()
    }));
    if args.iter().any(|a| a == "--sandbox") {
        // From here the server can write only in the agent's folders (and the log it already
        // opened). Done before the agent starts its threads, so they are limited too.
        let mut dirs: Vec<PathBuf> = Vec::new();
        for flag_name in ["--files", "--state"] {
            if let Some(d) = flag(args, flag_name) {
                std::fs::create_dir_all(&d).map_err(|e| format!("{d}: {e}"))?;
                dirs.push(PathBuf::from(d));
            }
        }
        let refs: Vec<&std::path::Path> = dirs.iter().map(PathBuf::as_path).collect();
        let applied = mouli_sandbox::restrict_writes(&refs)
            .map_err(|e| format!("--sandbox: {e} (not starting without it)"))?;
        eprintln!(
            "mouli-serve: --sandbox: writes are limited to {} (Landlock {})",
            if dirs.is_empty() {
                "nothing but /dev/null".to_string()
            } else {
                dirs.iter()
                    .map(|d| d.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            },
            applied.abi
        );
    }
    if agent {
        let mut cfg = AgentConfig::default();
        let files = flag(args, "--files");
        if let Some(dir) = files.clone() {
            // Everyone who may chat may also use files; approvers keep only `approve`.
            for (_, perms) in cfg.roles.iter_mut().filter(|(r, _)| r != "approver") {
                perms.push("files.*".into());
            }
            cfg.apps = Arc::new(move || vec![Box::new(Files::new(PathBuf::from(&dir)))]);
        }
        // Web reading is off unless an operator lists, per tenant, the hosts it may read.
        let web = match flag(args, "--web-allow") {
            Some(path) => {
                let text =
                    std::fs::read_to_string(&path).map_err(|e| format!("reading {path}: {e}"))?;
                Some(Web::parse_allow(&text).map_err(|e| format!("{path}: {e}"))?)
            }
            None => None,
        };
        // Secrets the agent may use by name; only meaningful for the browser, so they need a web list.
        let vault = match flag(args, "--secrets") {
            Some(path) => {
                if web.is_none() {
                    return Err(
                        "--secrets needs --web-allow: secrets are used by the browser tools".into(),
                    );
                }
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&path)
                    .map_err(|e| format!("reading {path}: {e}"))?
                    .permissions()
                    .mode();
                if mode & 0o077 != 0 {
                    return Err(format!(
                        "{path} can be read by others; run `chmod 600 {path}` first"
                    ));
                }
                let text =
                    std::fs::read_to_string(&path).map_err(|e| format!("reading {path}: {e}"))?;
                mouli_serve::vault::Vault::parse(&text).map_err(|e| format!("{path}: {e}"))?
            }
            None => mouli_serve::vault::Vault::default(),
        };
        let egress = match flag(args, "--egress-log") {
            Some(path) => {
                if web.is_none() {
                    return Err("--egress-log needs --web-allow".into());
                }
                // Opened now, before --sandbox: an open file stays writable afterwards.
                Some(
                    mouli_serve::web::Egress::open(std::path::Path::new(&path))
                        .map_err(|e| format!("{path}: {e}"))?,
                )
            }
            None => None,
        };
        let with_log = move |w: Web| match &egress {
            Some(log) => w.with_egress(Arc::clone(log)),
            None => w,
        };
        if let Some(allow) = web.clone() {
            for (_, perms) in cfg.roles.iter_mut().filter(|(r, _)| r != "approver") {
                perms.push("web.*".into());
                perms.push("browser.*".into());
            }
            let before = Arc::clone(&cfg.apps);
            cfg.apps = Arc::new(move || {
                let mut v = before();
                v.push(Box::new(with_log(Web::new(allow.clone()))));
                v.push(Box::new(
                    Browser::new(with_log(Web::new(allow.clone()))).with_vault(vault.clone()),
                ));
                v
            });
        }
        cfg.state = flag(args, "--state").map(PathBuf::from);
        server.try_enable_agent(&cfg)?;
        let tools = match (files.is_some(), web.is_some()) {
            (true, true) => "files, web, browser",
            (true, false) => "files",
            (false, true) => "web, browser",
            _ => "none",
        };
        let kept = cfg.state.as_ref().map_or_else(
            || "not kept across restarts".to_string(),
            |d| format!("kept in {}", d.display()),
        );
        eprintln!(
            "mouli-serve: agent endpoints on (roles user, approver, admin; tools: {tools}; state {kept})"
        );
    }
    let server = Arc::new(server);
    let active = Arc::new(AtomicUsize::new(0));
    let max_connections = match flag(args, "--max-connections") {
        None => MAX_CONNECTIONS,
        Some(n) => n
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=10_000).contains(n))
            .ok_or("--max-connections must be a number from 1 to 10000")?,
    };
    for conn in listener.incoming() {
        if stopping.load(Ordering::SeqCst) {
            break;
        }
        let Ok(mut stream) = conn else { continue };
        if active.fetch_add(1, Ordering::SeqCst) >= max_connections {
            active.fetch_sub(1, Ordering::SeqCst);
            let _ = mouli_serve::http::write_response(
                &mut stream,
                503,
                "application/json",
                br#"{"error":{"message":"busy","type":"server_error"}}"#,
                &[("Retry-After", "5")],
            );
            continue;
        }
        let (server, active) = (Arc::clone(&server), Arc::clone(&active));
        std::thread::spawn(move || {
            let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
            let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let mut s =
                mouli_serve::http::ReadDeadline::new(stream, REQUEST_READ_LIMIT, IO_TIMEOUT);
            server.handle(&mut s, now);
            active.fetch_sub(1, Ordering::SeqCst);
        });
    }
    // Stopping: no new connections; let the answers in progress finish, up to the grace time.
    eprintln!("mouli-serve: stopping; waiting for answers in progress");
    let until = std::time::Instant::now() + STOP_GRACE;
    while active.load(Ordering::SeqCst) > 0 && std::time::Instant::now() < until {
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("mouli-serve: stopped");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("--help" | "-h" | "help") => {
            println!("{HELP}");
            return;
        }
        Some("--version" | "-V") => {
            println!("mouli-serve {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some("keygen") => match (args.get(1), args.get(2)) {
            (Some(n), Some(f)) => keygen(n, f, &args[3..]),
            _ => Err(USAGE.into()),
        },
        Some("list") => match args.get(1) {
            Some(f) => list_keys(f),
            None => Err("usage: mouli-serve list KEYFILE".into()),
        },
        Some("revoke") => match (args.get(1), args.get(2)) {
            (Some(n), Some(f)) => revoke(n, f),
            _ => Err("usage: mouli-serve revoke NAME KEYFILE".into()),
        },
        Some("fit") => fit_command(&args[1..]),
        Some("pull") => pull_command(&args[1..]),
        Some("archive") => archive_command(&args[1..]),
        Some("healthcheck") => {
            let addr = args.get(1).map_or("127.0.0.1:8080", String::as_str);
            match mouli_serve::health::check(addr) {
                Ok(()) => return,
                Err(e) => Err(format!("unhealthy: {e}")),
            }
        }
        Some("config-check") => match args.get(1) {
            Some(f) => std::fs::read_to_string(f)
                .map_err(|e| format!("{f}: {e}"))
                .and_then(|t| mouli_serve::config::parse(&t).map_err(|e| format!("{f}: {e}")))
                .map(|o| println!("ok: serve {}", o.join(" "))),
            None => Err("usage: mouli-serve config-check FILE".into()),
        },
        Some("stage") => stage_command(&args[1..]),
        Some("seed") => seed_command(&args[1..]),
        Some("pipeline-check") => pipeline_check(&args[1..]),
        Some("serve") => serve(&args[1..]),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = result {
        eprintln!("mouli-serve: {e}");
        std::process::exit(2);
    }
}

const USAGE: &str = "usage: mouli-serve COMMAND (try --help)";

const HELP: &str = "mouli-serve: a model server with an OpenAI-style API

commands:
  serve --models DIR (--keys KEYFILE | --no-auth) [options]   run the server
  keygen NAME KEYFILE [--tenant T --user U --role R] [--days N] [--models A,B]   make an API key (shown once)
  list KEYFILE                                                 who has a key, which models, when it expires
  revoke NAME KEYFILE                                          remove a key
  pull OWNER/REPO/FILE.gguf | https://ADDRESS/FILE.gguf [--models DIR]   download a model
  archive list [--tier small,medium,large,huge]               the built-in list of models to keep offline
  archive get NAME|OWNER/REPO|all ... [--pattern P] [--dir DIR] [--streams N] [--tier T] [--queue FILE]
                                                               keep whole repositories offline (resumable; HF_TOKEN for gated ones)
  fit MODEL-OR-FOLDER [--ram-gb N] [--gpu-gb N] [--context N] [--slots N] [--stream]   will it fit, how fast?
  healthcheck [ADDR]                                           exit 0 if the server at ADDR answers /health
  config-check FILE                                            check a --config file and show the options it gives
  pipeline-check ADDR,ADDR --pipeline-secret-file FILE         ask each stage who it is; exit 0 if the pipeline is complete
  seed --models DIR --pipeline-secret-file FILE [--bind ADDR]   share model files with stages that have none (use `stage --fetch-from ADDR,ADDR --stage-cache DIR`)
  stage --models DIR --model NAME --layers A-B --pipeline-secret-file FILE [--bind ADDR] [--context N]
                                                               run layers A..B of a model for a pipeline

serve options:
  --config FILE          read options from FILE (`name = value` lines; the command line wins)
  --bind ADDR            listen address (default 127.0.0.1:8080)
  --per-minute N         requests per key per minute (default 60)
  --daily-tokens N       tokens per key per UTC day (0 = no limit)
  --no-ui                do not serve the chat page at /
  --log FILE             request log (never holds message text)
  --cors-origin ORIGIN   let browser pages from ORIGIN (or * for any) call the API
  --ram-gb N             memory the engine may use; --context N  context length; --stream  read weights on demand
  --sandbox              Linux: after start, the server may write only in --files and --state (Landlock)
  --max-connections N    open connections at once (default 128); more get 503. A request must arrive within 30 s
  --gpu                  run models on the GPU (Vulkan) when it can run them whole; needs a build with `--features gpu`
  --pipeline A:P,B:P     run models across `stage` machines (in any order), or `auto` to find them on the network; needs --pipeline-secret-file FILE
  --slots N              answer N requests at once (default 1); each has its own cache of --context tokens
  --agent [--files DIR] [--web-allow FILE] [--state DIR]   governed agent endpoints, tools and state
  --egress-log FILE      (with --web-allow) one line per outbound web request: time, tenant, method, host, result (no paths)
  --secrets FILE         (with --web-allow) secrets the agent can use by name: `tenant name host-pattern value`, chmod 600
  --upstream NAME=URL[#MODEL]   serve NAME by sending its chats to another OpenAI-style server
                         (https://host/v1; repeat for more); --upstream-key-file FILE holds its key
  --fallback NAME        when a local chat fails before any text, answer it from upstream NAME
  --no-auth              no key needed (this computer only; --allow-open-network overrides)

other: --version, --help. Docs: crates/mouli-serve/deploy/README.md";
