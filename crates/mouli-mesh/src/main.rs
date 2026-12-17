//! `mouli-meshd`: announces this machine to the others on the network and plans how to split a
//! model across them.
//!
//! ```text
//! mouli-meshd profile [--bench]
//! mouli-meshd run  --secret-file F [--port 8092] [--interval 5] [--stage-port 8090] [--bench]
//! mouli-meshd plan --secret-file F --layers N --layer-mb MB [--head-mb MB] [--listen 6] [--port 8092] [--peers HOST,...]
//! mouli-meshd up   --secret-file F --model NAME --seeds HOST:PORT,... --layers N --layer-mb MB [--watch]
//! ```

use mouli_mesh::agent::{Agent, Assignment, StageLauncher};
use mouli_mesh::profile::Profile;
use mouli_mesh::registry::{is_who, open, seal, seal_who, unix_now, Registry, MAX_PACKET};
use mouli_mesh::schedule::{route, Model, Node, Route, Share};
use std::net::{IpAddr, SocketAddr, TcpStream, UdpSocket};
use std::time::{Duration, Instant};

const DEFAULT_PORT: u16 = 8092;

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    match flag(args, name) {
        None => Ok(default),
        Some(v) => v
            .parse()
            .map_err(|_| format!("{name} wants a number, not {v:?}")),
    }
}

fn secret(args: &[String]) -> Result<Vec<u8>, String> {
    let path = flag(args, "--secret-file").ok_or("--secret-file FILE is required")?;
    let s = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let s = s.trim().as_bytes().to_vec();
    if s.len() < 16 {
        return Err("the secret must be at least 16 characters".into());
    }
    Ok(s)
}

fn describe(p: &Profile) -> String {
    let gpus = if p.gpus.is_empty() {
        "no GPU".to_string()
    } else {
        p.gpus
            .iter()
            .map(|g| format!("{} {} {} MB", g.vendor, g.name, g.vram_mb))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "{}: {} threads, {} MB RAM ({} free), {gpus}, {:.1} GB/s memory, {:.0} GFLOPS",
        p.id, p.threads, p.ram_mb, p.ram_free_mb, p.mem_gbps, p.gflops
    )
}

fn socket(port: u16) -> Result<UdpSocket, String> {
    let s = UdpSocket::bind(("0.0.0.0", port)).map_err(|e| format!("port {port}: {e}"))?;
    s.set_broadcast(true).map_err(|e| e.to_string())?;
    Ok(s)
}

/// Hears announcements until `until`. A machine heard for the first time is answered with `reply`
/// (our own announcement), straight to where it came from, so a machine that asks gets an answer
/// at once and from any port.
fn listen(
    sock: &UdpSocket,
    key: &[u8],
    reg: &mut Registry,
    until: Instant,
    reply: Option<&[u8]>,
    quiet: bool,
    mut agent: Option<&mut Agent>,
) {
    let mut buf = [0u8; MAX_PACKET + 1];
    while Instant::now() < until {
        let left = until.saturating_duration_since(Instant::now());
        let _ = sock.set_read_timeout(Some(left.max(Duration::from_millis(10))));
        let Ok((n, from)) = sock.recv_from(&mut buf) else {
            continue;
        };
        if let Some(a) = agent.as_deref_mut() {
            if let Some(line) = a.handle(key, &buf[..n]) {
                println!("{line}");
            }
        }
        if is_who(key, &buf[..n], unix_now()) {
            if let Some(r) = reply {
                let _ = sock.send_to(r, from);
            }
            continue;
        }
        if let Some((p, ts)) = open(key, &buf[..n]) {
            let line = describe(&p);
            if reg.update_at(p, ts, from.ip(), Instant::now()) {
                if !quiet {
                    println!("{} {line}", from.ip());
                }
                if let Some(r) = reply {
                    let _ = sock.send_to(r, from);
                }
            }
        }
    }
}

/// Where announcements go besides the local broadcast: `--peers HOST[:PORT],...` (machines on
/// other networks, which broadcasts do not reach).
fn peers(args: &[String], port: u16) -> Vec<String> {
    // `--peers A,B` on the command line, and `--peers-file F` (one HOST[:PORT] per line, `#`
    // comments), read again each time so a machine can be joined by adding a line.
    let mut raw: Vec<String> = flag(args, "--peers")
        .map(|v| v.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    if let Some(text) = flag(args, "--peers-file").and_then(|f| std::fs::read_to_string(f).ok()) {
        raw.extend(
            text.lines()
                .map(|l| l.split('#').next().unwrap_or("").to_string()),
        );
    }
    raw.iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty() && p.len() <= 200 && !p.contains(char::is_whitespace))
        .map(|p| {
            if p.rsplit_once(':')
                .is_some_and(|(_, n)| n.parse::<u16>().is_ok())
            {
                p.to_string()
            } else {
                format!("{p}:{port}")
            }
        })
        .collect()
}

fn send_all(sock: &UdpSocket, packet: &[u8], port: u16, extra: &[String]) {
    let _ = sock.send_to(packet, ("255.255.255.255", port));
    let _ = sock.send_to(packet, ("127.0.0.1", port));
    for p in extra {
        let _ = sock.send_to(packet, p.as_str());
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let key = secret(args)?;
    let port = number(args, "--port", DEFAULT_PORT)?;
    let every = Duration::from_secs(number(args, "--interval", 5u64)?.max(1));
    let extra = peers(args, port);
    let mut me = Profile::read();
    me.stage_port = number(args, "--stage-port", 8090)?;
    if args.iter().any(|a| a == "--bench") {
        me.bench();
    }
    println!("this machine: {}", describe(&me));
    // With --stage-program, this machine starts and stops its stage when the planner says so.
    let mut agent = flag(args, "--stage-program").map(|program| {
        Agent::new(
            &me.id,
            StageLauncher {
                program: program.to_string(),
                secret_file: flag(args, "--secret-file").unwrap_or_default().to_string(),
                cache_dir: flag(args, "--stage-cache")
                    .unwrap_or("stage-cache")
                    .to_string(),
                bind: format!("0.0.0.0:{}", me.stage_port),
                gpu: args.iter().any(|a| a == "--gpu"),
            },
        )
    });
    let sock = socket(port)?;
    let mut reg = Registry::default();
    loop {
        // Free memory changes; the rest stays as measured.
        let now = Profile::read();
        me.ram_free_mb = now.ram_free_mb;
        let packet = seal(&key, &me);
        send_all(&sock, &packet, port, &extra);
        listen(
            &sock,
            &key,
            &mut reg,
            Instant::now() + every,
            Some(&packet),
            false,
            agent.as_mut(),
        );
    }
}

/// Round trip to a machine, estimated by how long a connection to its stage port takes to open
/// (or to be refused: the answer travels the same way).
fn rtt_ms(ip: IpAddr, port: u16) -> f64 {
    let t = Instant::now();
    let _ = TcpStream::connect_timeout(
        &SocketAddr::new(ip, port.max(1)),
        Duration::from_millis(500),
    );
    t.elapsed().as_secs_f64() * 1000.0
}

struct Seen {
    nodes: Vec<Node>,
    at: Vec<(String, IpAddr, u16)>,
}

/// Asks the network who is there and turns the answers into planner nodes.
fn gather(
    args: &[String],
    key: &[u8],
    port: u16,
    wait: Duration,
    show: bool,
) -> Result<Seen, String> {
    // Any free port: machines that are running answer to wherever the question came from, so this
    // works on a machine that is itself running `mouli-meshd run`.
    let sock = socket(0)?;
    let me = Profile::read();
    let mut reg = Registry::default();
    send_all(&sock, &seal_who(key, unix_now()), port, &peers(args, port));
    listen(
        &sock,
        key,
        &mut reg,
        Instant::now() + wait,
        None,
        true,
        None,
    );
    let mut nodes = Vec::new();
    let mut at = Vec::new();
    for (p, ip) in reg.live(Instant::now(), wait + Duration::from_secs(30)) {
        if show {
            println!("{ip} {}", describe(p));
        }
        nodes.push(Node {
            id: p.id.clone(),
            mem_mb: p.usable_mb(),
            // --gpu-gbps: a GPU's own speed, when this machine has one (see `profile --bench`).
            speed: p.speed(),
            rtt_ms: if p.id == me.id || p.stage_port == 0 {
                0.0
            } else {
                rtt_ms(ip, p.stage_port)
            },
        });
        at.push((p.id.clone(), ip, p.stage_port));
    }
    if nodes.is_empty() {
        return Err(
            "no machine answered: is `mouli-meshd run` going on the others, with the same secret?"
                .into(),
        );
    }
    Ok(Seen { nodes, at })
}

fn model_of(args: &[String]) -> Result<Model, String> {
    let model = Model {
        layers: number(args, "--layers", 0usize)?,
        layer_mb: number(args, "--layer-mb", 0u64)?,
        head_mb: number(args, "--head-mb", 0u64)?,
    };
    if model.layers == 0 || model.layer_mb == 0 {
        return Err(
            "--layers N and --layer-mb MB are required (`mouli-serve fit MODEL` shows sizes)"
                .into(),
        );
    }
    Ok(model)
}

fn plan(args: &[String]) -> Result<(), String> {
    let key = secret(args)?;
    let port = number(args, "--port", DEFAULT_PORT)?;
    let model = model_of(args)?;
    let seen = gather(
        args,
        &key,
        port,
        Duration::from_secs(number(args, "--listen", 6u64)?),
        true,
    )?;
    match route(&model, &seen.nodes).map_err(|e| e.to_string())? {
        Route::Local(id) => println!("\nplace the whole model on {id}; no pipeline needed"),
        Route::Pipeline(shares) => {
            println!("\nsplit the model:");
            let mut addrs = Vec::new();
            for s in &shares {
                let (_, ip, sp) = seen
                    .at
                    .iter()
                    .find(|w| w.0 == s.node)
                    .ok_or("unknown node")?;
                println!(
                    "  {ip}: mouli-serve stage --model NAME --layers {}-{} --bind 0.0.0.0:{sp} --pipeline-secret-file F",
                    s.lo, s.hi
                );
                addrs.push(format!("{ip}:{sp}"));
            }
            println!(
                "  then: mouli-serve serve --pipeline {} --pipeline-secret-file F",
                addrs.join(",")
            );
        }
    }
    Ok(())
}

/// `up`: make the plan and tell each machine its layers; with `--watch`, plan again every
/// `--interval` seconds and tell the machines again whenever the plan changes (a machine joined,
/// went away, or changed).
fn up(args: &[String]) -> Result<(), String> {
    let key = secret(args)?;
    let port = number(args, "--port", DEFAULT_PORT)?;
    let model = model_of(args)?;
    let name = flag(args, "--model").ok_or("--model NAME is required")?;
    let seeds: Vec<String> = flag(args, "--seeds")
        .ok_or("--seeds HOST:PORT,... is required (machines running `mouli-serve seed`)")?
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let every = Duration::from_secs(number(args, "--interval", 10u64)?.max(2));
    let watch = args.iter().any(|a| a == "--watch");
    let sock = socket(0)?;
    let mut last: Option<Vec<Share>> = None;
    loop {
        let seen = gather(args, &key, port, Duration::from_secs(4), false)?;
        let shares = match route(&model, &seen.nodes) {
            Ok(Route::Pipeline(s)) => Some(s),
            Ok(Route::Local(id)) => Some(vec![Share {
                node: id,
                lo: 0,
                hi: model.layers,
            }]),
            Err(e) => {
                eprintln!("mouli-meshd: {e}");
                None
            }
        };
        if let Some(shares) = shares.filter(|s| last.as_ref() != Some(s)) {
            let mut addrs = Vec::new();
            for s in &shares {
                let (_, ip, sp) = seen
                    .at
                    .iter()
                    .find(|w| w.0 == s.node)
                    .ok_or("unknown node")?;
                let a = Assignment {
                    target: s.node.clone(),
                    model: name.to_string(),
                    lo: s.lo,
                    hi: s.hi,
                    seeds: seeds.clone(),
                };
                if !a.valid() {
                    return Err("the model name or seeds are not valid (letters, digits, _ . - and host:port)".into());
                }
                let packet = a.seal(&key, unix_now());
                let _ = sock.send_to(&packet, (*ip, port));
                println!("{ip}: layers {}-{}", s.lo, s.hi);
                addrs.push(format!("{ip}:{sp}"));
            }
            println!(
                "serve with: mouli-serve serve --pipeline {} --pipeline-secret-file F",
                addrs.join(",")
            );
            last = Some(shares);
        }
        if !watch {
            return Ok(());
        }
        std::thread::sleep(every);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("profile") => {
            let mut p = Profile::read();
            if args.iter().any(|a| a == "--bench") {
                p.bench();
            }
            print!("{}", p.encode());
            println!("\n{}", describe(&p));
            Ok(())
        }
        Some("run") => run(&args),
        Some("plan") => plan(&args),
        Some("up") => up(&args),
        _ => {
            eprintln!(
                "usage: mouli-meshd profile [--bench]\n       mouli-meshd run --secret-file F [--port N] [--interval S] [--stage-port N] [--bench] [--peers HOST,..] [--stage-program P --stage-cache DIR [--gpu]]\n       mouli-meshd plan --secret-file F --layers N --layer-mb MB [--head-mb MB] [--listen S] [--port N] [--peers HOST,..]\n       mouli-meshd up --secret-file F --model NAME --seeds HOST:PORT,.. --layers N --layer-mb MB [--head-mb MB] [--watch] [--interval S]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("mouli-meshd: {e}");
        std::process::exit(1);
    }
}
