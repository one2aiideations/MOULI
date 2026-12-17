//! `mouli-meshd`: announces this machine to the others on the network and plans how to split a
//! model across them.
//!
//! ```text
//! mouli-meshd profile [--bench]
//! mouli-meshd run  --secret-file F [--port 8092] [--interval 5] [--stage-port 8090] [--bench]
//! mouli-meshd plan --secret-file F --layers N --layer-mb MB [--head-mb MB] [--listen 6] [--port 8092]
//! ```

use mouli_mesh::profile::Profile;
use mouli_mesh::registry::{open, seal, Registry, MAX_PACKET};
use mouli_mesh::schedule::{route, Model, Node, Route};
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
) {
    let mut buf = [0u8; MAX_PACKET + 1];
    while Instant::now() < until {
        let left = until.saturating_duration_since(Instant::now());
        let _ = sock.set_read_timeout(Some(left.max(Duration::from_millis(10))));
        let Ok((n, from)) = sock.recv_from(&mut buf) else {
            continue;
        };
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

fn run(args: &[String]) -> Result<(), String> {
    let key = secret(args)?;
    let port = number(args, "--port", DEFAULT_PORT)?;
    let every = Duration::from_secs(number(args, "--interval", 5u64)?.max(1));
    let mut me = Profile::read();
    me.stage_port = number(args, "--stage-port", 8090)?;
    if args.iter().any(|a| a == "--bench") {
        me.bench();
    }
    println!("this machine: {}", describe(&me));
    let sock = socket(port)?;
    let mut reg = Registry::default();
    loop {
        // Free memory changes; the rest stays as measured.
        let now = Profile::read();
        me.ram_free_mb = now.ram_free_mb;
        let packet = seal(&key, &me);
        let _ = sock.send_to(&packet, ("255.255.255.255", port));
        let _ = sock.send_to(&packet, ("127.0.0.1", port));
        listen(
            &sock,
            &key,
            &mut reg,
            Instant::now() + every,
            Some(&packet),
            false,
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

fn plan(args: &[String]) -> Result<(), String> {
    let key = secret(args)?;
    let port = number(args, "--port", DEFAULT_PORT)?;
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
    let wait = Duration::from_secs(number(args, "--listen", 6u64)?);
    // Any free port: machines that are running answer to wherever the question came from, so this
    // works on a machine that is itself running `mouli-meshd run`.
    let sock = socket(0)?;
    let me = Profile::read();
    let mut reg = Registry::default();
    let ask = seal(&key, &me);
    let _ = sock.send_to(&ask, ("255.255.255.255", port));
    let _ = sock.send_to(&ask, ("127.0.0.1", port));
    listen(&sock, &key, &mut reg, Instant::now() + wait, None, true);
    if reg
        .live(Instant::now(), wait)
        .iter()
        .all(|(p, _)| p.id != me.id)
    {
        reg.update(me.clone(), IpAddr::from([127, 0, 0, 1]), Instant::now());
    }
    let found = reg.live(Instant::now(), wait + Duration::from_secs(30));
    if found.is_empty() {
        return Err(
            "no machine answered: is `mouli-meshd run` going on the others, with the same secret?"
                .into(),
        );
    }
    let mut nodes = Vec::new();
    let mut where_ = Vec::new();
    for (p, ip) in &found {
        let local = p.id == me.id;
        println!("{ip} {}", describe(p));
        nodes.push(Node {
            id: p.id.clone(),
            mem_mb: p.usable_mb(),
            speed: p.speed(),
            rtt_ms: if local || p.stage_port == 0 {
                0.0
            } else {
                rtt_ms(*ip, p.stage_port)
            },
        });
        where_.push((p.id.clone(), *ip, p.stage_port));
    }
    match route(&model, &nodes).map_err(|e| e.to_string())? {
        Route::Local(id) => println!("\nplace the whole model on {id}; no pipeline needed"),
        Route::Pipeline(shares) => {
            println!("\nsplit the model:");
            let mut addrs = Vec::new();
            for s in &shares {
                let (_, ip, sp) = where_
                    .iter()
                    .find(|w| w.0 == s.node)
                    .ok_or("unknown node")?;
                println!(
                    "  {ip}: mouli-serve stage --model NAME --layers {}-{} --bind 0.0.0.0:{sp} --pipeline-secret-file F",
                    s.lo,
                    s.hi - 1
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
        _ => {
            eprintln!(
                "usage: mouli-meshd profile [--bench]\n       mouli-meshd run --secret-file F [--port N] [--interval S] [--stage-port N] [--bench]\n       mouli-meshd plan --secret-file F --layers N --layer-mb MB [--head-mb MB] [--listen S] [--port N]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("mouli-meshd: {e}");
        std::process::exit(1);
    }
}
