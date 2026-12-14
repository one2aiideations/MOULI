//! Show where a model would go: `plan MODEL.gguf [--ram GiB] [--gpu GiB] [--ctx N] [--stream]`.
use mouli_llm::gguf::MappedGguf;
use mouli_llm::plan::{plan, Budget, Place, Request, DEFAULT_RESERVE};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(path) = a.get(1) else {
        eprintln!("usage: plan MODEL.gguf [--ram GiB] [--gpu GiB] [--ctx N] [--stream]");
        std::process::exit(2);
    };
    let num = |flag: &str| {
        a.iter()
            .position(|x| x == flag)
            .and_then(|i| a.get(i + 1))
            .and_then(|v| v.parse::<f64>().ok())
    };
    let gib = |v: f64| (v * (1u64 << 30) as f64) as u64;
    let budget = Budget {
        ram: gib(num("--ram").unwrap_or(8.0)),
        gpu: num("--gpu").map(gib),
        stream_from_disk: a.iter().any(|x| x == "--stream"),
        ram_reserve: DEFAULT_RESERVE,
        gpu_reserve: DEFAULT_RESERVE,
    };
    let request = Request {
        context: num("--ctx").map(|c| c as usize),
        ..Request::default()
    };
    let file = match MappedGguf::open(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("plan: {path}: {e}");
            std::process::exit(1);
        }
    };
    match plan(file.gguf(), &budget, &request) {
        Ok(p) => {
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            println!("verdict: {:?}, context {}", p.verdict, p.context);
            println!(
                "gpu {:.0} MiB, ram {:.0} MiB, disk {:.0} MiB; cache {:.1} KiB per token",
                mib(p.gpu_bytes),
                mib(p.ram_bytes),
                mib(p.disk_bytes),
                p.kv_bytes_per_token as f64 / 1024.0
            );
            let count = |pl: Place| p.layers.iter().filter(|l| l.place == pl).count();
            println!(
                "layers: {} gpu, {} ram, {} disk; head on {:?}",
                count(Place::Gpu),
                count(Place::Ram),
                count(Place::Disk),
                p.head_place
            );
        }
        Err(e) => {
            eprintln!("plan: {e}");
            std::process::exit(1);
        }
    }
}
