//! `mouli-init run DIR`: supervises every `*.service` file in DIR until told to stop.
//! `mouli-init check DIR`: reads them and prints the start order.
#![forbid(unsafe_code)]

use mouli_init::{load, Supervisor, Timing};
use std::path::Path;
use std::sync::atomic::AtomicBool;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (cmd, dir) = (args.get(1).map(String::as_str), args.get(2));
    let (Some(cmd @ ("run" | "check")), Some(dir)) = (cmd, dir) else {
        eprintln!("usage: mouli-init run DIR | mouli-init check DIR");
        std::process::exit(2);
    };
    let services = match load(Path::new(dir)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("mouli-init: {e}");
            std::process::exit(1);
        }
    };
    if cmd == "check" {
        for s in &services {
            println!("{}  ({})", s.name, s.exec.join(" "));
        }
        return;
    }
    // Without a signal handler (that needs unsafe code), TERM ends this program at once and the
    // children are left to the kernel; a graceful stop is `stop_all` through the library.
    let stop = AtomicBool::new(false);
    let mut sup = Supervisor::new(services, Timing::default());
    sup.run(&stop, &mut |l| eprintln!("mouli-init: {l}"));
}
