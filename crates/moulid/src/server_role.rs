//! The headless server role (`mouli.role=server` on the kernel command line): no chat, no screen
//! UI. After the network is up and the data partition is mounted, `moulid` keeps the server
//! programs running and restarts any that stop.
//!
//! Everything is read from the data partition (`MOULI-DATA`), under `server/`:
//!
//! | file | what |
//! |------|------|
//! | `keys` | API keys, as `mouli-serve --keys` reads them. Without it nothing listens on the network. |
//! | `mouli-serve.conf` | optional `--config` file for the API server |
//! | `secret` | the shared secret for stages, seeds and the mesh (at least 16 characters) |
//! | `gpu` | optional, empty: run the API server and the stage on the GPU (`/usr/bin/mouli-serve-gpu`, in the GPU image) |
//! | `stage.args`, `seed.args`, `mesh.args` | optional: one argument per line for `mouli-serve stage`, `mouli-serve seed` and `mouli-meshd run`; a file that exists starts that service |
//!
//! Models live in `models/` on the same partition. Arguments are passed to the programs as they
//! are, one per argument, never through a shell.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// A program to keep running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Service {
    /// Shown in the log.
    pub name: &'static str,
    /// The program.
    pub program: PathBuf,
    /// Its arguments.
    pub args: Vec<String>,
}

/// Arguments from a file: one per line, blank lines and `#` comments skipped.
#[must_use]
pub fn read_args(text: &str) -> Vec<String> {
    text.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.contains('\0'))
        .map(str::to_string)
        .collect()
}

/// What to run for the data partition at `root`, with the programs in `bin`. Also says (second
/// value) what is missing and why a service was left out.
#[must_use]
pub fn services(root: &Path, bin: &Path) -> (Vec<Service>, Vec<String>) {
    let server = root.join("server");
    let mut out = Vec::new();
    let mut notes = Vec::new();
    let text = |name: &str| std::fs::read_to_string(server.join(name)).ok();
    let s = |p: PathBuf| p.to_string_lossy().into_owned();
    // The GPU build is a separate program (the static one cannot load a graphics driver), and is
    // used only when asked for with `server/gpu` and when the image has it.
    let gpu_bin = bin.join("mouli-serve-gpu");
    let use_gpu = server.join("gpu").exists() && gpu_bin.exists();
    if server.join("gpu").exists() && !gpu_bin.exists() {
        notes.push("server/gpu is set but this image has no GPU build (mouli-serve-gpu); running on the CPU".into());
    }
    let serve_bin = if use_gpu {
        gpu_bin
    } else {
        bin.join("mouli-serve")
    };
    let secret = server.join("secret");
    let have_secret = std::fs::read_to_string(&secret).is_ok_and(|t| t.trim().len() >= 16);

    let keys = server.join("keys");
    if keys.exists() {
        let mut args = vec!["serve".to_string()];
        if let Some(conf) = server
            .join("mouli-serve.conf")
            .exists()
            .then(|| server.join("mouli-serve.conf"))
        {
            args.extend(["--config".into(), s(conf)]);
        }
        args.extend([
            "--models".into(),
            s(root.join("models")),
            "--keys".into(),
            s(keys),
            "--bind".into(),
            "0.0.0.0:8080".into(),
        ]);
        if use_gpu {
            args.push("--gpu".into());
        }
        out.push(Service {
            name: "api",
            program: serve_bin.clone(),
            args,
        });
    } else {
        notes.push(format!(
            "no API keys: put a key file at {} on the data partition; nothing listens on the network until then",
            keys.display()
        ));
    }
    for (file, name, program, first) in [
        ("stage.args", "stage", "mouli-serve", Some("stage")),
        ("seed.args", "seed", "mouli-serve", Some("seed")),
        ("mesh.args", "mesh", "mouli-meshd", Some("run")),
    ] {
        let Some(t) = text(file) else { continue };
        if !have_secret {
            notes.push(format!(
                "{name}: {} needs a shared secret of at least 16 characters in {}; not started",
                file,
                secret.display()
            ));
            continue;
        }
        let mut args: Vec<String> = first.map(str::to_string).into_iter().collect();
        args.extend(read_args(&t));
        if use_gpu && name == "stage" && !args.iter().any(|a| a == "--gpu") {
            args.push("--gpu".into());
        }
        if !args
            .iter()
            .any(|a| a == "--pipeline-secret-file" || a == "--secret-file")
        {
            args.push(if name == "mesh" {
                "--secret-file".into()
            } else {
                "--pipeline-secret-file".into()
            });
            args.push(s(secret.clone()));
        }
        out.push(Service {
            name: match name {
                "stage" => "stage",
                "seed" => "seed",
                _ => "mesh",
            },
            program: if use_gpu && program == "mouli-serve" {
                serve_bin.clone()
            } else {
                bin.join(program)
            },
            args,
        });
    }
    (out, notes)
}

struct Running {
    service: Service,
    child: Option<Child>,
    /// Seconds to wait before the next start, doubling up to 30.
    backoff: u64,
    next: Instant,
}

/// Keeps `services` running until `stop` returns true, restarting any that exit (waiting 1, 2, 4
/// ... 30 seconds between tries; a service that ran for a minute starts over at 1). `say` gets log lines.
pub fn supervise(
    services: Vec<Service>,
    stop: &mut dyn FnMut() -> bool,
    say: &mut dyn FnMut(&str),
    tick: Duration,
) {
    let mut run: Vec<(Running, Instant)> = services
        .into_iter()
        .map(|service| {
            (
                Running {
                    service,
                    child: None,
                    backoff: 1,
                    next: Instant::now(),
                },
                Instant::now(),
            )
        })
        .collect();
    while !stop() {
        for (r, started) in &mut run {
            if let Some(child) = &mut r.child {
                match child.try_wait() {
                    Ok(None) => continue,
                    Ok(Some(status)) => {
                        say(&format!(
                            "MOULI server: {} stopped ({status}); restarting",
                            r.service.name
                        ));
                    }
                    Err(e) => say(&format!("MOULI server: {}: {e}", r.service.name)),
                }
                if started.elapsed() > Duration::from_secs(60) {
                    r.backoff = 1;
                }
                r.child = None;
                r.next = Instant::now() + Duration::from_secs(r.backoff);
                r.backoff = (r.backoff * 2).min(30);
            }
            if Instant::now() < r.next {
                continue;
            }
            let mut command = Command::new(&r.service.program);
            command.args(&r.service.args).stdin(Stdio::null());
            match mouli_utility::child::spawn(&mut command) {
                Ok(c) => {
                    say(&format!(
                        "MOULI server: {} started (pid {})",
                        r.service.name,
                        c.id()
                    ));
                    r.child = Some(c);
                    *started = Instant::now();
                }
                Err(e) => {
                    say(&format!(
                        "MOULI server: cannot start {}: {e}",
                        r.service.program.display()
                    ));
                    r.next = Instant::now() + Duration::from_secs(r.backoff);
                    r.backoff = (r.backoff * 2).min(30);
                }
            }
        }
        std::thread::sleep(tick);
    }
    let children = run.iter_mut().filter_map(|(r, _)| r.child.take()).collect();
    stop_all(children, STOP_GRACE);
}

/// How long a service has to finish what it is doing before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(15);

/// Asks every program to stop (SIGTERM; `mouli-serve` then finishes the requests in hand),
/// waits up to `grace` for all of them together, and kills the ones still running.
fn stop_all(mut children: Vec<Child>, grace: Duration) {
    #[cfg(target_os = "linux")]
    for c in &mut children {
        use nix::sys::signal::{kill, Signal};
        // Only a child not yet collected: its process id cannot belong to another program.
        if matches!(c.try_wait(), Ok(None)) {
            if let Ok(pid) = i32::try_from(c.id()) {
                let _ = kill(nix::unistd::Pid::from_raw(pid), Signal::SIGTERM);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let grace = Duration::ZERO;
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline
        && children
            .iter_mut()
            .any(|c| matches!(c.try_wait(), Ok(None)))
    {
        std::thread::sleep(Duration::from_millis(50));
    }
    for c in &mut children {
        let _ = c.kill();
        let _ = c.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("moulid-server-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("server")).unwrap();
        d
    }

    #[test]
    fn no_keys_means_nothing_listens_and_the_reason_is_given() {
        let root = scratch("nokeys");
        let (svc, notes) = services(&root, Path::new("/usr/bin"));
        assert!(svc.is_empty());
        assert!(notes[0].contains("no API keys"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn keys_start_the_api_and_the_other_services_need_their_files_and_a_secret() {
        let root = scratch("full");
        let s = root.join("server");
        std::fs::write(s.join("keys"), "x").unwrap();
        std::fs::write(
            s.join("stage.args"),
            "# first half\n--model\nllama\n--layers\n0-8\n\n--fetch-from\n10.0.0.2:8093\n",
        )
        .unwrap();
        std::fs::write(s.join("mesh.args"), "--stage-port\n8090\n").unwrap();
        let (svc, notes) = services(&root, Path::new("/usr/bin"));
        assert_eq!(svc.len(), 1, "no secret yet: only the API");
        assert!(notes
            .iter()
            .any(|n| n.contains("stage") && n.contains("secret")));
        assert!(notes.iter().any(|n| n.contains("mesh")));
        assert!(svc[0]
            .args
            .windows(2)
            .any(|w| w == ["--bind", "0.0.0.0:8080"]));
        std::fs::write(s.join("secret"), "a shared secret 0123456").unwrap();
        let (svc, notes) = services(&root, Path::new("/usr/bin"));
        assert!(notes.is_empty(), "{notes:?}");
        let names: Vec<_> = svc.iter().map(|x| x.name).collect();
        assert_eq!(names, ["api", "stage", "mesh"]);
        let stage = &svc[1];
        assert_eq!(
            &stage.args[..5],
            ["stage", "--model", "llama", "--layers", "0-8"]
        );
        assert!(stage
            .args
            .windows(2)
            .any(|w| w[0] == "--pipeline-secret-file" && w[1].ends_with("server/secret")));
        assert!(svc[2].args.windows(2).any(|w| w[0] == "--secret-file"));
        assert_eq!(svc[2].program, Path::new("/usr/bin/mouli-meshd"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_service_that_exits_is_started_again_and_stopping_kills_it() {
        let svc = vec![Service {
            name: "api",
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), "exit 0".into()],
        }];
        let mut lines = Vec::new();
        let began = Instant::now();
        let mut stop = || began.elapsed() > Duration::from_millis(2500);
        supervise(
            svc,
            &mut stop,
            &mut |l| lines.push(l.to_string()),
            Duration::from_millis(50),
        );
        let starts = lines.iter().filter(|l| l.contains("started")).count();
        assert!(starts >= 2, "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("restarting")));
        let svc = vec![Service {
            name: "stage",
            program: PathBuf::from("/nonexistent/program"),
            args: vec![],
        }];
        let mut lines = Vec::new();
        let began = Instant::now();
        let mut stop = || began.elapsed() > Duration::from_millis(300);
        supervise(
            svc,
            &mut stop,
            &mut |l| lines.push(l.to_string()),
            Duration::from_millis(50),
        );
        assert!(lines[0].contains("cannot start"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stopping_lets_a_program_finish_and_kills_one_that_will_not() {
        let dir = scratch("stop");
        let start = |script: String| {
            let mut command = Command::new("/bin/sh");
            command.args(["-c", &script]);
            mouli_utility::child::spawn(&mut command).unwrap()
        };
        let (ready, finished) = (dir.join("ready"), dir.join("finished"));
        let polite = start(format!(
            "trap 'echo > {}; exit 0' TERM; echo > {}; while true; do sleep 0.05; done",
            finished.display(),
            ready.display()
        ));
        let stubborn_ready = dir.join("stubborn");
        let stubborn = start(format!(
            "trap '' TERM; echo > {}; while true; do sleep 0.05; done",
            stubborn_ready.display()
        ));
        let began = Instant::now();
        while !(ready.exists() && stubborn_ready.exists()) {
            assert!(began.elapsed() < Duration::from_secs(10), "not started");
            std::thread::sleep(Duration::from_millis(20));
        }
        let began = Instant::now();
        stop_all(vec![polite, stubborn], Duration::from_millis(600));
        assert!(finished.exists(), "asked to stop, not killed");
        assert!(began.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn the_gpu_build_is_used_only_when_asked_for_and_present() {
        let root = scratch("gpu");
        let bin = scratch("gpubin");
        let s = root.join("server");
        std::fs::write(s.join("keys"), "x").unwrap();
        std::fs::write(s.join("secret"), "a shared secret 0123456").unwrap();
        std::fs::write(s.join("stage.args"), "--model\nm\n--layers\n0-4\n").unwrap();
        // Not asked for: the usual program, on the CPU.
        let (svc, notes) = services(&root, &bin);
        assert!(notes.is_empty());
        assert!(svc
            .iter()
            .all(|x| x.program.ends_with("mouli-serve") && !x.args.contains(&"--gpu".to_string())));
        // Asked for, but the image has no GPU build: said so, CPU.
        std::fs::write(s.join("gpu"), "").unwrap();
        let (svc, notes) = services(&root, &bin);
        assert!(notes[0].contains("no GPU build"));
        assert!(svc.iter().all(|x| x.program.ends_with("mouli-serve")));
        // Asked for and present: the API and the stage run the GPU program with --gpu.
        std::fs::write(bin.join("mouli-serve-gpu"), "").unwrap();
        let (svc, notes) = services(&root, &bin);
        assert!(notes.is_empty());
        for x in &svc {
            assert!(x.program.ends_with("mouli-serve-gpu"), "{x:?}");
            assert!(x.args.contains(&"--gpu".to_string()), "{x:?}");
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&bin);
    }

    #[test]
    fn argument_files_skip_comments_and_blanks() {
        assert_eq!(read_args("# c\n a \n\n--b\n"), ["a", "--b"]);
    }
}
