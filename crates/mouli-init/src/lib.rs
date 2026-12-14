//! MOULI-INIT: starts services in order, restarts them when they fail (with growing pauses, and
//! gives up on one that keeps dying at once), and stops them cleanly: a polite TERM first, then
//! KILL after a grace period.
//!
//! A service is one small file, `NAME.service`, of `key = value` lines (`#` starts a comment):
//!
//! ```text
//! exec = /usr/bin/mouli-serve serve --models /models --keys /data/keys
//! after = network            # start this one after `network` has been started (repeatable)
//! restart = on-failure       # always | on-failure | never
//! env = RUST_LOG=info        # repeatable
//! ```
//!
//! `exec` is split on spaces; quote nothing (put anything fancier in a script).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// When to start a service again after it exits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restart {
    /// Whenever it exits.
    Always,
    /// Only when it exits with a failure or is killed.
    OnFailure,
    /// Never.
    Never,
}

/// One service, as read from its file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Service {
    /// The file name without `.service`.
    pub name: String,
    /// Program and arguments.
    pub exec: Vec<String>,
    /// Services that must have been started first.
    pub after: Vec<String>,
    /// Restart policy.
    pub restart: Restart,
    /// Extra environment variables.
    pub env: Vec<(String, String)>,
}

impl Service {
    /// Reads a service description.
    pub fn parse(name: &str, text: &str) -> Result<Service, String> {
        let mut s = Service {
            name: name.to_string(),
            exec: vec![],
            after: vec![],
            restart: Restart::OnFailure,
            env: vec![],
        };
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or(format!("{name}: line {}: expected key = value", n + 1))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "exec" => s.exec = v.split_whitespace().map(String::from).collect(),
                "after" => s.after.push(v.to_string()),
                "restart" => {
                    s.restart = match v {
                        "always" => Restart::Always,
                        "on-failure" => Restart::OnFailure,
                        "never" => Restart::Never,
                        o => {
                            return Err(format!(
                                "{name}: restart must be always, on-failure or never, not {o}"
                            ))
                        }
                    }
                }
                "env" => {
                    let (a, b) = v
                        .split_once('=')
                        .ok_or(format!("{name}: env needs NAME=VALUE"))?;
                    s.env.push((a.trim().to_string(), b.trim().to_string()));
                }
                o => return Err(format!("{name}: unknown key {o}")),
            }
        }
        if s.exec.is_empty() {
            return Err(format!("{name}: no exec line"));
        }
        Ok(s)
    }
}

/// Reads every `*.service` file in a folder, and orders them so each comes after the ones it
/// names. A missing dependency or a cycle is an error.
pub fn load(dir: &Path) -> Result<Vec<Service>, String> {
    let mut all = Vec::new();
    let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut paths: Vec<_> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "service"))
        .collect();
    paths.sort();
    for p in paths {
        let name = p
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        all.push(Service::parse(&name, &text)?);
    }
    order(all)
}

/// Puts services in start order.
pub fn order(mut left: Vec<Service>) -> Result<Vec<Service>, String> {
    let names: Vec<String> = left.iter().map(|s| s.name.clone()).collect();
    for s in &left {
        if let Some(d) = s.after.iter().find(|d| !names.contains(d)) {
            return Err(format!("{}: waits for {d}, which does not exist", s.name));
        }
    }
    let mut done: Vec<Service> = Vec::new();
    while !left.is_empty() {
        let Some(i) = left
            .iter()
            .position(|s| s.after.iter().all(|d| done.iter().any(|x| &x.name == d)))
        else {
            return Err(format!(
                "these wait for each other: {}",
                left.iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        };
        done.push(left.remove(i));
    }
    Ok(done)
}

/// Pauses and limits, so tests can run fast.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// How often children are looked at.
    pub poll: Duration,
    /// The first pause before a restart; it doubles each time up to `backoff_max`.
    pub backoff_base: Duration,
    /// The longest pause.
    pub backoff_max: Duration,
    /// A run at least this long counts as healthy and resets the pause.
    pub healthy_after: Duration,
    /// How many quick failures in a row before giving up on a service.
    pub give_up_after: u32,
    /// How long a service has to stop after TERM before it is killed.
    pub grace: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            poll: Duration::from_millis(100),
            backoff_base: Duration::from_secs(1),
            backoff_max: Duration::from_secs(30),
            healthy_after: Duration::from_secs(60),
            give_up_after: 8,
            grace: Duration::from_secs(5),
        }
    }
}

/// Where a service is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    /// Not started yet (waiting for others).
    Waiting,
    /// Running.
    Running,
    /// Exited; will start again at the given time.
    Pausing,
    /// Exited and will not run again.
    Done,
    /// Kept failing; given up.
    Failed,
}

struct Slot {
    spec: Service,
    child: Option<Child>,
    state: State,
    started: Option<Instant>,
    restart_at: Option<Instant>,
    quick_failures: u32,
    starts: u32,
}

/// Runs a set of services.
pub struct Supervisor {
    slots: Vec<Slot>,
    timing: Timing,
}

impl Supervisor {
    /// A supervisor for services already in start order (see [`order`]).
    pub fn new(services: Vec<Service>, timing: Timing) -> Supervisor {
        let slots = services
            .into_iter()
            .map(|spec| Slot {
                spec,
                child: None,
                state: State::Waiting,
                started: None,
                restart_at: None,
                quick_failures: 0,
                starts: 0,
            })
            .collect();
        Supervisor { slots, timing }
    }

    /// Each service with its state and how many times it has been started.
    pub fn status(&self) -> Vec<(String, State, u32)> {
        self.slots
            .iter()
            .map(|s| (s.spec.name.clone(), s.state.clone(), s.starts))
            .collect()
    }

    fn start(slot: &mut Slot) -> std::io::Result<()> {
        let mut c = Command::new(&slot.spec.exec[0]);
        c.args(&slot.spec.exec[1..]);
        for (k, v) in &slot.spec.env {
            c.env(k, v);
        }
        slot.child = Some(c.spawn()?);
        slot.state = State::Running;
        slot.started = Some(Instant::now());
        slot.starts += 1;
        Ok(())
    }

    /// One look at everything: start what can start, notice what exited. Gives true while any
    /// service might still do something (is running or will be restarted).
    pub fn tick(&mut self, log: &mut dyn FnMut(String)) -> bool {
        let t = self.timing;
        let started: Vec<String> = self
            .slots
            .iter()
            .filter(|s| s.starts > 0)
            .map(|s| s.spec.name.clone())
            .collect();
        for s in &mut self.slots {
            if let Some(child) = &mut s.child {
                match child.try_wait() {
                    Ok(None) => continue,
                    Ok(Some(status)) => {
                        s.child = None;
                        let ran = s.started.map_or(Duration::ZERO, |a| a.elapsed());
                        if ran >= t.healthy_after {
                            s.quick_failures = 0;
                        }
                        let again = match s.spec.restart {
                            Restart::Always => true,
                            Restart::OnFailure => !status.success(),
                            Restart::Never => false,
                        };
                        log(format!("{} exited ({status})", s.spec.name));
                        if !again {
                            s.state = State::Done;
                        } else {
                            s.quick_failures += 1;
                            if s.quick_failures >= t.give_up_after {
                                log(format!("{} keeps failing; giving up", s.spec.name));
                                s.state = State::Failed;
                            } else {
                                let pause = t
                                    .backoff_base
                                    .saturating_mul(1 << (s.quick_failures - 1).min(16))
                                    .min(t.backoff_max);
                                s.restart_at = Some(Instant::now() + pause);
                                s.state = State::Pausing;
                            }
                        }
                    }
                    Err(e) => {
                        log(format!("{}: {e}", s.spec.name));
                        s.child = None;
                        s.state = State::Failed;
                    }
                }
            }
        }
        for i in 0..self.slots.len() {
            let ready = match self.slots[i].state {
                State::Waiting => self.slots[i].spec.after.iter().all(|d| started.contains(d)),
                State::Pausing => self.slots[i].restart_at.is_none_or(|a| Instant::now() >= a),
                _ => false,
            };
            if ready {
                let s = &mut self.slots[i];
                match Self::start(s) {
                    Ok(()) => log(format!("started {}", s.spec.name)),
                    Err(e) => {
                        log(format!("{}: cannot start: {e}", s.spec.name));
                        s.state = State::Failed;
                    }
                }
            }
        }
        self.slots
            .iter()
            .any(|s| matches!(s.state, State::Running | State::Pausing | State::Waiting))
    }

    /// Runs until `stop` is set or nothing is left to run, then stops everything.
    pub fn run(&mut self, stop: &AtomicBool, log: &mut dyn FnMut(String)) {
        while !stop.load(Ordering::Relaxed) && self.tick(log) {
            std::thread::sleep(self.timing.poll);
        }
        self.stop_all(log);
    }

    /// Stops every running service, in reverse start order: TERM, then KILL after the grace time.
    pub fn stop_all(&mut self, log: &mut dyn FnMut(String)) {
        let grace = self.timing.grace;
        for s in self.slots.iter_mut().rev() {
            let Some(mut child) = s.child.take() else {
                continue;
            };
            terminate(&child);
            let end = Instant::now() + grace;
            while Instant::now() < end && matches!(child.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(20));
            }
            if matches!(child.try_wait(), Ok(None)) {
                log(format!("{} did not stop; killing it", s.spec.name));
                let _ = child.kill();
            }
            let _ = child.wait();
            s.state = State::Done;
            log(format!("stopped {}", s.spec.name));
        }
    }
}

#[cfg(target_os = "linux")]
fn terminate(child: &Child) {
    use nix::sys::signal::{kill, Signal};
    use nix::unistd::Pid;
    if let Ok(pid) = i32::try_from(child.id()) {
        let _ = kill(Pid::from_raw(pid), Signal::SIGTERM);
    }
}

#[cfg(not(target_os = "linux"))]
fn terminate(_: &Child) {}

/// A summary line per service, for a status display.
pub fn describe(status: &[(String, State, u32)]) -> BTreeMap<String, String> {
    status
        .iter()
        .map(|(n, s, c)| (n.clone(), format!("{s:?} (started {c}x)")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quick() -> Timing {
        Timing {
            poll: Duration::from_millis(5),
            backoff_base: Duration::from_millis(10),
            backoff_max: Duration::from_millis(40),
            healthy_after: Duration::from_secs(60),
            give_up_after: 3,
            grace: Duration::from_millis(300),
        }
    }

    fn svc(name: &str, text: &str) -> Service {
        Service::parse(name, text).unwrap()
    }

    #[test]
    fn files_are_read_and_misuse_is_named() {
        let s = svc(
            "web",
            "# comment\nexec = /bin/echo hi there\nafter = net\nrestart = always\nenv = A=b # c\n",
        );
        assert_eq!(s.exec, ["/bin/echo", "hi", "there"]);
        assert_eq!(
            (s.after.as_slice(), s.restart, s.env.as_slice()),
            (
                &["net".to_string()][..],
                Restart::Always,
                &[("A".to_string(), "b".to_string())][..]
            )
        );
        for bad in [
            "",
            "exec",
            "exec = x\nrestart = maybe",
            "exec = x\nfoo = 1",
            "exec = x\nenv = nope",
        ] {
            assert!(Service::parse("x", bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn start_order_follows_dependencies() {
        let a = svc("a", "exec = x\nafter = b");
        let b = svc("b", "exec = x\nafter = c");
        let c = svc("c", "exec = x");
        let o: Vec<_> = order(vec![a, b, c])
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(o, ["c", "b", "a"]);
        assert!(order(vec![
            svc("a", "exec = x\nafter = b"),
            svc("b", "exec = x\nafter = a")
        ])
        .unwrap_err()
        .contains("wait for each other"));
        assert!(order(vec![svc("a", "exec = x\nafter = zz")])
            .unwrap_err()
            .contains("zz"));
    }

    fn drive(sup: &mut Supervisor, mut until: impl FnMut(&Supervisor) -> bool) -> Vec<String> {
        let mut log = Vec::new();
        let end = Instant::now() + Duration::from_secs(10);
        while Instant::now() < end && !until(sup) {
            sup.tick(&mut |l| log.push(l));
            std::thread::sleep(Duration::from_millis(5));
        }
        log
    }

    #[test]
    fn a_service_that_keeps_failing_is_restarted_then_given_up_on() {
        let mut sup = Supervisor::new(vec![svc("bad", "exec = /bin/false")], quick());
        let log = drive(&mut sup, |s| s.status()[0].1 == State::Failed);
        assert_eq!(sup.status()[0].2, 3, "{log:?}");
        assert!(log.iter().any(|l| l.contains("giving up")));
    }

    #[test]
    fn restart_policies_are_followed() {
        let mut sup = Supervisor::new(vec![svc("once", "exec = /bin/true")], quick());
        drive(&mut sup, |s| s.status()[0].1 == State::Done);
        assert_eq!(sup.status()[0], ("once".to_string(), State::Done, 1));
        let mut sup = Supervisor::new(
            vec![svc("again", "exec = /bin/true\nrestart = always")],
            quick(),
        );
        drive(&mut sup, |s| s.status()[0].2 >= 2);
        assert!(sup.status()[0].2 >= 2);
        sup.stop_all(&mut |_| {});
    }

    #[test]
    fn dependants_wait_and_everything_stops_cleanly() {
        let services = order(vec![
            svc("b", "exec = /bin/sleep 30\nafter = a"),
            svc("a", "exec = /bin/sleep 30"),
        ])
        .unwrap();
        let mut sup = Supervisor::new(services, quick());
        let log = drive(&mut sup, |s| {
            s.status().iter().all(|x| x.1 == State::Running)
        });
        let started: Vec<_> = log.iter().filter(|l| l.starts_with("started")).collect();
        assert_eq!(started, ["started a", "started b"]);
        let mut stopped = Vec::new();
        sup.stop_all(&mut |l| stopped.push(l));
        assert_eq!(stopped, ["stopped b", "stopped a"]);
        assert!(sup.status().iter().all(|x| x.1 == State::Done));
    }

    #[test]
    fn a_missing_program_fails_without_taking_the_rest_down() {
        let mut sup = Supervisor::new(
            vec![
                svc("ghost", "exec = /no/such/program"),
                svc("ok", "exec = /bin/sleep 30"),
            ],
            quick(),
        );
        let log = drive(&mut sup, |s| {
            s.status()[0].1 == State::Failed && s.status()[1].1 == State::Running
        });
        assert!(log.iter().any(|l| l.contains("cannot start")), "{log:?}");
        sup.stop_all(&mut |_| {});
    }

    #[test]
    fn a_stubborn_service_is_killed_after_the_grace_time() {
        let dir = std::env::temp_dir().join(format!("mouli-init-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("deaf.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\ntrap '' TERM\ntouch {}/ready\nwhile :; do sleep 0.05; done\n",
                dir.display()
            ),
        )
        .unwrap();
        let mut sup = Supervisor::new(
            vec![svc("deaf", &format!("exec = /bin/sh {}", script.display()))],
            quick(),
        );
        drive(&mut sup, |s| s.status()[0].1 == State::Running);
        // Stop only once the script has really started ignoring TERM (a slow machine may need
        // longer than any fixed wait).
        let until = std::time::Instant::now() + Duration::from_secs(20);
        while !dir.join("ready").exists() && std::time::Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        let mut log = Vec::new();
        sup.stop_all(&mut |l| log.push(l));
        assert!(log.iter().any(|l| l.contains("did not stop")), "{log:?}");
        assert_eq!(sup.status()[0].1, State::Done);
        let _ = std::fs::remove_dir_all(dir);
    }
}
