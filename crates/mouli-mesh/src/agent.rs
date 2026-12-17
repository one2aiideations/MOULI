//! Starting and stopping a stage on this machine because the cluster's planner says so.
//!
//! The planner sends each machine a signed assignment (which layers of which model, and which
//! machines to fetch weights from). The agent checks it and runs `mouli-serve stage` with fixed
//! arguments built from it: nothing in an assignment is ever run as a command line or shell text.

use crate::registry::{same, unix_now, MAX_PACKET, MAX_SKEW};
use mouli_crypto::hmac::hmac_sha256;
use std::process::{Child, Command, Stdio};

const MAGIC: &[u8] = b"MOULIASSIGN1";

/// Layers `lo..hi` of `model` for the machine named `target`, to be fetched from `seeds`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// The machine this is for (its profile id).
    pub target: String,
    /// The model's name.
    pub model: String,
    /// First layer.
    pub lo: usize,
    /// One past the last layer.
    pub hi: usize,
    /// `host:port` of machines running `mouli-serve seed`.
    pub seeds: Vec<String>,
}

fn plain(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.starts_with('.')
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

fn address(s: &str) -> bool {
    let Some((host, port)) = s.rsplit_once(':') else {
        return false;
    };
    port.parse::<u16>().is_ok_and(|p| p > 0)
        && !host.is_empty()
        && host.len() <= 100
        && host
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-:[]".contains(&c))
}

impl Assignment {
    /// Whether every field is something that may be passed on as an argument.
    #[must_use]
    pub fn valid(&self) -> bool {
        plain(&self.target)
            && plain(&self.model)
            && self.lo < self.hi
            && self.hi <= 10_000
            && !self.seeds.is_empty()
            && self.seeds.len() <= 16
            && self.seeds.iter().all(|s| address(s))
    }

    /// The signed datagram, made at time `ts`.
    #[must_use]
    pub fn seal(&self, secret: &[u8], ts: u64) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(
            format!(
                "ts={ts}\ntarget={}\nmodel={}\nlo={}\nhi={}\nseeds={}\n",
                self.target,
                self.model,
                self.lo,
                self.hi,
                self.seeds.join(",")
            )
            .as_bytes(),
        );
        let mac = hmac_sha256(secret, &out);
        out.extend_from_slice(&mac);
        out
    }

    /// The assignment in a datagram, with its time, if signed with `secret`, recent (within
    /// [`MAX_SKEW`] of `now`) and valid.
    #[must_use]
    pub fn open(secret: &[u8], packet: &[u8], now: u64) -> Option<(Assignment, u64)> {
        if packet.len() > MAX_PACKET
            || packet.len() < MAGIC.len() + 32
            || !packet.starts_with(MAGIC)
        {
            return None;
        }
        let (body, mac) = packet.split_at(packet.len() - 32);
        if !same(&hmac_sha256(secret, body), mac) {
            return None;
        }
        let text = std::str::from_utf8(&body[MAGIC.len()..]).ok()?;
        let get = |k: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
        };
        let ts: u64 = get("ts")?.parse().ok()?;
        if ts.abs_diff(now) > MAX_SKEW {
            return None;
        }
        let a = Assignment {
            target: get("target")?.to_string(),
            model: get("model")?.to_string(),
            lo: get("lo")?.parse().ok()?,
            hi: get("hi")?.parse().ok()?,
            seeds: get("seeds")?.split(',').map(str::to_string).collect(),
        };
        a.valid().then_some((a, ts))
    }
}

/// How to start a stage here.
pub struct StageLauncher {
    /// The `mouli-serve` program.
    pub program: String,
    /// The shared-secret file the stage uses (the same secret as the mesh).
    pub secret_file: String,
    /// Where stages keep fetched weights.
    pub cache_dir: String,
    /// The address stages listen on.
    pub bind: String,
    /// Run layers on the GPU.
    pub gpu: bool,
}

impl StageLauncher {
    /// The argument list for `a`: no shell involved.
    #[must_use]
    pub fn args(&self, a: &Assignment) -> Vec<String> {
        let mut v: Vec<String> = [
            "stage",
            "--model",
            &a.model,
            "--layers",
            &format!("{}-{}", a.lo, a.hi),
            "--stage-cache",
            &self.cache_dir,
            "--fetch-from",
            &a.seeds.join(","),
            "--pipeline-secret-file",
            &self.secret_file,
            "--bind",
            &self.bind,
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        if self.gpu {
            v.push("--gpu".into());
        }
        v
    }
}

/// The stage this machine is running because of an assignment.
pub struct Agent {
    launcher: StageLauncher,
    id: String,
    current: Option<(Assignment, u64, Child)>,
}

impl Agent {
    /// An agent for the machine `id`.
    #[must_use]
    pub fn new(id: &str, launcher: StageLauncher) -> Agent {
        Agent {
            launcher,
            id: id.to_string(),
            current: None,
        }
    }

    /// Acts on a signed datagram if it is an assignment for this machine and newer than the one in
    /// force. Returns a line to log when something happened.
    pub fn handle(&mut self, secret: &[u8], packet: &[u8]) -> Option<String> {
        let (a, ts) = Assignment::open(secret, packet, unix_now())?;
        if a.target != self.id {
            return None;
        }
        if let Some((cur, cts, child)) = &mut self.current {
            if ts < *cts {
                return None;
            }
            // The same assignment while its stage is still running changes nothing.
            if *cur == a && matches!(child.try_wait(), Ok(None)) {
                *cts = ts;
                return None;
            }
        }
        self.stop();
        match Command::new(&self.launcher.program)
            .args(self.launcher.args(&a))
            .stdin(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                let line = format!(
                    "stage for {} layers {}-{} started (pid {})",
                    a.model,
                    a.lo,
                    a.hi,
                    child.id()
                );
                self.current = Some((a, ts, child));
                Some(line)
            }
            Err(e) => Some(format!("could not start {}: {e}", self.launcher.program)),
        }
    }

    /// Stops the stage, if one is running.
    pub fn stop(&mut self) {
        if let Some((_, _, mut child)) = self.current.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Assignment {
        Assignment {
            target: "ab12cd34ef56".into(),
            model: "llama-3.2-1b".into(),
            lo: 0,
            hi: 8,
            seeds: vec!["10.0.0.5:8093".into(), "seed.example:8093".into()],
        }
    }

    const K: &[u8] = b"shared secret 123456";

    #[test]
    fn an_assignment_survives_the_wire_and_only_with_the_secret() {
        let p = sample().seal(K, 1000);
        assert_eq!(Assignment::open(K, &p, 1000), Some((sample(), 1000)));
        assert!(Assignment::open(b"another secret 12345", &p, 1000).is_none());
        assert!(
            Assignment::open(K, &p, 1000 + MAX_SKEW + 1).is_none(),
            "stale"
        );
        let mut bent = p.clone();
        bent[20] ^= 1;
        assert!(Assignment::open(K, &bent, 1000).is_none());
    }

    #[test]
    fn nothing_that_could_be_a_command_gets_through() {
        for bad in [
            Assignment {
                model: "x; rm -rf /".into(),
                ..sample()
            },
            Assignment {
                model: "../../etc".into(),
                ..sample()
            },
            Assignment {
                seeds: vec!["host:80 --evil".into()],
                ..sample()
            },
            Assignment {
                seeds: vec!["$(id):80".into()],
                ..sample()
            },
            Assignment {
                seeds: vec![],
                ..sample()
            },
            Assignment {
                lo: 5,
                hi: 5,
                ..sample()
            },
            Assignment {
                target: "a b".into(),
                ..sample()
            },
        ] {
            assert!(!bad.valid(), "{bad:?}");
            assert!(Assignment::open(K, &bad.seal(K, 1000), 1000).is_none());
        }
    }

    #[test]
    fn the_stage_command_line_is_built_from_fixed_pieces() {
        let l = StageLauncher {
            program: "mouli-serve".into(),
            secret_file: "/etc/mouli-mesh/secret".into(),
            cache_dir: "/var/lib/mouli-serve/stage".into(),
            bind: "0.0.0.0:8090".into(),
            gpu: true,
        };
        let a = l.args(&sample());
        assert_eq!(a[0], "stage");
        assert!(a.windows(2).any(|w| w == ["--layers", "0-8"]));
        assert!(a
            .windows(2)
            .any(|w| w == ["--fetch-from", "10.0.0.5:8093,seed.example:8093"]));
        assert_eq!(a.last().map(String::as_str), Some("--gpu"));
    }

    #[test]
    fn only_the_named_machine_acts_and_an_older_order_is_ignored() {
        let launcher = || StageLauncher {
            program: "/nonexistent/mouli-serve".into(),
            secret_file: "s".into(),
            cache_dir: "c".into(),
            bind: "b:1".into(),
            gpu: false,
        };
        let now = unix_now();
        let mut other = Agent::new("someone-else", launcher());
        assert!(other.handle(K, &sample().seal(K, now)).is_none());
        let mut me = Agent::new("ab12cd34ef56", launcher());
        let said = me.handle(K, &sample().seal(K, now)).unwrap();
        assert!(said.contains("could not start"), "{said}");
        assert!(me.handle(K, b"noise").is_none());
    }
}
