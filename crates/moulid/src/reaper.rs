//! Clearing away finished processes that nobody waits for.
//!
//! PID 1 inherits every process whose parent has gone: a daemon such as `wpa_supplicant -B`, or
//! something a store app left behind. Once finished, such a process stays in the process table
//! until PID 1 waits for it. Waiting for "any child" would also take the exit status of the
//! children that other parts of `moulid` wait for themselves, so only a process that has stayed
//! finished and uncollected for a whole interval is reaped.

use std::collections::HashSet;
use std::path::Path;
use std::time::Duration;

/// How long a finished process is left for whoever started it.
pub const GRACE: Duration = Duration::from_secs(30);

/// The process ids of the finished, uncollected children of `parent`, read from `proc`.
#[must_use]
pub fn zombies(proc: &Path, parent: u32) -> HashSet<i32> {
    let Ok(entries) = std::fs::read_dir(proc) else {
        return HashSet::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let pid: i32 = e.file_name().to_str()?.parse().ok()?;
            let stat = std::fs::read_to_string(e.path().join("stat")).ok()?;
            // `pid (name) state ppid ...`; the name may hold spaces and brackets.
            let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
            let finished = fields.next()? == "Z";
            let ppid: u32 = fields.next()?.parse().ok()?;
            (finished && ppid == parent).then_some(pid)
        })
        .collect()
}

/// Remembers what was finished last time.
#[derive(Debug, Default)]
pub struct Reaper {
    seen: HashSet<i32>,
}

impl Reaper {
    /// Takes the processes finished now and returns those that were also finished the last time:
    /// nobody is going to collect them.
    pub fn round(&mut self, now: HashSet<i32>) -> Vec<i32> {
        let due: Vec<i32> = now.intersection(&self.seen).copied().collect();
        self.seen = now;
        for pid in &due {
            self.seen.remove(pid);
        }
        due
    }
}

/// Reaps abandoned children of this process for as long as it runs. Meant for PID 1.
///
/// # Errors
/// The thread cannot be started.
#[cfg(target_os = "linux")]
pub fn start() -> std::io::Result<()> {
    use nix::sys::wait::{waitpid, WaitPidFlag};
    use nix::unistd::Pid;

    std::thread::Builder::new()
        .name("reaper".into())
        .spawn(|| {
            let mut reaper = Reaper::default();
            loop {
                std::thread::sleep(GRACE);
                for pid in reaper.round(zombies(Path::new("/proc"), std::process::id())) {
                    // It may have been collected since the look; then there is nothing to do.
                    let _ = waitpid(Pid::from_raw(pid), Some(WaitPidFlag::WNOHANG));
                }
            }
        })
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_stays_finished_for_a_whole_interval_is_reaped() {
        let mut r = Reaper::default();
        assert!(r.round(HashSet::from([10, 11])).is_empty());
        // 11 was collected by whoever started it; 12 is new.
        assert_eq!(r.round(HashSet::from([10, 12])), vec![10]);
        assert_eq!(r.round(HashSet::from([12])), vec![12]);
        assert!(r.round(HashSet::new()).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_finished_child_is_found_until_it_is_waited_for() {
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let pid = i32::try_from(child.id()).unwrap();
        let found = || zombies(Path::new("/proc"), std::process::id()).contains(&pid);
        for _ in 0..500 {
            if found() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(found());
        child.wait().unwrap();
        assert!(!found());
    }
}
