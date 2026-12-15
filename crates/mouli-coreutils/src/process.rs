//! Commands that talk to the system: kill, df, sync, mount, umount. The system calls come
//! through the `nix` crate's safe wrappers.

use crate::{code, Applet, Io, Opts};
use nix::sys::signal::{self, Signal};
use nix::unistd::Pid;

pub(crate) const TABLE: [(&str, Applet); 5] = [
    ("kill", kill),
    ("df", df),
    ("sync", sync),
    ("mount", mount),
    ("umount", umount),
];

fn signal_named(s: &str) -> Option<Signal> {
    if let Ok(n) = s.parse::<i32>() {
        return Signal::try_from(n).ok();
    }
    let up = s.to_ascii_uppercase();
    let full = if up.starts_with("SIG") {
        up
    } else {
        format!("SIG{up}")
    };
    full.parse().ok()
}

/// `kill [-s SIGNAL | -SIGNAL] PID...` (TERM by default); `kill -l` lists the names.
fn kill(args: &[String], io: &mut Io) -> i32 {
    let mut sig = Signal::SIGTERM;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-l" {
            let names: Vec<&str> = Signal::iterator().map(|s| &s.as_str()[3..]).collect();
            let _ = writeln!(io.out, "{}", names.join(" "));
            return 0;
        }
        if a == "-s" || a == "-n" {
            let Some(name) = args.get(i + 1) else {
                let _ = writeln!(io.err, "kill: {a} needs a signal");
                return 2;
            };
            match signal_named(name) {
                Some(s) => sig = s,
                None => {
                    let _ = writeln!(io.err, "kill: {name}: unknown signal");
                    return 2;
                }
            }
            i += 2;
            continue;
        }
        if a == "--" {
            i += 1;
            break;
        }
        if let Some(name) = a.strip_prefix('-').filter(|n| !n.is_empty()) {
            match signal_named(name) {
                Some(s) => sig = s,
                None => {
                    let _ = writeln!(io.err, "kill: {name}: unknown signal");
                    return 2;
                }
            }
            i += 1;
            continue;
        }
        break;
    }
    let pids = &args[i..];
    if pids.is_empty() {
        let _ = writeln!(io.err, "kill: usage: kill [-s SIGNAL] PID...");
        return 2;
    }
    let mut ok = true;
    for p in pids {
        let Ok(n) = p.parse::<i32>() else {
            let _ = writeln!(io.err, "kill: {p}: not a process id");
            ok = false;
            continue;
        };
        if let Err(e) = signal::kill(Pid::from_raw(n), sig) {
            let _ = writeln!(io.err, "kill: {p}: {e}");
            ok = false;
        }
    }
    code(ok)
}

fn octal_unescape(s: &str) -> String {
    // /proc/mounts writes a space as \040.
    s.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

/// (device, mount point, file system type, options) for each line of /proc/mounts.
fn mounts() -> Vec<(String, String, String, String)> {
    std::fs::read_to_string("/proc/mounts")
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let mut f = l.split(' ');
            Some((
                octal_unescape(f.next()?),
                octal_unescape(f.next()?),
                f.next()?.to_string(),
                f.next()?.to_string(),
            ))
        })
        .collect()
}

fn human(bytes: u64) -> String {
    let units = ["B", "K", "M", "G", "T", "P"];
    let (mut v, mut u) = (bytes as f64, 0);
    while v >= 1024.0 && u + 1 < units.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 || v >= 10.0 {
        format!("{:.0}{}", v.ceil(), units[u])
    } else {
        format!("{:.1}{}", (v * 10.0).ceil() / 10.0, units[u])
    }
}

// The statvfs fields are u64 on 64-bit systems and u32 on 32-bit ones.
#[allow(clippy::useless_conversion)]
/// `df [-h] [-a] [PATH...]`: size, use and room of the file systems (of those holding the paths).
fn df(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "df: {e}");
            return 2;
        }
    };
    let (human_sizes, all) = (o.has('h'), o.has('a'));
    let table = mounts();
    let mut wanted: Vec<(String, String)> = Vec::new(); // (device, mount point)
    if o.operands.is_empty() {
        wanted = table.iter().map(|m| (m.0.clone(), m.1.clone())).collect();
    } else {
        for p in &o.operands {
            let Ok(real) = std::fs::canonicalize(p) else {
                let _ = writeln!(io.err, "df: {p}: no such file or directory");
                return 1;
            };
            let real = real.to_string_lossy().into_owned();
            // The longest mount point that contains the path (the last one wins a tie).
            let best = table
                .iter()
                .filter(|m| {
                    real == m.1 || real.starts_with(&format!("{}/", m.1.trim_end_matches('/')))
                })
                .max_by_key(|m| m.1.len());
            match best {
                Some(m) => wanted.push((m.0.clone(), m.1.clone())),
                None => wanted.push(("-".into(), real)),
            }
        }
    }
    let head = if human_sizes { "Size" } else { "1K-blocks" };
    let _ = writeln!(
        io.out,
        "{:<20} {:>10} {:>10} {:>10} {:>5} Mounted on",
        "Filesystem", head, "Used", "Available", "Use%"
    );
    let mut shown = std::collections::HashSet::new();
    for (dev, at) in wanted {
        let Ok(st) = nix::sys::statvfs::statvfs(at.as_str()) else {
            continue;
        };
        let frag = u64::from(st.fragment_size());
        let (total, free, avail) = (
            u64::from(st.blocks()) * frag,
            u64::from(st.blocks_free()) * frag,
            u64::from(st.blocks_available()) * frag,
        );
        if total == 0 && !all {
            continue;
        }
        if !shown.insert(at.clone()) {
            continue;
        }
        let used = total.saturating_sub(free);
        let pct = if used + avail == 0 {
            "-".to_string()
        } else {
            format!("{}%", (used * 100).div_ceil(used + avail))
        };
        let cell = |b: u64| {
            if human_sizes {
                human(b)
            } else {
                (b / 1024).to_string()
            }
        };
        let _ = writeln!(
            io.out,
            "{dev:<20} {:>10} {:>10} {:>10} {pct:>5} {at}",
            cell(total),
            cell(used),
            cell(avail)
        );
    }
    0
}

/// Asks the system to write cached data to disk.
fn sync(_: &[String], _: &mut Io) -> i32 {
    nix::unistd::sync();
    0
}

/// With no arguments: the mounted file systems. `mount [-t TYPE] [-o OPTIONS] DEVICE DIR` mounts
/// one (it needs the right to; the system says no otherwise).
fn mount(args: &[String], io: &mut Io) -> i32 {
    use nix::mount::{mount as sys_mount, MsFlags};
    let o = match Opts::parse(args, "to") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "mount: {e}");
            return 2;
        }
    };
    if o.operands.is_empty() {
        for (dev, at, ty, opts) in mounts() {
            let _ = writeln!(io.out, "{dev} on {at} type {ty} ({opts})");
        }
        return 0;
    }
    let [dev, dir] = o.operands.as_slice() else {
        let _ = writeln!(
            io.err,
            "mount: usage: mount [-t TYPE] [-o OPTIONS] DEVICE DIR"
        );
        return 2;
    };
    let mut flags = MsFlags::empty();
    let mut data: Vec<&str> = Vec::new();
    for opt in o
        .value('o')
        .unwrap_or("")
        .split(',')
        .filter(|s| !s.is_empty())
    {
        match opt {
            "ro" => flags |= MsFlags::MS_RDONLY,
            "rw" => {}
            "nosuid" => flags |= MsFlags::MS_NOSUID,
            "nodev" => flags |= MsFlags::MS_NODEV,
            "noexec" => flags |= MsFlags::MS_NOEXEC,
            "remount" => flags |= MsFlags::MS_REMOUNT,
            "bind" => flags |= MsFlags::MS_BIND,
            other => data.push(other),
        }
    }
    let data = data.join(",");
    let r = sys_mount(
        Some(dev.as_str()),
        dir.as_str(),
        o.value('t'),
        flags,
        if data.is_empty() {
            None
        } else {
            Some(data.as_str())
        },
    );
    match r {
        Ok(()) => 0,
        Err(e) => {
            let _ = writeln!(io.err, "mount: {dir}: {e}");
            1
        }
    }
}

fn umount(args: &[String], io: &mut Io) -> i32 {
    if args.is_empty() {
        let _ = writeln!(io.err, "umount: usage: umount DIR...");
        return 2;
    }
    let mut ok = true;
    for d in args {
        if let Err(e) = nix::mount::umount(d.as_str()) {
            let _ = writeln!(io.err, "umount: {d}: {e}");
            ok = false;
        }
    }
    code(ok)
}

#[cfg(test)]
mod tests {
    use crate::testkit::sh;

    #[test]
    fn kill_ends_a_process_and_reports_bad_input() {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        assert_eq!(sh(&format!("kill {pid}"), "").0, 0);
        let st = child.wait().unwrap();
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(st.signal(), Some(15));
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        assert_eq!(sh(&format!("kill -s KILL {}", child.id()), "").0, 0);
        assert_eq!(child.wait().unwrap().signal(), Some(9));
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        assert_eq!(sh(&format!("kill -HUP {}", child.id()), "").0, 0);
        assert_eq!(child.wait().unwrap().signal(), Some(1));
        assert_eq!(sh("kill -s NOPE 1", "").0, 2);
        assert_eq!(sh("kill", "").0, 2);
        assert_eq!(sh("kill abc", "").0, 1);
        assert_eq!(sh("kill 999999999", "").0, 1);
        let list = sh("kill -l", "").1;
        assert!(list.contains("TERM") && list.contains("KILL") && list.contains("HUP"));
    }

    #[test]
    fn df_and_mount_describe_the_system() {
        let (code, out, _) = sh("df /", "");
        assert_eq!(code, 0);
        let mut lines = out.lines();
        assert!(lines.next().unwrap().starts_with("Filesystem"));
        let row = lines.next().expect("a row for /");
        assert!(row.trim_end().ends_with('/'), "{row}");
        let nums: Vec<u64> = row
            .split_whitespace()
            .filter_map(|w| w.parse().ok())
            .collect();
        assert!(nums.len() >= 3 && nums[0] > 0, "{row}");
        assert_eq!(sh("df -h /", "").0, 0);
        assert_eq!(sh("df /no/such/place", "").0, 1);
        let m = sh("mount", "").1;
        assert!(m.lines().any(|l| l.contains(" on / type ")), "{m}");
        assert_eq!(sh("mount a b c", "").0, 2);
        assert_eq!(sh("umount", "").0, 2);
        assert_eq!(sh("sync", "").0, 0);
    }

    #[test]
    fn sizes_print_the_way_people_read_them() {
        assert_eq!(super::human(0), "0B");
        assert_eq!(super::human(1023), "1023B");
        assert_eq!(super::human(1024), "1.0K");
        assert_eq!(super::human(1536), "1.5K");
        assert_eq!(super::human(10 * 1024 * 1024), "10M");
    }
}
