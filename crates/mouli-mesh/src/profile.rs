//! What this machine has and how fast it is: memory, GPUs, measured memory bandwidth and
//! floating-point speed. Announced to the other machines as signed text.

use mouli_crypto::hmac::hmac_sha256;
use std::time::Instant;

/// One graphics device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProfile {
    /// `nvidia`, `amd`, `intel` or a raw PCI vendor number.
    pub vendor: String,
    /// The card's name when it can be found out.
    pub name: String,
    /// Dedicated memory in MB; 0 for a device that shares system memory.
    pub vram_mb: u64,
}

/// One machine.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// A name derived from the machine id (a hash: the id itself is never sent).
    pub id: String,
    /// Hardware threads.
    pub threads: usize,
    /// RAM, MB.
    pub ram_mb: u64,
    /// RAM available to programs now, MB.
    pub ram_free_mb: u64,
    /// Graphics devices.
    pub gpus: Vec<GpuProfile>,
    /// Memory read speed in GB/s (0 if not measured).
    pub mem_gbps: f64,
    /// How fast the GPU reads its own memory in GB/s (0 if not measured: needs the `gpu` feature).
    pub gpu_gbps: f64,
    /// Rough single-precision GFLOPS from plain Rust loops (0 if not measured).
    pub gflops: f64,
    /// The TCP port a `mouli-serve stage` on this machine listens on (0 if none is announced).
    pub stage_port: u16,
}

fn kv(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.trim_start_matches(':').trim();
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn vendor_name(v: &str) -> String {
    match v.trim() {
        "0x10de" => "nvidia".into(),
        "0x1002" => "amd".into(),
        "0x8086" => "intel".into(),
        other => other.to_string(),
    }
}

/// Graphics devices from sysfs, and `nvidia-smi` for NVIDIA cards when it is installed.
fn gpus() -> Vec<GpuProfile> {
    let mut out = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
        let mut cards: Vec<_> = dir
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit())
            })
            .collect();
        cards.sort_by_key(|e| e.file_name());
        for c in cards {
            let d = c.path().join("device");
            let Ok(v) = std::fs::read_to_string(d.join("vendor")) else {
                continue;
            };
            let vram = std::fs::read_to_string(d.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map_or(0, |b| b / (1 << 20));
            let driver = std::fs::read_to_string(d.join("uevent"))
                .ok()
                .and_then(|u| {
                    u.lines()
                        .find_map(|l| l.strip_prefix("DRIVER=").map(str::to_string))
                })
                .unwrap_or_default();
            out.push(GpuProfile {
                vendor: vendor_name(&v),
                name: driver,
                vram_mb: vram,
            });
        }
    }
    // NVIDIA's driver does not publish memory in sysfs; its tool does.
    if let Ok(o) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if o.status.success() {
            let mut cards = String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| {
                    let (name, mb) = l.rsplit_once(',')?;
                    Some((name.trim().to_string(), mb.trim().parse::<u64>().ok()?))
                })
                .collect::<Vec<_>>()
                .into_iter();
            for g in out.iter_mut().filter(|g| g.vendor == "nvidia") {
                if let Some((name, mb)) = cards.next() {
                    g.name = name;
                    g.vram_mb = mb;
                }
            }
        }
    }
    out
}

impl Profile {
    /// Reads this machine's description (fast; no measurements).
    #[must_use]
    pub fn read() -> Profile {
        let mem = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let machine = std::fs::read_to_string("/etc/machine-id")
            .or_else(|_| std::fs::read_to_string("/var/lib/dbus/machine-id"))
            .unwrap_or_default();
        let tag = hmac_sha256(b"mouli-mesh-id", machine.trim().as_bytes());
        Profile {
            id: tag[..6].iter().map(|b| format!("{b:02x}")).collect(),
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            ram_mb: kv(&mem, "MemTotal").unwrap_or(0) / 1024,
            ram_free_mb: kv(&mem, "MemAvailable").unwrap_or(0) / 1024,
            gpus: gpus(),
            mem_gbps: 0.0,
            gflops: 0.0,
            gpu_gbps: 0.0,
            stage_port: 0,
        }
    }

    /// Measures memory read speed and floating-point speed (about two seconds).
    pub fn bench(&mut self) {
        self.mem_gbps = memory_gbps(self.threads);
        self.gflops = float_gflops(self.threads);
        #[cfg(feature = "gpu")]
        if !self.gpus.is_empty() {
            self.gpu_gbps = mouli_gpu::Gpu::new()
                .ok()
                .and_then(|g| g.bandwidth_gbps())
                .unwrap_or(0.0);
        }
    }

    /// Memory (MB) a stage here can use for weights: a discrete GPU's, or free RAM less a margin.
    #[must_use]
    pub fn usable_mb(&self) -> u64 {
        let vram: u64 = self.gpus.iter().map(|g| g.vram_mb).sum();
        if vram > 0 {
            vram * 9 / 10
        } else {
            self.ram_free_mb * 8 / 10
        }
    }

    /// The speed a planner should weigh this machine by: measured memory bandwidth (generating a
    /// token reads every weight once; the GPU's when it has been measured, since the stage then
    /// runs there), or one GB/s per thread when nothing was measured.
    #[must_use]
    pub fn speed(&self) -> f64 {
        if self.gpu_gbps > 0.0 {
            self.gpu_gbps
        } else if self.mem_gbps > 0.0 {
            self.mem_gbps
        } else {
            self.threads as f64
        }
    }

    /// The announcement text: one `key=value` per line.
    #[must_use]
    pub fn encode(&self) -> String {
        let mut s = format!(
            "id={}\nthreads={}\nram={}\nfree={}\nbw={:.2}\ngbw={:.2}\nflops={:.1}\nport={}\n",
            self.id,
            self.threads,
            self.ram_mb,
            self.ram_free_mb,
            self.mem_gbps,
            self.gpu_gbps,
            self.gflops,
            self.stage_port
        );
        for g in &self.gpus {
            let name: String = g
                .name
                .chars()
                .filter(|c| !c.is_control() && *c != '|')
                .take(40)
                .collect();
            s.push_str(&format!("gpu={}|{}|{}\n", g.vendor, name, g.vram_mb));
        }
        s
    }

    /// Reads an announcement; `None` when a field is missing or malformed.
    #[must_use]
    pub fn decode(text: &str) -> Option<Profile> {
        let get = |k: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
        };
        let id = get("id")?;
        if id.is_empty() || id.len() > 32 || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
            return None;
        }
        let mut gpus = Vec::new();
        for l in text.lines().filter_map(|l| l.strip_prefix("gpu=")).take(16) {
            let mut p = l.splitn(3, '|');
            gpus.push(GpuProfile {
                vendor: p.next()?.to_string(),
                name: p.next()?.to_string(),
                vram_mb: p.next()?.parse().ok()?,
            });
        }
        Some(Profile {
            id: id.to_string(),
            threads: get("threads")?.parse().ok()?,
            ram_mb: get("ram")?.parse().ok()?,
            ram_free_mb: get("free")?.parse().ok()?,
            gpus,
            mem_gbps: get("bw")?.parse().ok()?,
            gpu_gbps: get("gbw")?.parse().ok()?,
            gflops: get("flops")?.parse().ok()?,
            stage_port: get("port")?.parse().ok()?,
        })
    }
}

/// Reads a block of memory far bigger than any cache from every thread, and reports GB/s.
fn memory_gbps(threads: usize) -> f64 {
    let per = (32usize << 20) / 8;
    let mut best = 0.0f64;
    let data: Vec<Vec<u64>> = (0..threads).map(|t| vec![t as u64 + 1; per]).collect();
    for _ in 0..3 {
        let t = Instant::now();
        let sum: u64 = std::thread::scope(|s| {
            let hs: Vec<_> = data
                .iter()
                .map(|d| s.spawn(move || d.iter().fold(0u64, |a, &v| a.wrapping_add(v))))
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or(0))
                .fold(0, u64::wrapping_add)
        });
        let secs = t.elapsed().as_secs_f64().max(1e-9);
        std::hint::black_box(sum);
        best = best.max((threads * per * 8) as f64 / secs / 1e9);
    }
    best
}

/// Independent multiply-adds on every thread, as GFLOPS.
fn float_gflops(threads: usize) -> f64 {
    const ITER: usize = 20_000_000;
    let t = Instant::now();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                s.spawn(move || {
                    let mut a = [1.0f32 + k as f32 * 1e-3; 16];
                    for i in 0..ITER {
                        let m = 1.0 + (i & 1) as f32 * 1e-7;
                        for v in a.iter_mut() {
                            *v = *v * m + 1e-9;
                        }
                    }
                    a.iter().sum::<f32>()
                })
            })
            .collect();
        for h in hs {
            std::hint::black_box(h.join().unwrap_or(0.0));
        }
    });
    let secs = t.elapsed().as_secs_f64().max(1e-9);
    (threads * ITER * 16 * 2) as f64 / secs / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Profile {
        Profile {
            id: "ab12cd34ef56".into(),
            threads: 8,
            ram_mb: 16000,
            ram_free_mb: 9000,
            gpus: vec![GpuProfile {
                vendor: "nvidia".into(),
                name: "Example GPU 24GB".into(),
                vram_mb: 24000,
            }],
            mem_gbps: 38.5,
            gpu_gbps: 400.0,
            gflops: 210.0,
            stage_port: 8090,
        }
    }

    #[test]
    fn an_announcement_reads_back_as_it_was_written() {
        let p = sample();
        let back = Profile::decode(&p.encode()).unwrap();
        assert_eq!(back.id, p.id);
        assert_eq!(back.gpus, p.gpus);
        assert_eq!(
            (back.threads, back.ram_mb, back.stage_port),
            (8, 16000, 8090)
        );
        assert!((back.mem_gbps - 38.5).abs() < 0.01);
    }

    #[test]
    fn a_damaged_announcement_is_refused() {
        assert!(Profile::decode("").is_none());
        assert!(Profile::decode("id=../etc\nthreads=1\n").is_none());
        let text = sample().encode().replace("threads=8", "threads=many");
        assert!(Profile::decode(&text).is_none());
    }

    #[test]
    fn a_gpus_memory_is_what_a_stage_can_use() {
        let mut p = sample();
        assert_eq!(p.usable_mb(), 21600);
        p.gpus.clear();
        assert_eq!(p.usable_mb(), 7200);
        assert_eq!(
            p.speed(),
            400.0,
            "a measured GPU speed is what a GPU stage runs at"
        );
        p.gpu_gbps = 0.0;
        assert_eq!(p.speed(), 38.5);
        p.mem_gbps = 0.0;
        assert_eq!(p.speed(), 8.0);
    }

    #[test]
    fn this_machine_can_be_read_and_measured() {
        let mut p = Profile::read();
        assert!(p.threads >= 1 && p.ram_mb > 0 && !p.id.is_empty());
        p.bench();
        assert!(p.mem_gbps > 0.1 && p.gflops > 0.1, "{p:?}");
    }
}
