//! Will a model fit this machine, and about how fast will it run?
//!
//! For each `.gguf` file this reads only the header, asks the memory planner (`mouli_llm::plan`)
//! where the layers would go for the given memory, and turns that into a short report with a
//! ceiling on generation speed worked out from the machine's measured memory speed. The speed is
//! a ceiling for planning, not a promise: real kernels reach part of it, and a Mixture-of-Experts
//! model reads only some experts per token, so it runs faster than shown.

use crate::engine::{list_models, DEFAULT_CACHE_TOKENS};
use mouli_llm::gguf::MappedGguf;
use mouli_llm::plan::{measure_ram_bandwidth, plan, Budget, Request, Speed, Verdict};
use mouli_systems::gateway::json::{self, Value};
use std::path::Path;

/// What the planner says about one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The model's name (its file name without `.gguf`).
    pub name: String,
    /// Size of the file, in bytes.
    pub file_bytes: u64,
    /// `resident` (all in memory), `split` (GPU and RAM) or `streamed` (some read from disk).
    pub verdict: &'static str,
    /// Context length the plan keeps, in tokens.
    pub context: usize,
    /// Bytes in system memory, graphics memory and read from disk as needed.
    pub ram_bytes: u64,
    /// Bytes in graphics memory.
    pub gpu_bytes: u64,
    /// Bytes streamed from disk.
    pub disk_bytes: u64,
    /// Ceiling on generation speed, tokens per second.
    pub tokens_per_second: f64,
}

/// What stops a model from running, or fails to read.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    /// The model's name.
    pub name: String,
    /// Why, in a sentence.
    pub reason: String,
}

/// One model's plan, or why there is none.
pub type Outcome = Result<Report, Refusal>;

/// Plans one model file.
pub fn check(
    path: &Path,
    name: &str,
    budget: &Budget,
    speed: &Speed,
    context: Option<usize>,
    slots: usize,
) -> Outcome {
    let refuse = |reason: String| Refusal {
        name: name.to_string(),
        reason,
    };
    let file = MappedGguf::open(path).map_err(|e| refuse(format!("cannot read it: {e}")))?;
    // Without a given context, plan for what the server would keep: its default cache size.
    let request = Request::for_session(file.gguf(), context.unwrap_or(DEFAULT_CACHE_TOKENS));
    let one = plan(file.gguf(), budget, &request).map_err(|e| refuse(e.to_string()))?;
    // Every slot keeps its own cache of the same size, so the others' share is taken from memory
    // before the model is placed.
    let slots = slots.max(1) as u64;
    let extra = one
        .kv_bytes_per_token
        .saturating_mul(one.context as u64)
        .saturating_mul(slots - 1);
    let p = if extra == 0 {
        one
    } else {
        let mut reduced = budget.clone();
        reduced.ram = reduced.ram.saturating_sub(extra);
        plan(file.gguf(), &reduced, &request)
            .map_err(|e| refuse(format!("with {slots} slots: {e}")))?
    };
    Ok(Report {
        name: name.to_string(),
        file_bytes: std::fs::metadata(path).map_or(0, |m| m.len()),
        verdict: match p.verdict {
            Verdict::Resident => "resident",
            Verdict::Split => "split",
            Verdict::Streamed => "streamed",
        },
        context: p.context,
        ram_bytes: p.ram_bytes.saturating_add(extra),
        gpu_bytes: p.gpu_bytes,
        disk_bytes: p.disk_bytes,
        tokens_per_second: p.decode_tokens_per_second(speed),
    })
}

/// Plans every model in a folder, or the one file given.
///
/// # Errors
/// When the folder cannot be read.
pub fn check_all(
    target: &Path,
    budget: &Budget,
    speed: &Speed,
    context: Option<usize>,
    slots: usize,
) -> Result<Vec<Outcome>, String> {
    if target.is_file() {
        let name = target
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        return Ok(vec![check(target, &name, budget, speed, context, slots)]);
    }
    let names = list_models(target).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(names
        .iter()
        .map(|n| {
            check(
                &target.join(format!("{n}.gguf")),
                n,
                budget,
                speed,
                context,
                slots,
            )
        })
        .collect())
}

/// The measured speed of this machine's memory with the usual assumptions.
#[must_use]
pub fn measured_speed() -> Speed {
    Speed {
        ram_gbps: measure_ram_bandwidth(),
        ..Speed::default()
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// The outcomes as a table for a terminal.
#[must_use]
pub fn table(rows: &[Outcome], budget: &Budget, speed: &Speed) -> String {
    let mut s = format!(
        "memory on offer: {:.1} GiB RAM{}; memory speed {:.1} GB/s\n",
        budget.ram as f64 / (1u64 << 30) as f64,
        budget.gpu.map_or(String::new(), |g| format!(
            ", {:.1} GiB GPU",
            g as f64 / (1u64 << 30) as f64
        )),
        speed.ram_gbps
    );
    s.push_str("model                          verdict   context   in RAM   on disk   tokens/s (ceiling)\n");
    for r in rows {
        match r {
            Ok(r) => s.push_str(&format!(
                "{:<30} {:<9} {:>7} {:>7.0}M {:>8.0}M   {:>6.1}\n",
                r.name,
                r.verdict,
                r.context,
                mib(r.ram_bytes),
                mib(r.disk_bytes),
                r.tokens_per_second
            )),
            Err(e) => s.push_str(&format!("{:<30} no        {}\n", e.name, e.reason)),
        }
    }
    s
}

/// The outcomes as the JSON the `/v1/fit` endpoint returns.
#[must_use]
pub fn to_json(rows: &[Outcome], budget: &Budget, speed: &Speed) -> String {
    let data = rows
        .iter()
        .map(|r| match r {
            Ok(r) => json::obj(vec![
                ("id", json::s(&r.name)),
                ("fits", Value::Bool(true)),
                ("verdict", json::s(r.verdict)),
                ("context", Value::Num(r.context as f64)),
                ("file_bytes", Value::Num(r.file_bytes as f64)),
                ("ram_bytes", Value::Num(r.ram_bytes as f64)),
                ("gpu_bytes", Value::Num(r.gpu_bytes as f64)),
                ("disk_bytes", Value::Num(r.disk_bytes as f64)),
                (
                    "tokens_per_second_ceiling",
                    Value::Num((r.tokens_per_second * 10.0).round() / 10.0),
                ),
            ]),
            Err(e) => json::obj(vec![
                ("id", json::s(&e.name)),
                ("fits", Value::Bool(false)),
                ("reason", json::s(&e.reason)),
            ]),
        })
        .collect();
    json::obj(vec![
        ("object", json::s("list")),
        (
            "machine",
            json::obj(vec![
                ("ram_bytes", Value::Num(budget.ram as f64)),
                (
                    "gpu_bytes",
                    budget.gpu.map_or(Value::Null, |g| Value::Num(g as f64)),
                ),
                (
                    "memory_gbps",
                    Value::Num((speed.ram_gbps * 10.0).round() / 10.0),
                ),
            ]),
        ),
        ("data", Value::Arr(data)),
    ])
    .to_json()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mouli_llm::gguf::{GgmlType, GgufWriter, Value as GV};

    /// A tiny two-layer model file, written with the library's own writer.
    fn tiny(dir: &Path, name: &str) {
        let mut w = GgufWriter::new();
        w.add_metadata("general.architecture", GV::String("llama".into()));
        for (k, v) in [
            ("llama.block_count", 2u32),
            ("llama.embedding_length", 32),
            ("llama.attention.head_count", 2),
            ("llama.attention.head_count_kv", 2),
            ("llama.feed_forward_length", 64),
            ("llama.context_length", 1024),
        ] {
            w.add_metadata(k, GV::U32(v));
        }
        let f = |n: &str, dims: &[u64], w: &mut GgufWriter| {
            let count: u64 = dims.iter().product();
            let data: Vec<u8> = (0..count).flat_map(|_| 0.1f32.to_le_bytes()).collect();
            w.add_tensor(n, dims, GgmlType::F32, data).unwrap();
        };
        f("token_embd.weight", &[32, 8], &mut w);
        f("output_norm.weight", &[32], &mut w);
        for l in 0..2 {
            for (n, c, r) in [
                ("attn_q", 32, 32),
                ("attn_k", 32, 32),
                ("attn_v", 32, 32),
                ("attn_output", 32, 32),
                ("ffn_gate", 32, 64),
                ("ffn_up", 32, 64),
                ("ffn_down", 64, 32),
            ] {
                f(&format!("blk.{l}.{n}.weight"), &[c, r], &mut w);
            }
        }
        std::fs::write(dir.join(format!("{name}.gguf")), w.finish().unwrap()).unwrap();
    }

    fn dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mouli-fit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_model_that_fits_is_reported_with_a_speed() {
        let d = dir("fits");
        tiny(&d, "small");
        let budget = Budget::ram_only(1 << 30);
        let rows = check_all(&d, &budget, &Speed::default(), None, 1).unwrap();
        assert_eq!(rows.len(), 1);
        let r = rows[0].as_ref().unwrap();
        assert_eq!((r.name.as_str(), r.verdict), ("small", "resident"));
        assert!(r.tokens_per_second > 0.0 && r.ram_bytes > 0 && r.disk_bytes == 0);
        let j = json::parse(&to_json(&rows, &budget, &Speed::default())).unwrap();
        assert_eq!(
            j.get("data")
                .map(|d| matches!(d, Value::Arr(a) if a.len() == 1)),
            Some(true)
        );
        assert!(table(&rows, &budget, &Speed::default()).contains("small"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_model_that_does_not_fit_says_why_and_a_bad_file_is_refused() {
        let d = dir("nofit");
        tiny(&d, "small");
        std::fs::write(d.join("broken.gguf"), b"not a model").unwrap();
        let rows = check_all(&d, &Budget::ram_only(1000), &Speed::default(), None, 1).unwrap();
        assert_eq!(rows.len(), 2);
        let broken = rows
            .iter()
            .flatten_err()
            .find(|e| e.name == "broken")
            .unwrap();
        assert!(broken.reason.contains("cannot read"));
        let small = rows
            .iter()
            .flatten_err()
            .find(|e| e.name == "small")
            .unwrap();
        assert!(small.reason.contains("needs"), "{}", small.reason);
        let j = to_json(&rows, &Budget::ram_only(1000), &Speed::default());
        assert!(j.contains("\"fits\":false"), "{j}");
        let _ = std::fs::remove_dir_all(&d);
    }

    trait FlattenErr<'a> {
        fn flatten_err(self) -> Box<dyn Iterator<Item = &'a Refusal> + 'a>;
    }
    impl<'a, I: Iterator<Item = &'a Outcome> + 'a> FlattenErr<'a> for I {
        fn flatten_err(self) -> Box<dyn Iterator<Item = &'a Refusal> + 'a> {
            Box::new(self.filter_map(|r| r.as_ref().err()))
        }
    }

    #[test]
    fn a_single_file_can_be_checked_and_a_missing_folder_errors() {
        let d = dir("one");
        tiny(&d, "solo");
        let rows = check_all(
            &d.join("solo.gguf"),
            &Budget::ram_only(1 << 30),
            &Speed::default(),
            Some(512),
            1,
        )
        .unwrap();
        assert_eq!(rows[0].as_ref().unwrap().context, 512);
        assert!(check_all(
            &d.join("nope"),
            &Budget::ram_only(1 << 30),
            &Speed::default(),
            None,
            1
        )
        .is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn every_slot_adds_its_own_cache_and_too_many_slots_are_refused() {
        let d = dir("slots");
        tiny(&d, "m");
        let ram = |slots: usize, ctx: usize| {
            check_all(
                &d,
                &Budget::ram_only(1 << 30),
                &Speed::default(),
                Some(ctx),
                slots,
            )
            .unwrap()[0]
                .as_ref()
                .unwrap()
                .ram_bytes
        };
        // The cache grows with the context, so one slot's cache at 512 tokens is this much:
        let cache_512 = ram(1, 1024) - ram(1, 512);
        assert!(cache_512 > 0);
        assert_eq!(
            ram(4, 512) - ram(1, 512),
            3 * cache_512,
            "three more caches"
        );
        assert_eq!(ram(0, 512), ram(1, 512), "zero slots counts as one");
        // A budget that holds the model with one slot but not with many.
        let one = ram(1, 512);
        let tight = Budget::ram_only(one + mouli_llm::plan::DEFAULT_RESERVE + cache_512 / 2);
        let ok = check_all(&d, &tight, &Speed::default(), Some(512), 1).unwrap();
        assert!(ok[0].is_ok());
        let many = check_all(&d, &tight, &Speed::default(), Some(512), 64).unwrap();
        let why = many[0].as_ref().unwrap_err();
        assert!(why.reason.contains("64 slots"), "{}", why.reason);
        let _ = std::fs::remove_dir_all(&d);
    }
}
