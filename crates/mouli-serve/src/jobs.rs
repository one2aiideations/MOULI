//! Scheduled agent jobs.
//!
//! A person gives the agent a sentence and a schedule ("every hour", "daily at 09:00", "once
//! at"). When a job is due the server runs it as that person: a fresh session for the same
//! tenant, user and role, so the same permissions, approvals and audit apply as if they had typed
//! it. A job can never do more than its owner can; anything consequential waits for a different
//! person to approve it, and the job's result says so.
//!
//! The timing is `mouli_agentic::jobs::Scheduler`. This module adds what a server needs around
//! it: owners, limits, the last result, and a text form for the state directory.

use mouli_agentic::jobs::schedule::Schedule;
use mouli_agentic::jobs::scheduler::Scheduler;
use mouli_interface::persist::{esc, unesc};
use std::collections::BTreeMap;

/// Shortest allowed gap between two runs of a repeating job, in seconds.
pub const MIN_PERIOD: u64 = 60;
/// Most jobs one person may have.
pub const MAX_PER_USER: usize = 10;
/// Most jobs the server holds.
pub const MAX_TOTAL: usize = 1000;
/// Longest instruction, in bytes.
pub const MAX_TEXT: usize = 2048;
/// Longest kept result, in bytes.
pub const MAX_RESULT: usize = 4096;
/// Consecutive failures after which a job pauses itself.
pub const MAX_FAILURES: u32 = 5;

/// A job and what happened last time it ran.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// The job's number (never reused).
    pub id: u64,
    /// Whose job it is.
    pub tenant: String,
    /// Whose job it is.
    pub user: String,
    /// The role it runs with.
    pub role: String,
    /// What the agent is asked to do.
    pub text: String,
    /// When it runs.
    pub schedule: Schedule,
    /// When it last ran (Unix seconds).
    pub last_run: Option<u64>,
    /// `ok`, `failed`, `waiting for approval` or empty before the first run.
    pub status: String,
    /// The agent's answer, or why it failed (cut to [`MAX_RESULT`]).
    pub result: String,
    /// How many failures in a row.
    pub failures: u32,
    /// Paused by the owner or by repeated failure.
    pub paused: bool,
}

/// What to run now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Due {
    /// The job.
    pub id: u64,
    /// Whose job it is.
    pub tenant: String,
    /// Whose job it is.
    pub user: String,
    /// The role it runs with.
    pub role: String,
    /// What to ask the agent.
    pub text: String,
}

/// The job table.
pub struct Jobs {
    sched: Scheduler,
    table: BTreeMap<u64, Record>,
    next_id: u64,
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs::new()
    }
}

fn cut(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn owner_key(tenant: &str, user: &str) -> String {
    format!("{tenant}/{user}")
}

impl Jobs {
    /// An empty table.
    #[must_use]
    pub fn new() -> Jobs {
        let mut sched = Scheduler::new(MAX_TOTAL);
        sched.max_failures = MAX_FAILURES;
        Jobs {
            sched,
            table: BTreeMap::new(),
            next_id: 1,
        }
    }

    /// Adds a job for `tenant`/`user`.
    ///
    /// # Errors
    /// A message when the instruction is empty or too long, the schedule is invalid or repeats
    /// faster than [`MIN_PERIOD`], or a limit is reached.
    pub fn add(
        &mut self,
        (tenant, user, role): (&str, &str, &str),
        text: &str,
        schedule: Schedule,
        now: u64,
    ) -> Result<u64, String> {
        if text.trim().is_empty() {
            return Err("text is required".into());
        }
        if text.len() > MAX_TEXT {
            return Err(format!("text is longer than {MAX_TEXT} bytes"));
        }
        if let Schedule::Every { period, .. } = schedule {
            if period < MIN_PERIOD {
                return Err(format!(
                    "a job may not repeat faster than every {MIN_PERIOD} seconds"
                ));
            }
        }
        if self
            .table
            .values()
            .filter(|r| r.tenant == tenant && r.user == user)
            .count()
            >= MAX_PER_USER
        {
            return Err(format!("at most {MAX_PER_USER} jobs per person"));
        }
        let id = self.next_id;
        self.sched
            .add(&owner_key(tenant, user), &id.to_string(), schedule, now)
            .map_err(|e| format!("job refused: {e}"))?;
        self.next_id += 1;
        self.table.insert(
            id,
            Record {
                id,
                tenant: tenant.into(),
                user: user.into(),
                role: role.into(),
                text: text.into(),
                schedule,
                last_run: None,
                status: String::new(),
                result: String::new(),
                failures: 0,
                paused: false,
            },
        );
        Ok(id)
    }

    /// Removes a job that belongs to `tenant`/`user`; false when there is none.
    pub fn remove(&mut self, id: u64, tenant: &str, user: &str) -> bool {
        match self.table.get(&id) {
            Some(r) if r.tenant == tenant && r.user == user => {
                self.table.remove(&id);
                let _ = self.sched.remove(id);
                true
            }
            _ => false,
        }
    }

    /// The jobs of one person, oldest first.
    #[must_use]
    pub fn list(&self, tenant: &str, user: &str) -> Vec<&Record> {
        self.table
            .values()
            .filter(|r| r.tenant == tenant && r.user == user)
            .collect()
    }

    /// When the next job is due, if any.
    #[must_use]
    pub fn next_wake(&self) -> Option<u64> {
        self.sched.next_wake()
    }

    /// Takes the next job that is due at `now`.
    pub fn take_due(&mut self, now: u64) -> Option<Due> {
        loop {
            let job = self.sched.pop_due(now)?;
            let Ok(id) = job.action.parse::<u64>() else {
                continue;
            };
            if let Some(r) = self.table.get(&id) {
                return Some(Due {
                    id,
                    tenant: r.tenant.clone(),
                    user: r.user.clone(),
                    role: r.role.clone(),
                    text: r.text.clone(),
                });
            }
        }
    }

    /// Records how a run ended and schedules the next one. `waiting` is for a run that stopped
    /// at an approval, which is not a failure.
    pub fn finish(&mut self, id: u64, now: u64, outcome: Outcome, result: &str) {
        let ok = !matches!(outcome, Outcome::Failed);
        let _ = self.sched.complete(id, now, ok);
        if let Some(r) = self.table.get_mut(&id) {
            r.last_run = Some(now);
            r.status = match outcome {
                Outcome::Ok => "ok",
                Outcome::Waiting => "waiting for approval",
                Outcome::Failed => "failed",
            }
            .into();
            r.result = cut(result, MAX_RESULT);
            r.failures = self.sched.get(id).map_or(r.failures, |j| j.failures);
            r.paused = self.sched.get(id).is_some_and(|j| j.paused);
        }
    }

    /// The table as text for the state directory.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = format!("NEXT\t{}\n", self.next_id);
        for r in self.table.values() {
            let (kind, a, b) = match r.schedule {
                Schedule::Once { at } => ("once", at as i64, 0_i64),
                Schedule::Every { start, period } => ("every", start as i64, period as i64),
                Schedule::Daily {
                    second_of_day,
                    utc_offset,
                } => ("daily", i64::from(second_of_day), i64::from(utc_offset)),
            };
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{kind}\t{a}\t{b}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                r.id,
                esc(&r.tenant),
                esc(&r.user),
                esc(&r.role),
                r.last_run.map_or(-1, |t| t as i64),
                esc(&r.status),
                r.failures,
                u8::from(r.paused),
                esc(&r.text),
                esc(&r.result),
            ));
        }
        out
    }

    /// Reads [`Jobs::to_text`] back. `now` sets when repeating jobs run next.
    ///
    /// # Errors
    /// A message naming the line when the text is damaged.
    pub fn from_text(text: &str, now: u64) -> Result<Jobs, String> {
        let mut jobs = Jobs::new();
        let mut lines = text.lines();
        if let Some(first) = lines.next() {
            let n = first
                .strip_prefix("NEXT\t")
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or("jobs: the first line must be NEXT <number>")?;
            jobs.next_id = n.max(1);
        }
        for (i, l) in lines.enumerate() {
            let at = |m: &str| format!("jobs line {}: {m}", i + 2);
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() != 13 {
                return Err(at("wrong number of fields"));
            }
            let num = |s: &str| s.parse::<i64>().map_err(|_| at("not a number"));
            let id = f[0].parse::<u64>().map_err(|_| at("bad id"))?;
            let (a, b) = (num(f[5])?, num(f[6])?);
            let schedule = match f[4] {
                "once" => Schedule::Once {
                    at: a.max(0) as u64,
                },
                "every" => Schedule::Every {
                    start: a.max(0) as u64,
                    period: b.max(0) as u64,
                },
                "daily" => Schedule::Daily {
                    second_of_day: u32::try_from(a).map_err(|_| at("bad time of day"))?,
                    utc_offset: i32::try_from(b).map_err(|_| at("bad offset"))?,
                },
                _ => return Err(at("unknown schedule kind")),
            };
            let last = num(f[7])?;
            let text = unesc(f[11]).map_err(|e| at(&e))?;
            let rec = Record {
                id,
                tenant: unesc(f[1]).map_err(|e| at(&e))?,
                user: unesc(f[2]).map_err(|e| at(&e))?,
                role: unesc(f[3]).map_err(|e| at(&e))?,
                text,
                schedule,
                last_run: (last >= 0).then_some(last as u64),
                status: unesc(f[8]).map_err(|e| at(&e))?,
                result: unesc(f[12]).map_err(|e| at(&e))?,
                failures: f[9].parse().map_err(|_| at("bad failure count"))?,
                paused: f[10] == "1",
            };
            if jobs.table.contains_key(&id) || id >= jobs.next_id {
                return Err(at("id repeated or not below NEXT"));
            }
            // A job that has already run once is finished; a repeating one picks up from now.
            let from = match (rec.schedule, rec.last_run) {
                (Schedule::Once { .. }, Some(_)) => None,
                _ => Some(now),
            };
            if let Some(from) = from {
                jobs.sched
                    .add(
                        &owner_key(&rec.tenant, &rec.user),
                        &id.to_string(),
                        rec.schedule,
                        from,
                    )
                    .map_err(|e| at(&format!("{e}")))?;
                if rec.paused {
                    let _ = jobs.sched.set_paused(id, true);
                }
            }
            jobs.table.insert(id, rec);
        }
        Ok(jobs)
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The agent answered.
    Ok,
    /// The agent stopped at an approval.
    Waiting,
    /// The run failed.
    Failed,
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANN: (&str, &str, &str) = ("acme", "ann", "user");

    #[test]
    fn a_job_runs_when_due_then_again_on_its_period() {
        let mut j = Jobs::new();
        let id = j
            .add(
                ANN,
                "hi",
                Schedule::Every {
                    start: 1000,
                    period: 100,
                },
                900,
            )
            .unwrap();
        assert!(j.take_due(999).is_none());
        let due = j.take_due(1000).expect("due at its start");
        assert_eq!((due.id, due.user.as_str()), (id, "ann"));
        j.finish(id, 1000, Outcome::Ok, "fine");
        assert!(j.take_due(1050).is_none());
        assert!(j.take_due(1100).is_some());
    }

    #[test]
    fn repeated_failures_pause_but_waiting_is_not_a_failure() {
        let mut j = Jobs::new();
        let id = j
            .add(
                ANN,
                "hi",
                Schedule::Every {
                    start: 0,
                    period: 60,
                },
                0,
            )
            .unwrap();
        for i in 0..10 {
            let t = i * 60;
            assert!(j.take_due(t).is_some(), "run {i}");
            j.finish(id, t, Outcome::Waiting, "waiting for approval apr-1");
        }
        assert!(!j.list("acme", "ann")[0].paused);
        for i in 10..20 {
            let t = i * 60;
            if j.take_due(t).is_none() {
                break;
            }
            j.finish(id, t, Outcome::Failed, "boom");
        }
        let r = &j.list("acme", "ann")[0].clone();
        assert!(r.paused && r.failures >= MAX_FAILURES, "{r:?}");
        assert!(
            j.take_due(100_000).is_none(),
            "a paused job is not handed out"
        );
    }

    #[test]
    fn text_round_trips_and_damage_is_refused() {
        let mut j = Jobs::new();
        j.add(
            ANN,
            "tab\there\nnewline",
            Schedule::Daily {
                second_of_day: 34200,
                utc_offset: 19800,
            },
            5,
        )
        .unwrap();
        let id = j.add(ANN, "once", Schedule::Once { at: 50 }, 5).unwrap();
        j.take_due(50).unwrap();
        j.finish(id, 50, Outcome::Ok, "done\twith tab");
        let text = j.to_text();
        let back = Jobs::from_text(&text, 60).unwrap();
        assert_eq!(back.list("acme", "ann"), j.list("acme", "ann"));
        // A finished one-off is not scheduled again.
        let mut back = back;
        assert!(back
            .take_due(10_000_000)
            .is_some_and(|d| d.text.starts_with("tab")));
        assert!(back.take_due(10_000_000).is_none());
        // Numbers are not reused.
        let mut back = Jobs::from_text(&text, 60).unwrap();
        assert_eq!(
            back.add(ANN, "n", Schedule::Once { at: 99 }, 60).unwrap(),
            3
        );
        for bad in [
            "garbage",
            "NEXT\t3\n1\tonly\tfew\tfields",
            "NEXT\t3\n1\ta\tb\tc\tweekly\t0\t0\t-1\t\t0\t0\tx\t",
            "NEXT\t1\n1\ta\tb\tc\tonce\t5\t0\t-1\t\t0\t0\tx\t",
        ] {
            assert!(Jobs::from_text(bad, 0).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn limits() {
        let mut j = Jobs::new();
        let every = |p| Schedule::Every {
            start: 0,
            period: p,
        };
        assert!(j.add(ANN, "  ", every(60), 0).is_err());
        assert!(j.add(ANN, &"x".repeat(MAX_TEXT + 1), every(60), 0).is_err());
        assert!(j.add(ANN, "x", every(MIN_PERIOD - 1), 0).is_err());
        assert!(j.add(ANN, "x", every(MIN_PERIOD), 0).is_ok());
    }
}
