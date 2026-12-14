//! Counters for `/metrics`, in the Prometheus text format.

use std::sync::atomic::{AtomicU64, Ordering};

/// What the server has done since it started. Cheap to update from any thread.
#[derive(Default)]
pub struct Metrics {
    /// Requests that reached a known endpoint.
    pub requests: AtomicU64,
    /// Requests refused for a missing or wrong key.
    pub unauthorized: AtomicU64,
    /// Requests refused by the per-key rate limit.
    pub rate_limited: AtomicU64,
    /// Chat requests refused because too many were waiting, or the wait ran out.
    pub busy: AtomicU64,
    /// Chat requests refused because the key had used its daily token allowance.
    pub quota_refused: AtomicU64,
    /// Chat generations that finished.
    pub chats_ok: AtomicU64,
    /// Chat generations that failed.
    pub chats_failed: AtomicU64,
    /// Prompt tokens read.
    pub prompt_tokens: AtomicU64,
    /// Tokens generated.
    pub completion_tokens: AtomicU64,
    /// Milliseconds requests spent waiting for the model.
    pub queue_wait_ms: AtomicU64,
    /// Milliseconds the model spent generating.
    pub generation_ms: AtomicU64,
}

impl Metrics {
    /// Adds `n` to a counter.
    pub fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    /// The Prometheus text for these counters plus the gauges the caller knows.
    pub fn render(&self, waiting: usize, models: usize) -> String {
        let c = |name: &str, help: &str, v: &AtomicU64| {
            format!(
                "# HELP {name} {help}\n# TYPE {name} counter\n{name} {}\n",
                v.load(Ordering::Relaxed)
            )
        };
        let g = |name: &str, help: &str, v: usize| {
            format!("# HELP {name} {help}\n# TYPE {name} gauge\n{name} {v}\n")
        };
        [
            c(
                "mouli_requests_total",
                "Requests to known endpoints.",
                &self.requests,
            ),
            c(
                "mouli_unauthorized_total",
                "Requests refused for a bad key.",
                &self.unauthorized,
            ),
            c(
                "mouli_quota_refused_total",
                "Chat requests refused for a used-up daily token allowance.",
                &self.quota_refused,
            ),
            c(
                "mouli_rate_limited_total",
                "Requests refused by the rate limit.",
                &self.rate_limited,
            ),
            c(
                "mouli_busy_total",
                "Chat requests refused because the queue was full or the wait ran out.",
                &self.busy,
            ),
            c(
                "mouli_chats_ok_total",
                "Chat generations finished.",
                &self.chats_ok,
            ),
            c(
                "mouli_chats_failed_total",
                "Chat generations that failed.",
                &self.chats_failed,
            ),
            c(
                "mouli_prompt_tokens_total",
                "Prompt tokens read.",
                &self.prompt_tokens,
            ),
            c(
                "mouli_completion_tokens_total",
                "Tokens generated.",
                &self.completion_tokens,
            ),
            c(
                "mouli_queue_wait_milliseconds_total",
                "Time requests waited for the model.",
                &self.queue_wait_ms,
            ),
            c(
                "mouli_generation_milliseconds_total",
                "Time the model spent generating.",
                &self.generation_ms,
            ),
            g(
                "mouli_queue_waiting",
                "Requests waiting for the model now.",
                waiting,
            ),
            g("mouli_models", "Models that can be asked for.", models),
        ]
        .concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_has_every_counter_and_the_gauges() {
        let m = Metrics::default();
        Metrics::add(&m.requests, 3);
        Metrics::add(&m.completion_tokens, 40);
        let t = m.render(2, 1);
        assert!(t.contains("mouli_requests_total 3\n"));
        assert!(t.contains("mouli_completion_tokens_total 40\n"));
        assert!(t.contains("mouli_queue_waiting 2\n"));
        assert!(t.contains("# TYPE mouli_models gauge\n"));
        assert!(t.lines().filter(|l| !l.starts_with('#')).count() == 13);
    }
}
