//! Lock-free request metrics: every counter is an atomic, so recording a request never takes a lock.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Upper bounds of the latency buckets, in microseconds.
pub const BUCKETS_US: [u64; 10] = [10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000];

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub leads_scored: AtomicU64,
    pub errors: AtomicU64,
    pub unknown_categories: AtomicU64,
    pub cache_lookups: AtomicU64,
    pub cache_misses: AtomicU64,
    latency_sum_us: AtomicU64,
    buckets: [AtomicU64; BUCKETS_US.len() + 1],
}

impl Metrics {
    pub fn observe(&self, latency_us: u64, leads: u64) {
        self.requests.fetch_add(1, Relaxed);
        self.leads_scored.fetch_add(leads, Relaxed);
        self.latency_sum_us.fetch_add(latency_us, Relaxed);
        let i = BUCKETS_US
            .iter()
            .position(|&b| latency_us <= b)
            .unwrap_or(BUCKETS_US.len());
        self.buckets[i].fetch_add(1, Relaxed);
    }

    /// Prometheus text exposition format.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("# HELP leadserve_requests_total Scoring requests served.\n# TYPE leadserve_requests_total counter\n");
        out.push_str(&format!(
            "leadserve_requests_total {}\n",
            self.requests.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_leads_scored_total Leads scored across all requests.\n# TYPE leadserve_leads_scored_total counter\n");
        out.push_str(&format!(
            "leadserve_leads_scored_total {}\n",
            self.leads_scored.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_errors_total Rejected requests.\n# TYPE leadserve_errors_total counter\n");
        out.push_str(&format!(
            "leadserve_errors_total {}\n",
            self.errors.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_unknown_categories_total Category values not seen in training, scored as missing.\n# TYPE leadserve_unknown_categories_total counter\n");
        out.push_str(&format!(
            "leadserve_unknown_categories_total {}\n",
            self.unknown_categories.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_cache_lookups_total Feature cache lookups by lead ID.\n# TYPE leadserve_cache_lookups_total counter\n");
        out.push_str(&format!(
            "leadserve_cache_lookups_total {}\n",
            self.cache_lookups.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_cache_misses_total Lead IDs not found in the feature cache.\n# TYPE leadserve_cache_misses_total counter\n");
        out.push_str(&format!(
            "leadserve_cache_misses_total {}\n",
            self.cache_misses.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_model_latency_seconds Time spent scoring inside the model.\n# TYPE leadserve_model_latency_seconds histogram\n");
        let mut cumulative = 0;
        for (i, b) in BUCKETS_US.iter().enumerate() {
            cumulative += self.buckets[i].load(Relaxed);
            out.push_str(&format!(
                "leadserve_model_latency_seconds_bucket{{le=\"{}\"}} {}\n",
                *b as f64 / 1e6,
                cumulative
            ));
        }
        cumulative += self.buckets[BUCKETS_US.len()].load(Relaxed);
        out.push_str(&format!(
            "leadserve_model_latency_seconds_bucket{{le=\"+Inf\"}} {cumulative}\n"
        ));
        out.push_str(&format!(
            "leadserve_model_latency_seconds_sum {}\n",
            self.latency_sum_us.load(Relaxed) as f64 / 1e6
        ));
        out.push_str(&format!(
            "leadserve_model_latency_seconds_count {cumulative}\n"
        ));
        out
    }
}
