//! Input drift monitoring with the Population Stability Index (PSI).
//!
//! The training distribution of every feature is binned once in Python (`model/drift_baseline.json`). The server
//! counts which bin each scored lead falls into using atomics, so tracking never takes a lock, and `/drift` compares
//! the live mix against training. PSI below 0.1 is stable, 0.1 to 0.25 is a moderate shift, above 0.25 is significant.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const MIN_SAMPLES: u64 = 100;
const EPS: f64 = 1e-4;

#[derive(Deserialize)]
struct BaselineFile {
    rows: u64,
    features: Vec<FeatureBaseline>,
}

#[derive(Deserialize)]
struct FeatureBaseline {
    feature: String,
    kind: String,
    #[serde(default)]
    edges: Vec<f64>,
    #[serde(default)]
    bins: Vec<String>,
    expected: Vec<f64>,
}

struct Tracked {
    name: String,
    categorical: bool,
    edges: Vec<f64>,
    labels: Vec<String>,
    expected: Vec<f64>,
    counts: Vec<AtomicU64>,
}

pub struct Drift {
    features: Vec<Tracked>,
    seen: AtomicU64,
    pub baseline_rows: u64,
}

#[derive(Serialize)]
pub struct FeatureDrift {
    pub feature: String,
    pub psi: f64,
    pub status: &'static str,
    /// The bin whose share moved the most, to say what changed in plain words.
    pub biggest_shift: Option<BinShift>,
}

#[derive(Serialize)]
pub struct BinShift {
    pub bin: String,
    pub training_share: f64,
    pub live_share: f64,
}

#[derive(Serialize)]
pub struct DriftReport {
    pub leads_seen: u64,
    pub baseline_rows: u64,
    pub ready: bool,
    pub drifted_features: usize,
    pub features: Vec<FeatureDrift>,
}

pub fn status(psi: f64) -> &'static str {
    if psi < 0.1 {
        "stable"
    } else if psi < 0.25 {
        "moderate"
    } else {
        "significant"
    }
}

/// PSI = sum over bins of (live - expected) * ln(live / expected), with a small floor so empty bins stay finite.
pub fn psi(expected: &[f64], live: &[f64]) -> f64 {
    expected
        .iter()
        .zip(live)
        .map(|(&e, &a)| {
            let (e, a) = (e.max(EPS), a.max(EPS));
            (a - e) * (a / e).ln()
        })
        .sum()
}

impl Drift {
    pub fn load(path: &Path, feature_order: &[String]) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("drift baseline: {e}"))?;
        let file: BaselineFile =
            serde_json::from_str(&text).map_err(|e| format!("drift baseline: {e}"))?;
        let names: Vec<&String> = file.features.iter().map(|f| &f.feature).collect();
        if names
            .iter()
            .map(|s| s.as_str())
            .ne(feature_order.iter().map(|s| s.as_str()))
        {
            return Err("drift baseline features do not match the model".into());
        }
        let features = file
            .features
            .into_iter()
            .map(|f| {
                let categorical = f.kind == "categorical";
                let labels = if categorical {
                    f.bins
                } else {
                    let mut l = Vec::new();
                    for (i, e) in f.edges.iter().enumerate() {
                        l.push(if i == 0 {
                            format!("<= {e}")
                        } else {
                            format!("{} to {e}", f.edges[i - 1])
                        });
                    }
                    l.push(format!("> {}", f.edges.last().copied().unwrap_or(0.0)));
                    l.push("(missing)".into());
                    l
                };
                Tracked {
                    counts: (0..f.expected.len()).map(|_| AtomicU64::new(0)).collect(),
                    name: f.feature,
                    categorical,
                    edges: f.edges,
                    labels,
                    expected: f.expected,
                }
            })
            .collect();
        Ok(Drift {
            features,
            seen: AtomicU64::new(0),
            baseline_rows: file.rows,
        })
    }

    fn bin(t: &Tracked, v: f64) -> usize {
        let missing = t.expected.len() - 1;
        if v.is_nan() {
            return missing;
        }
        if t.categorical {
            let c = v as usize;
            if v < 0.0 || c >= missing {
                missing
            } else {
                c
            }
        } else {
            t.edges.partition_point(|e| *e < v)
        }
    }

    /// Record one encoded lead (the same vector the trees see). Lock-free.
    #[inline]
    pub fn record(&self, x: &[f64]) {
        for (t, &v) in self.features.iter().zip(x) {
            t.counts[Self::bin(t, v)].fetch_add(1, Relaxed);
        }
        self.seen.fetch_add(1, Relaxed);
    }

    pub fn report(&self) -> DriftReport {
        let seen = self.seen.load(Relaxed);
        let mut features: Vec<FeatureDrift> = self
            .features
            .iter()
            .map(|t| {
                let counts: Vec<f64> = t.counts.iter().map(|c| c.load(Relaxed) as f64).collect();
                let total: f64 = counts.iter().sum();
                let live: Vec<f64> = counts
                    .iter()
                    .map(|c| if total > 0.0 { c / total } else { 0.0 })
                    .collect();
                let p = if total > 0.0 {
                    psi(&t.expected, &live)
                } else {
                    0.0
                };
                let biggest_shift = (0..live.len())
                    .max_by(|&a, &b| {
                        (live[a] - t.expected[a])
                            .abs()
                            .total_cmp(&(live[b] - t.expected[b]).abs())
                    })
                    .filter(|_| total > 0.0)
                    .map(|i| BinShift {
                        bin: t.labels.get(i).cloned().unwrap_or_default(),
                        training_share: t.expected[i],
                        live_share: live[i],
                    });
                FeatureDrift {
                    feature: t.name.clone(),
                    psi: p,
                    status: status(p),
                    biggest_shift,
                }
            })
            .collect();
        features.sort_by(|a, b| b.psi.total_cmp(&a.psi));
        let ready = seen >= MIN_SAMPLES;
        DriftReport {
            leads_seen: seen,
            baseline_rows: self.baseline_rows,
            ready,
            drifted_features: if ready {
                features.iter().filter(|f| f.psi >= 0.1).count()
            } else {
                0
            },
            features,
        }
    }

    pub fn render_prometheus(&self) -> String {
        let r = self.report();
        let mut out = String::from("# HELP leadserve_feature_psi Population Stability Index of each input vs training.\n# TYPE leadserve_feature_psi gauge\n");
        for f in &r.features {
            out.push_str(&format!(
                "leadserve_feature_psi{{feature=\"{}\"}} {}\n",
                f.feature, f.psi
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_distributions_have_zero_psi() {
        let e = [0.2, 0.3, 0.5];
        assert!(psi(&e, &e).abs() < 1e-12);
    }

    #[test]
    fn shifted_distribution_is_flagged() {
        let p = psi(&[0.5, 0.5], &[0.9, 0.1]);
        assert!(p > 0.25, "{p}");
        assert_eq!(status(p), "significant");
        assert_eq!(status(0.05), "stable");
        assert_eq!(status(0.15), "moderate");
    }
}
