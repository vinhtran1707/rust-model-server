# leadserve: low-latency lead scoring in Rust

A Rust web service that serves the LightGBM lead-scoring model from
[fabric-lead-prioritization](https://github.com/vinhtran1707/fabric-lead-prioritization), explains every score
with exact SHAP reason codes, looks up lead features from a Redis cache, watches its inputs for drift, and keeps an
audit log of every prediction.

**In plain terms:** a sales team sends a lead to `/score`, and within microseconds gets back the chance that lead
converts plus the three facts about it that moved the score most, such as "previous campaign outcome raises it."

## Results

| What | Result |
|---|---|
| Match with Python LightGBM, 352 held-out leads incl. missing and unseen values | max probability difference **1.7e-16**, max SHAP difference **6.7e-16** |
| Model only, 300 trees, one lead | **13.7 µs** (Python `booster.predict` on one row: 3.3 ms) |
| Score plus top-3 SHAP reasons, one lead | **0.63 ms** (Python `pred_contrib` on one row: 3.8 ms) |
| HTTP load test, score only, 32 connections, 2 vCPU shared with the load generator | **43,000 requests/s**, p50 0.63 ms, p99 2.5 ms, 0 errors |
| HTTP load test, score plus reasons | 2,500 requests/s, p50 12 ms, p99 24 ms |
| HTTP load test, score only, with the audit log on | **25,000 requests/s**, p99 3.6 ms, 482,598 predictions logged, **0 dropped** |
| Score by lead ID through Redis (41,176 leads cached) | **22,900 requests/s**, p99 2.9 ms, cache lookup about 0.2 ms |
| Drift check on the 2 months after the training cutoff | flags macroeconomic inputs, e.g. consumer price index PSI 16.6 (stable is under 0.1) |

Benchmarks: `cargo bench` (criterion). Load test: [oha](https://github.com/hatoo/oha) for 10 s against a release build.
Numbers come from a 2 vCPU cloud VM shared with the load generator (and with Redis for the cache test), so a
dedicated machine will be faster. Turning the audit log off brings score-only throughput back to about 35,000
requests/s on the same box, so writing every prediction costs roughly 30% at full load and nothing in latency at
normal load.

## Design

- **No Python at serve time.** The model ships as LightGBM's own JSON dump. At startup it is flattened into
  contiguous arrays, and scoring walks those arrays with no heap allocation.
- **Why not ONNX?** ONNX would serve the score, but it cannot produce SHAP values, and sellers need the reasons.
  Evaluating the trees natively gives both from one model file, and a parity test proves the result is identical
  to Python.
- **Exact LightGBM semantics.** Numeric splits, categorical splits (bitsets), and missing-value rules
  (`None`, `Zero`, `NaN`, default direction) follow LightGBM's C++ code. Category values not seen in training
  are scored as missing and reported back in `unknown_categories`.
- **Exact TreeSHAP.** A port of LightGBM's `Tree::TreeSHAP`. SHAP values plus the base value add back up to the
  raw score for every lead, and the test suite checks this.
- **Lock-free metrics.** Counters and the latency histogram are atomics, so recording a request never takes a lock.
  `/metrics` serves them in Prometheus format.
- **Feature cache.** `python/load_redis.py` writes each lead's features to Redis as `lead:{id}`. Callers then send
  only an ID to `GET /leads/{id}/score`, the way a CRM would, and the response reports how long the lookup took.
  On AWS this is ElastiCache with the same code.
- **Drift monitoring.** Training distributions are binned once in Python (`model/drift_baseline.json`). The server
  counts every scored lead into those bins with atomics and `/drift` reports the Population Stability Index (PSI)
  per feature, with the bin that moved most. The macro inputs drift hard right after the training cutoff, which is
  the same reason the source project found that monthly retraining beats a frozen model.
- **Audit log.** Every prediction (request ID, model version hash, inputs, probability, reasons, latency) is appended
  to a JSON Lines file. Handlers hand records to a bounded channel and a background task writes them, so the disk
  never sits on the request path. If the writer falls behind, records are counted as dropped in `/metrics`
  instead of slowing scoring.
- **Per-thread scratch buffers.** The SHAP path buffer and feature vectors are reused per worker thread.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/model` | Trees, features, category lists, training cutoff, base value |
| POST | `/score` | One lead. `top` = number of reasons (default 3, 0 = fastest) |
| POST | `/score/batch` | Up to 10,000 leads |
| GET | `/leads/{id}/score?top=3` | Score a lead whose features are cached in Redis |
| GET | `/drift` | PSI per feature vs training, most drifted first, with the bin that moved most |
| GET | `/metrics` | Prometheus metrics: requests, errors, latency histogram, cache hits and misses, audit written and dropped, PSI per feature |

```bash
curl -s localhost:8080/score -H 'content-type: application/json' -d '{"top": 3, "lead": {"job": "retired", "marital": "married", "education": "university.degree", "credit_default": "no", "housing_loan": "no", "personal_loan": "no", "contact_channel": "telephone", "call_month": "oct", "call_day_of_week": "mon", "previous_outcome": "nonexistent", "age": 74.0, "contacts_this_campaign": 1.0, "days_since_previous_contact": null, "previous_contacts": 0.0, "was_previously_contacted": 0.0, "emp_var_rate": -1.1, "cons_price_idx": 94.601, "cons_conf_idx": -49.5, "euribor_3m": 0.977, "nr_employed": 4963.6}}'
```

A real response for that held-out lead (impacts are in log-odds):

```json
{
  "probability": 0.2439,
  "raw_score": -1.1316,
  "base_value": -2.5558,
  "reasons": [
    {"feature": "nr_employed", "label": "Employment level", "value": 4963.6, "impact": 0.680, "direction": "raises"},
    {"feature": "call_month", "label": "Call month", "value": "oct", "impact": 0.676, "direction": "raises"},
    {"feature": "contact_channel", "label": "Contact channel", "value": "telephone", "impact": -0.615, "direction": "lowers"}
  ],
  "model_latency_us": 760,
  "request_id": "1a2336529a7-000000",
  "model_version": "f0009946fb05"
}
```

Fields left out are treated as missing, the same way LightGBM treats them. Unknown field names are rejected with a
422 and a clear message.

## Run it

```bash
python3 python/export_model.py ../fabric-lead-prioritization/lakehouse/Tables  # trains and exports model/
cargo test --release      # parity with Python, API, drift, audit (Redis test runs when REDIS_URL is set)
cargo bench               # latency benchmarks
python3 python/load_redis.py ../fabric-lead-prioritization/lakehouse/Tables redis://127.0.0.1:6379
REDIS_URL=redis://127.0.0.1:6379 cargo run --release   # serves on :8080
# env: BIND, MODEL_DIR, REDIS_URL (optional), AUDIT_LOG (path, or "off")
docker build -t leadserve . && docker run -p 8080:8080 leadserve
```

## Layout

```
python/export_model.py   trains LightGBM (same settings as the source repo), writes model/, reference leads, drift baseline
python/load_redis.py     loads lead features into Redis
src/model.rs             tree loading, scoring, missing-value rules, TreeSHAP
src/api.rs               axum routes, validation, reason codes
src/metrics.rs           atomic counters and latency histogram
src/drift.rs             PSI drift monitoring with atomic bin counts
src/audit.rs             non-blocking JSON Lines audit log
tests/parity.rs          Rust vs Python on 352 held-out leads
tests/api.rs             HTTP tests
benches/score.rs         criterion benchmarks
```

## Roadmap

- [x] Native model, exact TreeSHAP, HTTP API, metrics, tests, CI, Docker image
- [x] Redis feature cache (ElastiCache on AWS) so callers can send a lead ID instead of every field
- [x] Input drift monitoring (PSI) and a prediction audit log
- [ ] Deploy to AWS EKS with autoscaling and CloudWatch Container Insights, and to GCP Cloud Run
- [ ] Faster SHAP for high-volume batch explanation
