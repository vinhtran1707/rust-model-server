//! HTTP API: health, model metadata, scoring with reason codes, scoring by lead ID from Redis,
//! drift report, and metrics. Every prediction is written to the audit log.

use crate::audit::{now_ms, AuditRecord, AuditSink};
use crate::drift::Drift;
use crate::metrics::Metrics;
use crate::model::{Contribution, Model, PathElement, RawValue};
use axum::extract::{rejection::JsonRejection, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

pub const MAX_BATCH: usize = 10_000;
pub const LEAD_KEY_PREFIX: &str = "lead:";

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<Model>,
    pub metrics: Arc<Metrics>,
    pub drift: Option<Arc<Drift>>,
    pub audit: Option<AuditSink>,
    pub redis: Option<redis::aio::ConnectionManager>,
    pub model_version: Arc<str>,
    pub started_ms: u128,
    pub next_id: Arc<AtomicU64>,
}

impl AppState {
    pub fn new(model: Model, model_version: String) -> Self {
        AppState {
            model: Arc::new(model),
            metrics: Arc::new(Metrics::default()),
            drift: None,
            audit: None,
            redis: None,
            model_version: model_version.into(),
            started_ms: now_ms(),
            next_id: Arc::new(AtomicU64::new(0)),
        }
    }

    fn request_id(&self) -> String {
        format!(
            "{:x}-{:06x}",
            self.started_ms,
            self.next_id.fetch_add(1, Relaxed)
        )
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/model", get(model_info))
        .route("/score", post(score))
        .route("/score/batch", post(score_batch))
        .route("/leads/{id}/score", get(score_lead_by_id))
        .route("/drift", get(drift))
        .route("/metrics", get(metrics))
        .with_state(state)
}

thread_local! {
    /// Per-thread scratch space so scoring never allocates on the hot path.
    static SCRATCH: RefCell<(Vec<f64>, Vec<f64>, Vec<PathElement>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[derive(Deserialize)]
pub struct ScoreRequest {
    pub lead: Map<String, Value>,
    /// How many reasons to return (default 3). Set 0 to skip SHAP for the fastest response.
    #[serde(default = "default_top")]
    pub top: usize,
}

#[derive(Deserialize)]
pub struct BatchRequest {
    pub leads: Vec<Map<String, Value>>,
    #[serde(default)]
    pub top: usize,
}

#[derive(Deserialize)]
pub struct TopQuery {
    #[serde(default = "default_top")]
    pub top: usize,
}

fn default_top() -> usize {
    3
}

#[derive(Serialize)]
pub struct Reason {
    #[serde(flatten)]
    pub contribution: Contribution,
    pub direction: &'static str,
}

#[derive(Serialize)]
pub struct Scored {
    pub probability: f64,
    pub raw_score: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<Reason>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unknown_categories: Vec<String>,
}

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

fn to_raw(model: &Model, lead: &Map<String, Value>) -> Result<Vec<RawValue>, String> {
    if let Some(extra) = lead
        .keys()
        .find(|k| !model.info.features.iter().any(|f| &f.name == *k))
    {
        return Err(format!("unknown field '{extra}'"));
    }
    Ok(model
        .info
        .features
        .iter()
        .map(|f| match lead.get(&f.name) {
            None | Some(Value::Null) => RawValue::Missing,
            Some(Value::Number(n)) => RawValue::Number(n.as_f64().unwrap_or(f64::NAN)),
            Some(Value::Bool(b)) => RawValue::Number(if *b { 1.0 } else { 0.0 }),
            Some(Value::String(s)) => RawValue::Text(s.clone()),
            Some(other) => RawValue::Text(other.to_string()),
        })
        .collect())
}

/// Score one lead using the calling thread's scratch buffers, and record it for drift monitoring.
pub fn score_one(
    model: &Model,
    lead: &Map<String, Value>,
    top: usize,
    drift: Option<&Drift>,
) -> Result<Scored, String> {
    let raw = to_raw(model, lead)?;
    SCRATCH.with(|cell| {
        let (x, phi, path) = &mut *cell.borrow_mut();
        let n = model.num_features();
        x.resize(n, 0.0);
        phi.resize(n, 0.0);
        let mut unknown = Vec::new();
        model.encode(&raw, x, &mut unknown);
        if let Some(d) = drift {
            d.record(x);
        }
        let raw_score = model.raw_score(x);
        let mut reasons = Vec::new();
        if top > 0 {
            model.shap_into(x, phi, path);
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| phi[b].abs().total_cmp(&phi[a].abs()));
            for &i in idx.iter().take(top) {
                let f = &model.info.features[i];
                reasons.push(Reason {
                    direction: if phi[i] >= 0.0 { "raises" } else { "lowers" },
                    contribution: Contribution {
                        feature: f.name.clone(),
                        label: f.label.clone(),
                        value: lead.get(&f.name).cloned().unwrap_or(Value::Null),
                        impact: phi[i],
                    },
                });
            }
        }
        Ok(Scored {
            probability: crate::model::sigmoid(raw_score),
            raw_score,
            reasons,
            unknown_categories: unknown,
        })
    })
}

fn reject(s: &AppState, code: StatusCode, msg: String) -> ApiError {
    s.metrics.errors.fetch_add(1, Relaxed);
    ApiError(code, msg)
}

fn audit(
    s: &AppState,
    request_id: &str,
    endpoint: &'static str,
    lead_id: Option<String>,
    lead: &Map<String, Value>,
    out: &Scored,
    latency_us: u64,
) {
    if let Some(a) = &s.audit {
        a.log(AuditRecord {
            ts_ms: now_ms(),
            request_id: request_id.to_string(),
            model_version: s.model_version.to_string(),
            endpoint,
            lead_id,
            input: Value::Object(lead.clone()),
            probability: out.probability,
            raw_score: out.raw_score,
            reasons: out
                .reasons
                .iter()
                .map(|r| (r.contribution.feature.clone(), r.contribution.impact))
                .collect(),
            unknown_categories: out.unknown_categories.clone(),
            latency_us,
        });
    }
}

fn finish(s: &AppState, out: Scored, request_id: String, us: u64, extra: Value) -> Json<Value> {
    s.metrics.observe(us, 1);
    if !out.unknown_categories.is_empty() {
        s.metrics
            .unknown_categories
            .fetch_add(out.unknown_categories.len() as u64, Relaxed);
    }
    let mut v = serde_json::to_value(out).unwrap_or_default();
    v["base_value"] = json!(s.model.info.base_value);
    v["model_latency_us"] = json!(us);
    v["request_id"] = json!(request_id);
    v["model_version"] = json!(&*s.model_version);
    if let Value::Object(m) = extra {
        for (k, val) in m {
            v[k] = val;
        }
    }
    Json(v)
}

async fn model_info(State(s): State<AppState>) -> impl IntoResponse {
    let mut v = serde_json::to_value(&s.model.info).unwrap_or_default();
    v["model_version"] = json!(&*s.model_version);
    Json(v)
}

async fn score(
    State(s): State<AppState>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(req) =
        body.map_err(|e| reject(&s, StatusCode::UNPROCESSABLE_ENTITY, e.body_text()))?;
    let t = Instant::now();
    let out = score_one(&s.model, &req.lead, req.top, s.drift.as_deref())
        .map_err(|e| reject(&s, StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let us = t.elapsed().as_micros() as u64;
    let id = s.request_id();
    audit(&s, &id, "score", None, &req.lead, &out, us);
    Ok(finish(&s, out, id, us, Value::Null))
}

async fn score_batch(
    State(s): State<AppState>,
    body: Result<Json<BatchRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(req) =
        body.map_err(|e| reject(&s, StatusCode::UNPROCESSABLE_ENTITY, e.body_text()))?;
    if req.leads.len() > MAX_BATCH {
        return Err(reject(
            &s,
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("at most {MAX_BATCH} leads per batch"),
        ));
    }
    let t = Instant::now();
    let mut results = Vec::with_capacity(req.leads.len());
    for (i, lead) in req.leads.iter().enumerate() {
        results.push(
            score_one(&s.model, lead, req.top, s.drift.as_deref()).map_err(|e| {
                reject(
                    &s,
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("lead {i}: {e}"),
                )
            })?,
        );
    }
    let us = t.elapsed().as_micros() as u64;
    let id = s.request_id();
    let per = us / results.len().max(1) as u64;
    for (lead, out) in req.leads.iter().zip(&results) {
        audit(&s, &id, "batch", None, lead, out, per);
    }
    s.metrics.observe(us, results.len() as u64);
    Ok(Json(
        json!({"count": results.len(), "results": results, "model_latency_us": us, "request_id": id, "model_version": &*s.model_version}),
    ))
}

/// Score a lead whose features are cached in Redis under `lead:{id}`, so callers only send an ID.
async fn score_lead_by_id(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<TopQuery>,
) -> Result<Json<Value>, ApiError> {
    let Some(mut conn) = s.redis.clone() else {
        return Err(reject(
            &s,
            StatusCode::SERVICE_UNAVAILABLE,
            "feature cache is not configured (set REDIS_URL)".into(),
        ));
    };
    let t0 = Instant::now();
    let cached: Option<String> = redis::cmd("GET")
        .arg(format!("{LEAD_KEY_PREFIX}{id}"))
        .query_async(&mut conn)
        .await
        .map_err(|e| {
            reject(
                &s,
                StatusCode::BAD_GATEWAY,
                format!("feature cache error: {e}"),
            )
        })?;
    let fetch_us = t0.elapsed().as_micros() as u64;
    s.metrics.cache_lookups.fetch_add(1, Relaxed);
    let Some(text) = cached else {
        s.metrics.cache_misses.fetch_add(1, Relaxed);
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("no cached features for lead '{id}'"),
        ));
    };
    let lead: Map<String, Value> = serde_json::from_str(&text).map_err(|e| {
        reject(
            &s,
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("bad cached features: {e}"),
        )
    })?;
    let t = Instant::now();
    let out = score_one(&s.model, &lead, q.top, s.drift.as_deref())
        .map_err(|e| reject(&s, StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let us = t.elapsed().as_micros() as u64;
    let rid = s.request_id();
    audit(&s, &rid, "lead", Some(id.clone()), &lead, &out, us);
    Ok(finish(
        &s,
        out,
        rid,
        us,
        json!({"lead_id": id, "cache_fetch_us": fetch_us}),
    ))
}

async fn drift(State(s): State<AppState>) -> Result<Json<Value>, ApiError> {
    match &s.drift {
        Some(d) => Ok(Json(serde_json::to_value(d.report()).unwrap_or_default())),
        None => Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "drift monitoring is not configured".into(),
        )),
    }
}

async fn metrics(State(s): State<AppState>) -> impl IntoResponse {
    let mut out = s.metrics.render();
    if let Some(a) = &s.audit {
        out.push_str("# HELP leadserve_audit_records_total Predictions written to the audit log.\n# TYPE leadserve_audit_records_total counter\n");
        out.push_str(&format!(
            "leadserve_audit_records_total {}\n",
            a.written.load(Relaxed)
        ));
        out.push_str("# HELP leadserve_audit_dropped_total Audit records dropped because the writer fell behind.\n# TYPE leadserve_audit_dropped_total counter\n");
        out.push_str(&format!(
            "leadserve_audit_dropped_total {}\n",
            a.dropped.load(Relaxed)
        ));
    }
    if let Some(d) = &s.drift {
        out.push_str(&d.render_prometheus());
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], out)
}
