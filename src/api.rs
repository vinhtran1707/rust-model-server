//! HTTP API: health, model metadata, single and batch scoring with reason codes, and metrics.

use crate::metrics::Metrics;
use crate::model::{Contribution, Model, PathElement, RawValue};
use axum::extract::{rejection::JsonRejection, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;

pub const MAX_BATCH: usize = 10_000;

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<Model>,
    pub metrics: Arc<Metrics>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/model", get(model_info))
        .route("/score", post(score))
        .route("/score/batch", post(score_batch))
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

/// Score one lead using the calling thread's scratch buffers.
pub fn score_one(model: &Model, lead: &Map<String, Value>, top: usize) -> Result<Scored, String> {
    let raw = to_raw(model, lead)?;
    SCRATCH.with(|cell| {
        let (x, phi, path) = &mut *cell.borrow_mut();
        let n = model.num_features();
        x.resize(n, 0.0);
        phi.resize(n, 0.0);
        let mut unknown = Vec::new();
        model.encode(&raw, x, &mut unknown);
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

async fn model_info(State(s): State<AppState>) -> impl IntoResponse {
    Json(s.model.info.clone())
}

async fn score(
    State(s): State<AppState>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(req) = body.map_err(|e| {
        s.metrics
            .errors
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.body_text())
    })?;
    let t = Instant::now();
    let out = score_one(&s.model, &req.lead, req.top).map_err(|e| {
        s.metrics
            .errors
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ApiError(StatusCode::UNPROCESSABLE_ENTITY, e)
    })?;
    let us = t.elapsed().as_micros() as u64;
    s.metrics.observe(us, 1);
    if !out.unknown_categories.is_empty() {
        s.metrics.unknown_categories.fetch_add(
            out.unknown_categories.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let mut v = serde_json::to_value(out).unwrap_or_default();
    v["base_value"] = json!(s.model.info.base_value);
    v["model_latency_us"] = json!(us);
    Ok(Json(v))
}

async fn score_batch(
    State(s): State<AppState>,
    body: Result<Json<BatchRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(req) = body.map_err(|e| {
        s.metrics
            .errors
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ApiError(StatusCode::UNPROCESSABLE_ENTITY, e.body_text())
    })?;
    if req.leads.len() > MAX_BATCH {
        s.metrics
            .errors
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("at most {MAX_BATCH} leads per batch"),
        ));
    }
    let t = Instant::now();
    let mut results = Vec::with_capacity(req.leads.len());
    for (i, lead) in req.leads.iter().enumerate() {
        results.push(score_one(&s.model, lead, req.top).map_err(|e| {
            s.metrics
                .errors
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ApiError(StatusCode::UNPROCESSABLE_ENTITY, format!("lead {i}: {e}"))
        })?);
    }
    let us = t.elapsed().as_micros() as u64;
    s.metrics.observe(us, results.len() as u64);
    Ok(Json(
        json!({"count": results.len(), "results": results, "model_latency_us": us}),
    ))
}

async fn metrics(State(s): State<AppState>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        s.metrics.render(),
    )
}
