//! End-to-end HTTP tests against the router, without opening a socket.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use leadserve::{api, metrics::Metrics, model::Model};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use tower::ServiceExt;

fn app() -> axum::Router {
    let model = Model::load(
        Path::new("model/lightgbm_model.json"),
        Path::new("model/features.json"),
    )
    .unwrap();
    api::router(api::AppState {
        model: Arc::new(model),
        metrics: Arc::new(Metrics::default()),
    })
}

async fn call(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value, String) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(
            body.map(|b| Body::from(b.to_string()))
                .unwrap_or_else(Body::empty),
        )
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::Null),
        text,
    )
}

fn sample_lead() -> Value {
    json!({"job": "retired", "marital": "married", "education": "university.degree", "credit_default": "no",
           "housing_loan": "yes", "personal_loan": "no", "contact_channel": "cellular", "call_month": "oct",
           "call_day_of_week": "tue", "previous_outcome": "success", "age": 64, "contacts_this_campaign": 1,
           "days_since_previous_contact": 6, "previous_contacts": 2, "was_previously_contacted": 1,
           "emp_var_rate": -3.4, "cons_price_idx": 92.4, "cons_conf_idx": -29.8, "euribor_3m": 0.7, "nr_employed": 5017.5})
}

#[tokio::test]
async fn health_and_model_info() {
    let (s, v, _) = call(app(), "GET", "/health", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["status"], "ok");
    let (s, v, _) = call(app(), "GET", "/model", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["trees"], 300);
    assert_eq!(v["features"].as_array().unwrap().len(), 20);
}

#[tokio::test]
async fn score_returns_probability_and_reasons() {
    let (s, v, _) = call(
        app(),
        "POST",
        "/score",
        Some(json!({"lead": sample_lead()})),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let p = v["probability"].as_f64().unwrap();
    assert!(p > 0.0 && p < 1.0);
    let reasons = v["reasons"].as_array().unwrap();
    assert_eq!(reasons.len(), 3);
    assert!(
        reasons[0]["impact"].as_f64().unwrap().abs()
            >= reasons[1]["impact"].as_f64().unwrap().abs()
    );
}

#[tokio::test]
async fn batch_scores_every_lead() {
    let leads: Vec<Value> = (0..50).map(|_| sample_lead()).collect();
    let (s, v, _) = call(app(), "POST", "/score/batch", Some(json!({"leads": leads}))).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["count"], 50);
}

#[tokio::test]
async fn bad_input_is_rejected_clearly() {
    let (s, v, _) = call(
        app(),
        "POST",
        "/score",
        Some(json!({"lead": {"favorite_color": "blue"}})),
    )
    .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(v["error"].as_str().unwrap().contains("favorite_color"));
    let (s, _, _) = call(app(), "POST", "/score", Some(json!({"nope": 1}))).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn metrics_are_exposed() {
    let (s, _, text) = call(app(), "GET", "/metrics", None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(text.contains("leadserve_requests_total"));
    assert!(text.contains("leadserve_model_latency_seconds_bucket"));
}
