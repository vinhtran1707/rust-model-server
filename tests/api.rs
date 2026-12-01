//! End-to-end HTTP tests against the router, without opening a socket.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use leadserve::{api, audit::AuditSink, drift::Drift, model::Model};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use tower::ServiceExt;

fn state() -> api::AppState {
    let model = Model::load(
        Path::new("model/lightgbm_model.json"),
        Path::new("model/features.json"),
    )
    .unwrap();
    let names: Vec<String> = model.info.features.iter().map(|f| f.name.clone()).collect();
    let mut s = api::AppState::new(model, "test".into());
    s.drift = Some(Arc::new(
        Drift::load(Path::new("model/drift_baseline.json"), &names).unwrap(),
    ));
    s
}

fn app() -> axum::Router {
    api::router(state())
}

fn reference_leads() -> Vec<Value> {
    let refs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string("model/reference.json").unwrap()).unwrap();
    refs.into_iter().map(|r| r["lead"].clone()).collect()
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
    assert!(text.contains("leadserve_feature_psi"));
}

#[tokio::test]
async fn drift_report_flags_the_newer_months() {
    // Reference leads come from the two newest months, after the model's training cutoff.
    let router = app();
    let (s, _, _) = call(
        router.clone(),
        "POST",
        "/score/batch",
        Some(json!({"leads": reference_leads()})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let (s, v, _) = call(router, "GET", "/drift", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["ready"], true);
    assert!(v["leads_seen"].as_u64().unwrap() >= 300);
    let top = &v["features"][0];
    println!("most drifted: {} psi {}", top["feature"], top["psi"]);
    assert!(
        top["psi"].as_f64().unwrap() > 0.25,
        "expected macro features to shift after the cutoff: {v}"
    );
}

#[tokio::test]
async fn every_prediction_is_audited() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("audit.jsonl");
    let (sink, handle) = AuditSink::start(path.clone(), 1024).await.unwrap();
    let mut st = state();
    st.audit = Some(sink);
    let router = api::router(st);
    let (s, v, _) = call(
        router.clone(),
        "POST",
        "/score",
        Some(json!({"lead": sample_lead()})),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let rid = v["request_id"].as_str().unwrap().to_string();
    let leads: Vec<Value> = (0..4).map(|_| sample_lead()).collect();
    call(
        router.clone(),
        "POST",
        "/score/batch",
        Some(json!({"leads": leads})),
    )
    .await;
    drop(router); // drops the last sender so the writer flushes and stops
    handle.await.unwrap();
    let lines: Vec<Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["request_id"], rid);
    assert_eq!(lines[0]["model_version"], "test");
    assert_eq!(lines[0]["reasons"].as_array().unwrap().len(), 3);
    assert_eq!(lines[1]["endpoint"], "batch");
}

#[tokio::test]
async fn score_by_lead_id_needs_the_cache() {
    let (s, v, _) = call(app(), "GET", "/leads/42/score", None).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    assert!(v["error"].as_str().unwrap().contains("REDIS_URL"));
}

/// Runs only when REDIS_URL is set (CI starts a Redis service).
#[tokio::test]
async fn score_by_lead_id_from_redis() {
    let Ok(url) = std::env::var("REDIS_URL") else {
        return;
    };
    let client = redis::Client::open(url).unwrap();
    let mut conn = redis::aio::ConnectionManager::new(client).await.unwrap();
    let _: () = redis::cmd("SET")
        .arg("lead:test-1")
        .arg(sample_lead().to_string())
        .query_async(&mut conn)
        .await
        .unwrap();
    let mut st = state();
    st.redis = Some(conn);
    let router = api::router(st);
    let (s, v, _) = call(router.clone(), "GET", "/leads/test-1/score?top=2", None).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["lead_id"], "test-1");
    assert_eq!(v["reasons"].as_array().unwrap().len(), 2);
    assert!(v["cache_fetch_us"].as_u64().is_some());
    // Same answer as sending the features directly
    let (_, direct, _) = call(
        router.clone(),
        "POST",
        "/score",
        Some(json!({"lead": sample_lead()})),
    )
    .await;
    assert_eq!(v["probability"], direct["probability"]);
    let (s, _, _) = call(router, "GET", "/leads/nope/score", None).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}
