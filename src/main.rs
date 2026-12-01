use leadserve::{api, audit::AuditSink, drift::Drift, model::Model};
use std::path::PathBuf;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let dir = PathBuf::from(std::env::var("MODEL_DIR").unwrap_or_else(|_| "model".into()));
    let model_path = dir.join("lightgbm_model.json");
    let model = Model::load(&model_path, &dir.join("features.json"))?;
    let version = leadserve::model_version(&std::fs::read(&model_path)?);
    tracing::info!(trees = model.info.trees, features = model.num_features(), %version, "model loaded");
    let names: Vec<String> = model.info.features.iter().map(|f| f.name.clone()).collect();
    let mut state = api::AppState::new(model, version);

    let baseline = dir.join("drift_baseline.json");
    if baseline.exists() {
        state.drift = Some(Arc::new(Drift::load(&baseline, &names)?));
        tracing::info!("drift monitoring on");
    }
    let audit_path =
        std::env::var("AUDIT_LOG").unwrap_or_else(|_| "audit/predictions.jsonl".into());
    let mut writer = None;
    if audit_path != "off" {
        let (sink, handle) = AuditSink::start(PathBuf::from(&audit_path), 65_536).await?;
        state.audit = Some(sink);
        writer = Some(handle);
        tracing::info!(path = %audit_path, "audit log on");
    }
    if let Ok(url) = std::env::var("REDIS_URL") {
        let client = redis::Client::open(url)?;
        state.redis = Some(redis::aio::ConnectionManager::new(client).await?);
        tracing::info!("feature cache on");
    }

    let addr = std::env::var("BIND").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "listening");
    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    if let Some(h) = writer {
        let _ = h.await; // all senders are gone once the server stops, so this flushes the log
    }
    Ok(())
}
