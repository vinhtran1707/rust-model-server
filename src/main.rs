use leadserve::{api, metrics::Metrics, model::Model};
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
    let model = Model::load(&dir.join("lightgbm_model.json"), &dir.join("features.json"))?;
    tracing::info!(
        trees = model.info.trees,
        features = model.num_features(),
        "model loaded"
    );
    let state = api::AppState {
        model: Arc::new(model),
        metrics: Arc::new(Metrics::default()),
    };
    let addr = std::env::var("BIND").unwrap_or_else(|_| "0.0.0.0:8080".into());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!(%addr, "listening");
    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
