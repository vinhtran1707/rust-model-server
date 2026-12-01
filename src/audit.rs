//! Append-only audit log of every prediction, written as JSON Lines.
//!
//! Request handlers never touch the disk: they hand each record to a bounded channel and a background task writes
//! and flushes it. If the writer ever falls behind, records are counted as dropped (and exposed in `/metrics`)
//! instead of slowing down scoring.

use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

#[derive(Serialize)]
pub struct AuditRecord {
    pub ts_ms: u128,
    pub request_id: String,
    pub model_version: String,
    pub endpoint: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lead_id: Option<String>,
    pub input: serde_json::Value,
    pub probability: f64,
    pub raw_score: f64,
    pub reasons: Vec<(String, f64)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unknown_categories: Vec<String>,
    pub latency_us: u64,
}

#[derive(Clone)]
pub struct AuditSink {
    tx: mpsc::Sender<AuditRecord>,
    pub written: Arc<AtomicU64>,
    pub dropped: Arc<AtomicU64>,
}

pub fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

impl AuditSink {
    /// Start the background writer. Returns the sink and the writer's join handle (await it on shutdown to flush).
    pub async fn start(
        path: PathBuf,
        capacity: usize,
    ) -> std::io::Result<(Self, tokio::task::JoinHandle<()>)> {
        if let Some(dir) = path.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .await?;
        let (tx, mut rx) = mpsc::channel::<AuditRecord>(capacity);
        let written = Arc::new(AtomicU64::new(0));
        let w = written.clone();
        let handle = tokio::spawn(async move {
            let mut out = tokio::io::BufWriter::new(file);
            let mut tick = tokio::time::interval(Duration::from_millis(500));
            loop {
                tokio::select! {
                    rec = rx.recv() => match rec {
                        Some(r) => {
                            if let Ok(mut line) = serde_json::to_vec(&r) {
                                line.push(b'\n');
                                if out.write_all(&line).await.is_ok() { w.fetch_add(1, Relaxed); }
                            }
                        }
                        None => break,
                    },
                    _ = tick.tick() => { let _ = out.flush().await; }
                }
            }
            let _ = out.flush().await;
        });
        Ok((
            AuditSink {
                tx,
                written,
                dropped: Arc::new(AtomicU64::new(0)),
            },
            handle,
        ))
    }

    /// Never blocks: if the queue is full the record is dropped and counted.
    pub fn log(&self, r: AuditRecord) {
        if self.tx.try_send(r).is_err() {
            self.dropped.fetch_add(1, Relaxed);
        }
    }
}
