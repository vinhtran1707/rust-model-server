pub mod api;
pub mod audit;
pub mod drift;
pub mod metrics;
pub mod model;

/// Short content hash of the model file, so every audit record names the exact model that produced it.
pub fn model_version(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let d = Sha256::digest(bytes);
    d.iter().take(6).map(|b| format!("{b:02x}")).collect()
}
