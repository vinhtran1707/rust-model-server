//! The Rust model must reproduce Python LightGBM exactly: same probability and same SHAP values.

use leadserve::model::{Model, RawValue};
use serde_json::Value;
use std::path::Path;

fn load() -> Model {
    Model::load(
        Path::new("model/lightgbm_model.json"),
        Path::new("model/features.json"),
    )
    .expect("model loads")
}

fn raw_of(model: &Model, lead: &serde_json::Map<String, Value>) -> Vec<RawValue> {
    model
        .info
        .features
        .iter()
        .map(|f| match lead.get(&f.name) {
            None | Some(Value::Null) => RawValue::Missing,
            Some(Value::Number(n)) => RawValue::Number(n.as_f64().unwrap()),
            Some(Value::String(s)) => RawValue::Text(s.clone()),
            Some(v) => panic!("unexpected {v}"),
        })
        .collect()
}

#[test]
fn probabilities_and_shap_match_python() {
    let model = load();
    let refs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string("model/reference.json").unwrap()).unwrap();
    assert!(refs.len() > 300);
    let (mut worst_p, mut worst_s, mut worst_e) = (0f64, 0f64, 0f64);
    let mut x = vec![0.0; model.num_features()];
    for r in &refs {
        let raw = raw_of(&model, r["lead"].as_object().unwrap());
        let mut unknown = Vec::new();
        model.encode(&raw, &mut x, &mut unknown);
        let e = model.explain(&x);
        worst_p = worst_p.max((e.probability - r["probability"].as_f64().unwrap()).abs());
        for (a, b) in e.shap.iter().zip(r["shap"].as_array().unwrap()) {
            worst_s = worst_s.max((a - b.as_f64().unwrap()).abs());
        }
        worst_e = worst_e.max((e.base_value - r["expected_value"].as_f64().unwrap()).abs());
        // SHAP values plus the base value add back up to the raw score
        let total: f64 = e.base_value + e.shap.iter().sum::<f64>();
        assert!(
            (total - e.raw_score).abs() < 1e-9,
            "additivity broke: {total} vs {}",
            e.raw_score
        );
    }
    println!("worst |prob diff| {worst_p:e}, worst |shap diff| {worst_s:e}, worst |base diff| {worst_e:e}");
    assert!(
        worst_p < 1e-9,
        "probability differs from Python by {worst_p}"
    );
    assert!(worst_s < 1e-8, "SHAP differs from Python by {worst_s}");
    assert!(
        worst_e < 1e-8,
        "base value differs from Python by {worst_e}"
    );
}

#[test]
fn unknown_category_is_scored_as_missing() {
    let model = load();
    let mut raw: Vec<RawValue> = vec![RawValue::Missing; model.num_features()];
    raw[0] = RawValue::Text("astronaut".into());
    let mut x = vec![0.0; model.num_features()];
    let mut unknown = Vec::new();
    model.encode(&raw, &mut x, &mut unknown);
    assert_eq!(unknown, vec!["job".to_string()]);
    assert!(x[0].is_nan());
    let p = model.probability(&x);
    assert!(p > 0.0 && p < 1.0);
}
