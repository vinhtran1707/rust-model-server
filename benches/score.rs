//! Latency of the model itself: plain score vs score plus SHAP reasons, on real held-out leads.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use leadserve::api::score_one;
use leadserve::model::{Model, RawValue};
use serde_json::Value;
use std::path::Path;

fn bench(c: &mut Criterion) {
    let model = Model::load(
        Path::new("model/lightgbm_model.json"),
        Path::new("model/features.json"),
    )
    .unwrap();
    let refs: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string("model/reference.json").unwrap()).unwrap();
    let leads: Vec<_> = refs
        .iter()
        .map(|r| r["lead"].as_object().unwrap().clone())
        .collect();
    let encoded: Vec<Vec<f64>> = leads
        .iter()
        .map(|l| {
            let raw: Vec<RawValue> = model
                .info
                .features
                .iter()
                .map(|f| match l.get(&f.name) {
                    Some(Value::Number(n)) => RawValue::Number(n.as_f64().unwrap()),
                    Some(Value::String(s)) => RawValue::Text(s.clone()),
                    _ => RawValue::Missing,
                })
                .collect();
            let mut x = vec![0.0; model.num_features()];
            model.encode(&raw, &mut x, &mut Vec::new());
            x
        })
        .collect();
    let mut i = 0;
    c.bench_function("model_only_300_trees", |b| {
        b.iter(|| {
            i = (i + 1) % encoded.len();
            black_box(model.raw_score(&encoded[i]))
        })
    });
    c.bench_function("score_only", |b| {
        b.iter(|| {
            i = (i + 1) % leads.len();
            black_box(score_one(&model, &leads[i], 0, None).unwrap())
        })
    });
    c.bench_function("score_with_top3_reasons", |b| {
        b.iter(|| {
            i = (i + 1) % leads.len();
            black_box(score_one(&model, &leads[i], 3, None).unwrap())
        })
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
