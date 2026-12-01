//! LightGBM tree ensemble evaluated natively in Rust, with exact TreeSHAP.
//!
//! The model is loaded from LightGBM's own JSON dump (`booster.dump_model()`), flattened into
//! contiguous arrays, and evaluated without allocating on the hot path. Split rules, missing-value
//! handling, and TreeSHAP follow LightGBM's C++ implementation so results match Python to ~1e-12.

use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("could not read model file: {0}")]
    Io(#[from] std::io::Error),
    #[error("could not parse model JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported model: {0}")]
    Unsupported(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Missing {
    None,
    Zero,
    NaN,
}

/// One split node. Children are indices into the tree's node array; leaves are encoded as `!leaf_index`.
#[derive(Clone, Debug)]
struct Split {
    feature: u32,
    threshold: f64,
    /// Bitset of categories that go left; empty for numeric splits.
    cat_bits: u64,
    categorical: bool,
    default_left: bool,
    missing: Missing,
    left: i32,
    right: i32,
    count: f64,
}

#[derive(Clone, Debug)]
struct Tree {
    splits: Vec<Split>,
    leaf_value: Vec<f64>,
    leaf_count: Vec<f64>,
    max_depth: usize,
}

const K_ZERO_THRESHOLD: f64 = 1e-35;

impl Tree {
    #[inline(always)]
    fn decide(&self, s: &Split, fval: f64) -> i32 {
        if s.categorical {
            // LightGBM CategoricalDecision: NaN and negative values go right.
            if fval.is_nan() || fval < 0.0 {
                return s.right;
            }
            let c = fval as u32;
            if c < 64 && (s.cat_bits >> c) & 1 == 1 {
                s.left
            } else {
                s.right
            }
        } else {
            // LightGBM NumericalDecision
            let mut v = fval;
            if v.is_nan() && s.missing != Missing::NaN {
                v = 0.0;
            }
            if (s.missing == Missing::Zero && v.abs() <= K_ZERO_THRESHOLD)
                || (s.missing == Missing::NaN && v.is_nan())
            {
                return if s.default_left { s.left } else { s.right };
            }
            if v <= s.threshold {
                s.left
            } else {
                s.right
            }
        }
    }

    #[inline(always)]
    fn predict(&self, x: &[f64]) -> f64 {
        if self.splits.is_empty() {
            return self.leaf_value[0];
        }
        let mut node: i32 = 0;
        while node >= 0 {
            let s = &self.splits[node as usize];
            node = self.decide(s, x[s.feature as usize]);
        }
        self.leaf_value[(!node) as usize]
    }

    fn count(&self, node: i32) -> f64 {
        if node >= 0 {
            self.splits[node as usize].count
        } else {
            self.leaf_count[(!node) as usize]
        }
    }

    fn expected_value(&self) -> f64 {
        if self.splits.is_empty() {
            return self.leaf_value[0];
        }
        let total = self.splits[0].count;
        self.leaf_value
            .iter()
            .zip(&self.leaf_count)
            .map(|(v, c)| v * c / total)
            .sum()
    }
}

/// One step on the TreeSHAP path. Public only so callers can keep a reusable scratch buffer.
#[derive(Clone, Copy, Default, Debug)]
pub struct PathElement {
    feature: i32,
    zero_fraction: f64,
    one_fraction: f64,
    pweight: f64,
}

fn extend_path(p: &mut [PathElement], depth: usize, zero: f64, one: f64, feature: i32) {
    p[depth] = PathElement {
        feature,
        zero_fraction: zero,
        one_fraction: one,
        pweight: if depth == 0 { 1.0 } else { 0.0 },
    };
    for i in (0..depth).rev() {
        p[i + 1].pweight += one * p[i].pweight * (i as f64 + 1.0) / (depth as f64 + 1.0);
        p[i].pweight = zero * p[i].pweight * (depth - i) as f64 / (depth as f64 + 1.0);
    }
}

fn unwind_path(p: &mut [PathElement], depth: usize, index: usize) {
    let one = p[index].one_fraction;
    let zero = p[index].zero_fraction;
    let mut next = p[depth].pweight;
    for i in (0..depth).rev() {
        if one != 0.0 {
            let tmp = p[i].pweight;
            p[i].pweight = next * (depth as f64 + 1.0) / ((i as f64 + 1.0) * one);
            next = tmp - p[i].pweight * zero * (depth - i) as f64 / (depth as f64 + 1.0);
        } else {
            p[i].pweight = p[i].pweight * (depth as f64 + 1.0) / (zero * (depth - i) as f64);
        }
    }
    for i in index..depth {
        p[i].feature = p[i + 1].feature;
        p[i].zero_fraction = p[i + 1].zero_fraction;
        p[i].one_fraction = p[i + 1].one_fraction;
    }
}

fn unwound_path_sum(p: &[PathElement], depth: usize, index: usize) -> f64 {
    let one = p[index].one_fraction;
    let zero = p[index].zero_fraction;
    let mut next = p[depth].pweight;
    let mut total = 0.0;
    for i in (0..depth).rev() {
        if one != 0.0 {
            let tmp = next * (depth as f64 + 1.0) / ((i as f64 + 1.0) * one);
            total += tmp;
            next = p[i].pweight - tmp * zero * ((depth - i) as f64 / (depth as f64 + 1.0));
        } else {
            total += (p[i].pweight / zero) / ((depth - i) as f64 / (depth as f64 + 1.0));
        }
    }
    total
}

impl Tree {
    /// Port of LightGBM's `Tree::TreeSHAP`. `buf` holds every path segment; `off` is where this call's segment starts.
    #[allow(clippy::too_many_arguments)]
    fn tree_shap(
        &self,
        x: &[f64],
        phi: &mut [f64],
        node: i32,
        mut depth: usize,
        buf: &mut [PathElement],
        parent_off: usize,
        zero: f64,
        one: f64,
        feature: i32,
    ) {
        let off = parent_off + depth;
        if depth > 0 {
            buf.copy_within(parent_off..parent_off + depth, off);
        }
        extend_path(&mut buf[off..], depth, zero, one, feature);
        if node < 0 {
            let leaf = self.leaf_value[(!node) as usize];
            let path = &buf[off..];
            for i in 1..=depth {
                let w = unwound_path_sum(path, depth, i);
                let el = path[i];
                phi[el.feature as usize] += w * (el.one_fraction - el.zero_fraction) * leaf;
            }
            return;
        }
        let s = &self.splits[node as usize];
        let hot = self.decide(s, x[s.feature as usize]);
        let cold = if hot == s.left { s.right } else { s.left };
        let w = s.count;
        let hot_zero = self.count(hot) / w;
        let cold_zero = self.count(cold) / w;
        let mut in_zero = 1.0;
        let mut in_one = 1.0;
        let sf = s.feature as i32;
        let found = (0..=depth).find(|&k| buf[off + k].feature == sf);
        if let Some(k) = found {
            in_zero = buf[off + k].zero_fraction;
            in_one = buf[off + k].one_fraction;
            unwind_path(&mut buf[off..], depth, k);
            depth -= 1;
        }
        self.tree_shap(
            x,
            phi,
            hot,
            depth + 1,
            buf,
            off,
            hot_zero * in_zero,
            in_one,
            sf,
        );
        self.tree_shap(
            x,
            phi,
            cold,
            depth + 1,
            buf,
            off,
            cold_zero * in_zero,
            0.0,
            sf,
        );
    }
}

#[derive(Deserialize)]
struct FeatureSpec {
    features: Vec<String>,
    categorical: Vec<String>,
    labels: HashMap<String, String>,
    #[serde(default)]
    trained_through: Option<String>,
    #[serde(default)]
    train_rows: Option<u64>,
}

/// A lead's raw input value before encoding.
#[derive(Clone, Debug)]
pub enum RawValue {
    Missing,
    Number(f64),
    Text(String),
}

/// What the server knows about each input column.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FeatureInfo {
    pub name: String,
    pub label: String,
    pub categorical: bool,
    pub categories: Vec<String>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelInfo {
    pub trees: usize,
    pub features: Vec<FeatureInfo>,
    pub trained_through: Option<String>,
    pub train_rows: Option<u64>,
    pub base_value: f64,
}

pub struct Model {
    trees: Vec<Tree>,
    pub info: ModelInfo,
    cat_index: Vec<Option<HashMap<String, u32>>>,
    max_path: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Contribution {
    pub feature: String,
    pub label: String,
    pub value: serde_json::Value,
    /// Change in log-odds caused by this feature's value, relative to the average lead.
    pub impact: f64,
}

#[derive(Clone, Debug)]
pub struct Explanation {
    pub raw_score: f64,
    pub probability: f64,
    pub base_value: f64,
    pub shap: Vec<f64>,
}

#[inline(always)]
pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn parse_node(v: &Value, tree: &mut Tree, depth: usize) -> Result<i32, ModelError> {
    tree.max_depth = tree.max_depth.max(depth);
    if let Some(leaf) = v.get("leaf_index") {
        let idx = leaf.as_u64().unwrap_or(0) as usize;
        if tree.leaf_value.len() <= idx {
            tree.leaf_value.resize(idx + 1, 0.0);
            tree.leaf_count.resize(idx + 1, 0.0);
        }
        tree.leaf_value[idx] = v["leaf_value"].as_f64().unwrap_or(0.0);
        tree.leaf_count[idx] = v["leaf_count"].as_f64().unwrap_or(0.0);
        return Ok(!(idx as i32));
    }
    let id = tree.splits.len();
    let categorical = v["decision_type"] == "==";
    let missing = match v["missing_type"].as_str().unwrap_or("None") {
        "Zero" => Missing::Zero,
        "NaN" => Missing::NaN,
        _ => Missing::None,
    };
    let (threshold, cat_bits) = if categorical {
        let s = v["threshold"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v["threshold"].to_string());
        let mut bits = 0u64;
        for part in s.split("||") {
            let c: u32 = part
                .trim()
                .parse()
                .map_err(|_| ModelError::Unsupported(format!("category threshold {s}")))?;
            if c >= 64 {
                return Err(ModelError::Unsupported(
                    "more than 64 categories in one feature".into(),
                ));
            }
            bits |= 1 << c;
        }
        (0.0, bits)
    } else {
        (
            v["threshold"]
                .as_f64()
                .ok_or_else(|| ModelError::Unsupported("numeric threshold".into()))?,
            0,
        )
    };
    tree.splits.push(Split {
        feature: v["split_feature"].as_u64().unwrap_or(0) as u32,
        threshold,
        cat_bits,
        categorical,
        default_left: v["default_left"].as_bool().unwrap_or(false),
        missing,
        left: 0,
        right: 0,
        count: v["internal_count"].as_f64().unwrap_or(0.0),
    });
    let l = parse_node(&v["left_child"], tree, depth + 1)?;
    let r = parse_node(&v["right_child"], tree, depth + 1)?;
    tree.splits[id].left = l;
    tree.splits[id].right = r;
    Ok(id as i32)
}

impl Model {
    pub fn load(model_json: &Path, features_json: &Path) -> Result<Self, ModelError> {
        let dump: Value = serde_json::from_str(&std::fs::read_to_string(model_json)?)?;
        let spec: FeatureSpec = serde_json::from_str(&std::fs::read_to_string(features_json)?)?;
        if dump["objective"]
            .as_str()
            .map(|o| !o.starts_with("binary"))
            .unwrap_or(true)
        {
            return Err(ModelError::Unsupported(
                "only binary objectives are supported".into(),
            ));
        }
        if dump["num_tree_per_iteration"].as_u64() != Some(1) {
            return Err(ModelError::Unsupported(
                "multiclass models are not supported".into(),
            ));
        }
        let names: Vec<String> = serde_json::from_value(dump["feature_names"].clone())?;
        if names != spec.features {
            return Err(ModelError::Unsupported(
                "feature order in features.json does not match the model".into(),
            ));
        }
        // LightGBM stores pandas category lists in the dump; the index in that list is the encoded value.
        let pandas_cats: Vec<Vec<Value>> =
            serde_json::from_value(dump["pandas_categorical"].clone()).unwrap_or_default();
        let mut cat_index = vec![None; names.len()];
        let mut features = Vec::with_capacity(names.len());
        let mut ci = 0;
        for (i, n) in names.iter().enumerate() {
            let is_cat = spec.categorical.contains(n);
            let mut cats = Vec::new();
            if is_cat {
                let list = pandas_cats
                    .get(ci)
                    .ok_or_else(|| ModelError::Unsupported(format!("no categories for {n}")))?;
                cats = list
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| v.to_string())
                    })
                    .collect();
                cat_index[i] = Some(
                    cats.iter()
                        .enumerate()
                        .map(|(k, c)| (c.clone(), k as u32))
                        .collect(),
                );
                ci += 1;
            }
            features.push(FeatureInfo {
                name: n.clone(),
                label: spec.labels.get(n).cloned().unwrap_or_else(|| n.clone()),
                categorical: is_cat,
                categories: cats,
            });
        }
        let mut trees = Vec::new();
        for ti in dump["tree_info"]
            .as_array()
            .ok_or_else(|| ModelError::Unsupported("no trees".into()))?
        {
            let mut t = Tree {
                splits: Vec::new(),
                leaf_value: Vec::new(),
                leaf_count: Vec::new(),
                max_depth: 0,
            };
            parse_node(&ti["tree_structure"], &mut t, 0)?;
            trees.push(t);
        }
        let max_depth = trees.iter().map(|t| t.max_depth).max().unwrap_or(0);
        let base_value = trees.iter().map(Tree::expected_value).sum();
        Ok(Model {
            trees,
            info: ModelInfo {
                trees: 0,
                features,
                trained_through: spec.trained_through,
                train_rows: spec.train_rows,
                base_value,
            },
            cat_index,
            max_path: (max_depth + 2) * (max_depth + 3) / 2,
        })
        .map(|mut m| {
            m.info.trees = m.trees.len();
            m
        })
    }

    pub fn num_features(&self) -> usize {
        self.info.features.len()
    }

    /// Encode raw values into the numeric vector the trees expect. Unknown categories become missing.
    pub fn encode(&self, raw: &[RawValue], out: &mut [f64], unknown: &mut Vec<String>) {
        for (i, v) in raw.iter().enumerate() {
            out[i] = match (v, &self.cat_index[i]) {
                (RawValue::Missing, _) => f64::NAN,
                (RawValue::Text(s), Some(map)) => match map.get(s) {
                    Some(&k) => k as f64,
                    None => {
                        unknown.push(self.info.features[i].name.clone());
                        f64::NAN
                    }
                },
                (RawValue::Number(n), Some(_)) => *n,
                (RawValue::Number(n), None) => *n,
                (RawValue::Text(s), None) => s.parse().unwrap_or(f64::NAN),
            };
        }
    }

    /// Raw log-odds. No allocation.
    #[inline]
    pub fn raw_score(&self, x: &[f64]) -> f64 {
        self.trees.iter().map(|t| t.predict(x)).sum()
    }

    pub fn probability(&self, x: &[f64]) -> f64 {
        sigmoid(self.raw_score(x))
    }

    /// Exact TreeSHAP values in log-odds, one per feature. `buf` is reusable scratch space.
    pub fn shap_into(&self, x: &[f64], phi: &mut [f64], buf: &mut Vec<PathElement>) {
        phi.iter_mut().for_each(|p| *p = 0.0);
        if buf.len() < self.max_path {
            buf.resize(self.max_path, PathElement::default());
        }
        for t in &self.trees {
            if !t.splits.is_empty() {
                t.tree_shap(x, phi, 0, 0, buf, 0, 1.0, 1.0, -1);
            }
        }
    }

    pub fn explain(&self, x: &[f64]) -> Explanation {
        let mut phi = vec![0.0; self.num_features()];
        let mut buf = Vec::new();
        self.shap_into(x, &mut phi, &mut buf);
        let raw = self.raw_score(x);
        Explanation {
            raw_score: raw,
            probability: sigmoid(raw),
            base_value: self.info.base_value,
            shap: phi,
        }
    }
}
