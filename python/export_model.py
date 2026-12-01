"""Train the lead-scoring LightGBM model and export everything the Rust server needs.

Outputs (in model/):
  lightgbm_model.json   LightGBM's own JSON dump of the trees
  features.json         feature order, which are categorical, their category lists, display labels
  reference.json        sample leads with Python's probability and SHAP values, for parity tests
  drift_baseline.json   training distribution of every feature, binned, for PSI drift monitoring
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

LAKE = Path(sys.argv[1] if len(sys.argv) > 1 else "../fabric-lead-prioritization/lakehouse/Tables")
OUT = Path(__file__).resolve().parents[1] / "model"

CATEGORICAL = ["job", "marital", "education", "credit_default", "housing_loan", "personal_loan",
               "contact_channel", "call_month", "call_day_of_week", "previous_outcome"]
NUMERIC = ["age", "contacts_this_campaign", "days_since_previous_contact", "previous_contacts",
           "was_previously_contacted", "emp_var_rate", "cons_price_idx", "cons_conf_idx",
           "euribor_3m", "nr_employed"]
FEATURES = CATEGORICAL + NUMERIC
LABELS = {
    "job": "Job", "marital": "Marital status", "education": "Education",
    "credit_default": "Credit default", "housing_loan": "Housing loan",
    "personal_loan": "Personal loan", "contact_channel": "Contact channel",
    "call_month": "Call month", "call_day_of_week": "Call day",
    "previous_outcome": "Previous campaign outcome", "age": "Age",
    "contacts_this_campaign": "Contacts this campaign",
    "days_since_previous_contact": "Days since last contact",
    "previous_contacts": "Previous contacts", "was_previously_contacted": "Contacted before",
    "emp_var_rate": "Employment variation rate", "cons_price_idx": "Consumer price index",
    "cons_conf_idx": "Consumer confidence", "euribor_3m": "3-month Euribor rate",
    "nr_employed": "Employment level",
}
HOLDOUT_MONTHS = 2  # the newest months are held out and used as reference leads


def main() -> None:
    files = glob.glob(str(LAKE / "gold_lead_features" / "**" / "*.parquet"), recursive=True)
    df = pd.concat(pd.read_parquet(f) for f in files).sort_values("source_row_number")
    df["call_month_start"] = pd.to_datetime(df["call_month_start"])
    months = sorted(df["call_month_start"].unique())
    cutoff = months[-HOLDOUT_MONTHS]
    train, hold = df[df["call_month_start"] < cutoff], df[df["call_month_start"] >= cutoff]

    def frame(d: pd.DataFrame) -> pd.DataFrame:
        x = d[FEATURES].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=sorted(df[c].dropna().unique()))
        for c in NUMERIC:
            x[c] = x[c].astype(float)
        return x

    # Same settings as the challenger in fabric-lead-prioritization/src/leadscore/modeling.py
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=7, verbose=-1)
    model.fit(frame(train), train["converted"])
    booster = model.booster_

    OUT.mkdir(exist_ok=True)
    dump = booster.dump_model()
    (OUT / "lightgbm_model.json").write_text(json.dumps(dump))
    cats = {c: [str(v) for v in frame(train)[c].cat.categories] for c in CATEGORICAL}
    (OUT / "features.json").write_text(json.dumps({
        "features": FEATURES, "categorical": CATEGORICAL, "categories": cats, "labels": LABELS,
        "trained_through": str(pd.Timestamp(cutoff).date()), "train_rows": int(len(train)),
    }, indent=2))

    # Drift baseline: how each feature was distributed in training, in the same bins the server uses.
    # Numeric: decile edges; a value falls in bin = number of edges strictly below it. Missing gets the last bin.
    tr = frame(train)
    baseline = []
    for c in FEATURES:
        if c in CATEGORICAL:
            codes = tr[c].cat.codes.to_numpy()  # -1 = missing
            k = len(tr[c].cat.categories)
            counts = np.bincount(np.where(codes < 0, k, codes), minlength=k + 1)
            baseline.append({"feature": c, "kind": "categorical", "bins": [str(v) for v in tr[c].cat.categories] + ["(missing)"],
                             "expected": (counts / counts.sum()).tolist()})
        else:
            v = tr[c].to_numpy(dtype=float)
            ok = v[~np.isnan(v)]
            edges = np.unique(np.quantile(ok, np.linspace(0.1, 0.9, 9)))
            idx = np.where(np.isnan(v), len(edges) + 1, np.searchsorted(edges, np.nan_to_num(v), side="left"))
            counts = np.bincount(idx, minlength=len(edges) + 2)
            baseline.append({"feature": c, "kind": "numeric", "edges": edges.tolist(),
                             "expected": (counts / counts.sum()).tolist()})
    (OUT / "drift_baseline.json").write_text(json.dumps({"rows": int(len(train)), "features": baseline}, indent=1))

    # Reference leads: held-out months plus some rows with missing values, so edge cases are tested
    ref = hold.sample(n=min(400, len(hold)), random_state=1)
    edge = ref.head(20).copy()
    edge.loc[edge.index[:10], "days_since_previous_contact"] = np.nan
    edge.loc[edge.index[10:], "job"] = None
    ref = pd.concat([ref, edge])
    x = frame(ref)
    prob = booster.predict(x)
    raw = booster.predict(x, raw_score=True)
    contrib = booster.predict(x, pred_contrib=True)
    rows = []
    for i in range(len(ref)):
        lead = {}
        for c in FEATURES:
            v = ref.iloc[i][c]
            lead[c] = None if pd.isna(v) else (str(v) if c in CATEGORICAL else float(v))
        rows.append({"lead": lead, "probability": float(prob[i]), "raw_score": float(raw[i]),
                     "shap": [float(v) for v in contrib[i, :-1]], "expected_value": float(contrib[i, -1]),
                     "converted": int(ref.iloc[i]["converted"])})
    (OUT / "reference.json").write_text(json.dumps(rows))

    from sklearn.metrics import roc_auc_score
    print(f"trained on {len(train):,} calls before {pd.Timestamp(cutoff).date()}, "
          f"{booster.num_trees()} trees, holdout AUC {roc_auc_score(hold['converted'], booster.predict(frame(hold))):.3f}, "
          f"{len(rows)} reference leads")


if __name__ == "__main__":
    main()
