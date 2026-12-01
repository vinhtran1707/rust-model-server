"""Load every lead's features into Redis so the server can score by lead ID.

Each lead is stored as JSON under `lead:{lead_id}`, in the same shape `/score` accepts.
Usage: python3 python/load_redis.py [lakehouse Tables dir] [redis url]
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import pandas as pd
import redis

sys.path.insert(0, str(Path(__file__).parent))
from export_model import CATEGORICAL, FEATURES  # noqa: E402

LAKE = Path(sys.argv[1] if len(sys.argv) > 1 else "../fabric-lead-prioritization/lakehouse/Tables")
URL = sys.argv[2] if len(sys.argv) > 2 else "redis://127.0.0.1:6379"


def main() -> None:
    files = glob.glob(str(LAKE / "gold_lead_features" / "**" / "*.parquet"), recursive=True)
    df = pd.concat(pd.read_parquet(f) for f in files)
    r = redis.Redis.from_url(URL)
    t = time.perf_counter()
    pipe = r.pipeline(transaction=False)
    for i, row in enumerate(df[["lead_id", *FEATURES]].itertuples(index=False)):
        rec = row._asdict()
        lead_id = rec.pop("lead_id")
        lead = {k: (None if pd.isna(v) else (str(v) if k in CATEGORICAL else float(v))) for k, v in rec.items()}
        pipe.set(f"lead:{lead_id}", json.dumps(lead))
        if i % 5000 == 4999:
            pipe.execute()
    pipe.execute()
    print(f"loaded {len(df):,} leads into {URL} in {time.perf_counter() - t:.1f}s, e.g. lead:{df['lead_id'].iloc[0]}")


if __name__ == "__main__":
    main()
