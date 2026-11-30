"""Ukur latensi API untuk Bagian 4.4 laporan.

Contoh: python scripts/benchmark_latency.py --url http://localhost:8000 --n 100 --csv data/splits/test.csv
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--csv", default="data/splits/test.csv")
ap.add_argument("--out", default="outputs/latency.json")
a = ap.parse_args()

texts = pd.read_csv(a.csv)["Customer Review"].dropna().astype(str).tolist()[: a.n]
requests.post(f"{a.url}/predict", json={"text": texts[0], "explain": False}, timeout=60)  # pemanasan
end_to_end, model_only = [], []
for t in texts:
    t0 = time.perf_counter()
    r = requests.post(f"{a.url}/predict", json={"text": t, "explain": False}, timeout=60).json()
    end_to_end.append((time.perf_counter() - t0) * 1000)
    model_only.append(r["latency_ms"])

def summ(x):
    x = sorted(x)
    return {"median_ms": round(statistics.median(x), 2), "p95_ms": round(x[int(0.95 * (len(x) - 1))], 2),
            "mean_ms": round(statistics.mean(x), 2)}

res = {"n_requests": len(texts), "end_to_end": summ(end_to_end), "model_only": summ(model_only)}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
