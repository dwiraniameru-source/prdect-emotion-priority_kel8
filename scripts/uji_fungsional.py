"""Uji fungsional skenario terhadap API yang sedang berjalan; hasil berupa tabel Markdown untuk Bagian 4.4.

Contoh: python scripts/uji_fungsional.py --url http://localhost:8000
"""
import argparse
from pathlib import Path

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--out", default="outputs/uji_fungsional.md")
a = ap.parse_args()

S = [
    ("Ulasan normal (negatif)", "POST", "/predict", {"text": "barang rusak, penjual tidak membalas chat"}, 200),
    ("Ulasan normal (positif)", "POST", "/predict", {"text": "barang bagus, pengiriman cepat, mantap"}, 200),
    ("Input kosong", "POST", "/predict", {"text": ""}, 422),
    ("Hanya spasi", "POST", "/predict", {"text": "    "}, 422),
    ("Teks sangat panjang (>2000 karakter)", "POST", "/predict", {"text": "bagus " * 500}, 422),
    ("Hanya emoji", "POST", "/predict", {"text": "👍👍👍"}, 200),
    ("Bahasa campuran", "POST", "/predict", {"text": "barangnya good banget, recommended seller"}, 200),
    ("Huruf berulang dan URL", "POST", "/predict", {"text": "KECEWAAAA bgt https://toko.id"}, 200),
    ("Batch 3 ulasan", "POST", "/predict/batch", {"texts": ["bagus", "kecewa", "takut palsu"]}, 200),
    ("Batch kosong", "POST", "/predict/batch", {"texts": []}, 422),
    ("Batch > 500 ulasan", "POST", "/predict/batch", {"texts": ["bagus"] * 501}, 422),
    ("Feedback ke ID yang tidak ada", "POST", "/feedback", {"prediction_id": 10**9, "correct_emotion": "Happy"}, 404),
    ("Health check", "GET", "/health", None, 200),
]
rows = ["| No | Skenario | Diharapkan | Hasil | Status |", "|---|---|---|---|---|"]
ok_all = True
for i, (name, m, path, body, exp) in enumerate(S, 1):
    r = requests.request(m, a.url + path, json=body, timeout=120)
    ok = r.status_code == exp; ok_all &= ok
    rows.append(f"| {i} | {name} | HTTP {exp} | HTTP {r.status_code} | {'Lulus' if ok else 'GAGAL'} |")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("\n".join(rows) + "\n", encoding="utf-8")
print("\n".join(rows)); print("\nSEMUA LULUS" if ok_all else "\nADA YANG GAGAL")
