"""REST API klasifikasi emosi ulasan (FastAPI). Jalankan: uvicorn api.main:app --port 8000"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.emotion_model import EmotionPredictor  # noqa: E402

MODEL_DIR = os.getenv("MODEL_DIR", "models/emotion-mt")
DB_PATH = os.getenv("DB_PATH", "data/predictions.db")
API_KEY = os.getenv("API_KEY", "")            # kosong = tanpa autentikasi (mode demo)
MAX_CHARS = int(os.getenv("MAX_CHARS", "2000"))
MAX_BATCH = int(os.getenv("MAX_BATCH", "500"))
LOG_TEXT = os.getenv("LOG_TEXT", "false").lower() == "true"   # default tidak menyimpan teks (privasi, W12)

STATE: dict = {}


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, text_hash TEXT, text TEXT, text_len INTEGER,
        emotion TEXT, confidence REAL, priority INTEGER, uncertain INTEGER, latency_ms REAL, model_version TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, prediction_id INTEGER, correct_emotion TEXT)""")
    return con


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    db().close()
    STATE["predictor"] = EmotionPredictor(MODEL_DIR)   # model dimuat sekali saat startup (W11)
    yield
    STATE.clear()


app = FastAPI(title="API Prioritas Ulasan E-Commerce", version="1.0.0",
              description="Klasifikasi emosi ulasan berbahasa Indonesia (transformer multi-task). Dokumentasi interaktif: /docs",
              lifespan=lifespan)


def check_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="API key tidak valid atau tidak dikirim (header X-API-Key).")


def _clean(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("Teks ulasan tidak boleh kosong.")
    if len(v) > MAX_CHARS:
        raise ValueError(f"Teks terlalu panjang (maksimal {MAX_CHARS} karakter).")
    return v


class PredictIn(BaseModel):
    text: str = Field(..., description="Teks ulasan", examples=["barang tidak sesuai, penjual tidak membalas chat"])
    explain: bool = Field(True, description="Sertakan kata-kata penentu (occlusion)")

    @field_validator("text")
    @classmethod
    def _v(cls, v): return _clean(v)


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    explain: bool = False

    @field_validator("texts")
    @classmethod
    def _v(cls, v):
        if len(v) > MAX_BATCH:
            raise ValueError(f"Maksimal {MAX_BATCH} ulasan per permintaan.")
        return [_clean(t) for t in v]


class FeedbackIn(BaseModel):
    prediction_id: int
    correct_emotion: str


def _log(con, text, r, latency_ms, version):
    cur = con.execute(
        "INSERT INTO predictions (ts, text_hash, text, text_len, emotion, confidence, priority, uncertain, latency_ms, model_version) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(), hashlib.sha256(text.encode()).hexdigest()[:16], text if LOG_TEXT else None,
         len(text), r["emotion"], r["confidence"], int(r["priority"]), int(r["uncertain"]), latency_ms, version))
    return cur.lastrowid


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in STATE}


@app.get("/model-info", dependencies=[Depends(check_key)])
def model_info():
    p = STATE["predictor"]
    return {**p.cfg, "n_params_m": round(p.n_params_m, 2), "device": str(p.device)}


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(inp: PredictIn):
    p = STATE["predictor"]
    t0 = time.perf_counter()
    r = p.predict([inp.text], explain=inp.explain)[0]
    latency = round((time.perf_counter() - t0) * 1000, 2)
    con = db()
    pid = _log(con, inp.text, r, latency, p.cfg.get("model_version"))
    con.commit(); con.close()
    return {"prediction_id": pid, **r, "latency_ms": latency, "model_version": p.cfg.get("model_version")}


@app.post("/predict/batch", dependencies=[Depends(check_key)])
def predict_batch(inp: BatchIn):
    p = STATE["predictor"]
    t0 = time.perf_counter()
    results = []
    for i in range(0, len(inp.texts), 32):
        results += p.predict(inp.texts[i:i + 32], explain=inp.explain)
    latency = round((time.perf_counter() - t0) * 1000, 2)
    con = db()
    per = latency / len(results)
    for t, r in zip(inp.texts, results):
        r["prediction_id"] = _log(con, t, r, per, p.cfg.get("model_version"))
    con.commit(); con.close()
    counts = {lab: sum(r["emotion"] == lab for r in results) for lab in p.labels}
    return {"n": len(results), "n_priority": sum(r["priority"] for r in results), "counts": counts,
            "latency_ms": latency, "model_version": p.cfg.get("model_version"), "results": results}


@app.post("/feedback", dependencies=[Depends(check_key)])
def feedback(inp: FeedbackIn):
    p = STATE["predictor"]
    if inp.correct_emotion not in p.labels:
        raise HTTPException(status_code=422, detail=f"Label harus salah satu dari {p.labels}.")
    con = db()
    if con.execute("SELECT 1 FROM predictions WHERE id=?", (inp.prediction_id,)).fetchone() is None:
        con.close(); raise HTTPException(status_code=404, detail="prediction_id tidak ditemukan.")
    con.execute("INSERT INTO feedback (ts, prediction_id, correct_emotion) VALUES (?,?,?)",
                (datetime.now(timezone.utc).isoformat(), inp.prediction_id, inp.correct_emotion))
    con.commit(); con.close()
    return {"status": "tersimpan"}


@app.get("/stats", dependencies=[Depends(check_key)])
def stats():
    """Ringkasan monitoring (W11): volume, latensi, distribusi emosi, tingkat ragu, akurasi dari feedback."""
    con = db()
    rows = con.execute("SELECT emotion, priority, uncertain, latency_ms FROM predictions").fetchall()
    fb = con.execute("SELECT p.emotion, f.correct_emotion FROM feedback f JOIN predictions p ON p.id=f.prediction_id").fetchall()
    con.close()
    if not rows:
        return {"n_predictions": 0}
    lat = np.array([r[3] for r in rows])
    emo = [r[0] for r in rows]
    return {"n_predictions": len(rows),
            "latency_ms_median": round(float(np.median(lat)), 2), "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "emotion_distribution": {e: emo.count(e) for e in sorted(set(emo))},
            "priority_rate": round(float(np.mean([r[1] for r in rows])), 4),
            "uncertain_rate": round(float(np.mean([r[2] for r in rows])), 4),
            "n_feedback": len(fb),
            "feedback_accuracy": round(float(np.mean([a == b for a, b in fb])), 4) if fb else None}
