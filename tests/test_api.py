"""Tes fungsional API (bahan Bagian 4.4 laporan)."""
import importlib

from fastapi.testclient import TestClient

LABELS = {"Anger", "Fear", "Happy", "Love", "Sadness"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model-info").json()
    assert r["labels"] == ["Anger", "Fear", "Happy", "Love", "Sadness"] and r["n_params_m"] > 0


def test_predict_normal(client):
    r = client.post("/predict", json={"text": "barang rusak dan penjual tidak membalas, kecewa sekali"})
    assert r.status_code == 200
    b = r.json()
    assert b["emotion"] in LABELS
    assert abs(sum(b["probabilities"].values()) - 1) < 1e-3
    assert isinstance(b["priority"], bool) and isinstance(b["uncertain"], bool)
    assert b["latency_ms"] >= 0 and b["prediction_id"] >= 1


def test_predict_explain_returns_words_from_input(client):
    text = "barang bagus sekali pengiriman cepat"
    b = client.post("/predict", json={"text": text, "explain": True}).json()
    assert all(t["word"] in text.split() for t in b["top_tokens"])


def test_normalization_consistent_with_notebook():
    from src.emotion_model import normalize
    assert normalize("  BAGUSSSS  bangeeet!!! https://x.co ") == "baguss bangeet!!"


def test_predict_empty_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_predict_whitespace_rejected(client):
    assert client.post("/predict", json={"text": "   \n  "}).status_code == 422


def test_predict_too_long_rejected(client):
    assert client.post("/predict", json={"text": "a" * 2001}).status_code == 422


def test_predict_emoji_and_mixed_language(client):
    for t in ["👍👍", "barangnya good banget, recommended seller"]:
        assert client.post("/predict", json={"text": t}).status_code == 200


def test_batch(client):
    r = client.post("/predict/batch", json={"texts": ["bagus", "kecewa", "takut palsu"]}).json()
    assert r["n"] == 3 and sum(r["counts"].values()) == 3 and len(r["results"]) == 3


def test_batch_empty_rejected(client):
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422


def test_batch_with_empty_item_rejected(client):
    assert client.post("/predict/batch", json={"texts": ["bagus", " "]}).status_code == 422


def test_batch_too_large_rejected(client):
    assert client.post("/predict/batch", json={"texts": ["bagus"] * 501}).status_code == 422


def test_feedback_and_stats(client):
    pid = client.post("/predict", json={"text": "barang bagus"}).json()["prediction_id"]
    assert client.post("/feedback", json={"prediction_id": pid, "correct_emotion": "Happy"}).status_code == 200
    assert client.post("/feedback", json={"prediction_id": 99999, "correct_emotion": "Happy"}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": pid, "correct_emotion": "Bingung"}).status_code == 422
    s = client.get("/stats").json()
    assert s["n_predictions"] >= 1 and s["n_feedback"] == 1 and "latency_ms_p95" in s


def test_text_not_stored_by_default(client, tmp_path):
    import sqlite3
    import os
    client.post("/predict", json={"text": "rahasia pembeli"})
    con = sqlite3.connect(os.environ["DB_PATH"])
    assert con.execute("SELECT COUNT(*) FROM predictions WHERE text IS NOT NULL").fetchone()[0] == 0


def test_api_key_enforced(tiny_model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tiny_model_dir))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "k.db"))
    monkeypatch.setenv("API_KEY", "rahasia")
    import api.main as main
    importlib.reload(main)
    with TestClient(main.app) as c:
        assert c.post("/predict", json={"text": "bagus"}).status_code == 401
        assert c.post("/predict", json={"text": "bagus"}, headers={"X-API-Key": "rahasia"}).status_code == 200
        assert c.get("/health").status_code == 200   # health tetap terbuka untuk healthcheck
    monkeypatch.delenv("API_KEY")
    importlib.reload(main)
