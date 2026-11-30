"""Fixture: model BERT mini acak + tokenizer kecil, agar tes berjalan di CI tanpa mengunduh model pretrained."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORDS = ("barang bagus sekali kecewa lambat marah takut senang suka sedih tidak sesuai penjual "
         "pengiriman cepat rusak puas mantap jelek palsu").split()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from src.emotion_model import MultiTaskBert
    d = tmp_path_factory.mktemp("tiny_model")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS + list("abcdefghijklmnopqrstuvwxyz") + [",", ".", "!", "?"]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast.from_pretrained(str(d))
    tok.save_pretrained(str(d))
    torch.manual_seed(0)
    enc = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=64, max_position_embeddings=128))
    enc.config.save_pretrained(str(d))
    torch.save(MultiTaskBert(enc).state_dict(), d / "model.pt")
    (d / "config_app.json").write_text(json.dumps({
        "model_version": "test", "base_model": "tiny-test", "labels": ["Anger", "Fear", "Happy", "Love", "Sadness"],
        "priority_labels": ["Anger", "Fear"], "max_len": 64, "priority_threshold": 0.4, "uncertain_threshold": 0.5}))
    return d


@pytest.fixture()
def client(tiny_model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tiny_model_dir))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "pred.db"))
    import importlib
    import api.main as main
    importlib.reload(main)
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope="session")
def live_api(tiny_model_dir, tmp_path_factory):
    """API sungguhan (uvicorn) untuk tes antarmuka Streamlit."""
    port = _free_port()
    env = {**os.environ, "MODEL_DIR": str(tiny_model_dir), "DB_PATH": str(tmp_path_factory.mktemp("db") / "p.db")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port)], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import requests
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                break
        except requests.RequestException:
            time.sleep(0.5)
    yield f"http://127.0.0.1:{port}"
    proc.terminate(); proc.wait(timeout=10)
