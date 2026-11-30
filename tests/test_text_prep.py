"""Pra-proses teks per backbone: harus identik dengan notebook dan dibaca dari config_app.json."""
import json
import shutil

import numpy as np
import pytest

from src.emotion_model import EmotionPredictor, TEXT_PREP, normalize, prep_indobertweet


def test_prep_indobertweet_sesuai_kartu_model():
    out = prep_indobertweet("Barang ORI 👍 cek https://contoh.com @TokoABC")
    assert out.startswith("barang ori")
    assert "@USER" in out and "tokoabc" not in out
    assert "HTTPURL" in out and "contoh.com" not in out
    assert ":thumbs_up:" in out and "👍" not in out


def test_prep_none_tidak_mengubah_teks():
    assert TEXT_PREP["none"]("barang bagus 👍") == "barang bagus 👍"


def _copy_with_prep(src, dst, prep):
    shutil.copytree(src, dst)
    cfg = json.loads((dst / "config_app.json").read_text())
    if prep is None:
        cfg.pop("text_prep", None)
    else:
        cfg["text_prep"] = prep
    (dst / "config_app.json").write_text(json.dumps(cfg))
    return dst


def test_predictor_tanpa_text_prep_kompatibel_mundur(tiny_model_dir, tmp_path):
    d = _copy_with_prep(tiny_model_dir, tmp_path / "m", None)
    p = EmotionPredictor(d, device="cpu")
    assert p.prep("x 👍") == "x 👍"


def test_predictor_memakai_prep_dari_config(tiny_model_dir, tmp_path):
    d = _copy_with_prep(tiny_model_dir, tmp_path / "m", "indobertweet")
    p = EmotionPredictor(d, device="cpu")
    seen = []
    orig_tok = p.tokenizer
    p.tokenizer = lambda texts, **kw: (seen.extend(texts), orig_tok(texts, **kw))[1]
    r = p.predict(["Barang bagus 👍 @penjual"])[0]
    assert seen == [prep_indobertweet(normalize("Barang bagus 👍 @penjual"))]
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3


def test_prep_mengubah_input_model(tiny_model_dir, tmp_path):
    p_none = EmotionPredictor(_copy_with_prep(tiny_model_dir, tmp_path / "a", "none"), device="cpu")
    p_tw = EmotionPredictor(_copy_with_prep(tiny_model_dir, tmp_path / "b", "indobertweet"), device="cpu")
    teks = ["kecewa @penjual barang rusak"]
    assert not np.allclose(p_none._probs(teks), p_tw._probs(teks))


def test_text_prep_tidak_dikenal_ditolak(tiny_model_dir, tmp_path):
    d = _copy_with_prep(tiny_model_dir, tmp_path / "m", "tidak-ada")
    with pytest.raises(ValueError):
        EmotionPredictor(d, device="cpu")


def test_temperature_menurunkan_keyakinan(tiny_model_dir, tmp_path):
    p1 = EmotionPredictor(_copy_with_prep(tiny_model_dir, tmp_path / "a", "none"), device="cpu")
    d = _copy_with_prep(tiny_model_dir, tmp_path / "b", "none")
    cfg = json.loads((d / "config_app.json").read_text()); cfg["temperature"] = 3.0
    (d / "config_app.json").write_text(json.dumps(cfg))
    p3 = EmotionPredictor(d, device="cpu")
    teks = ["barang rusak kecewa"]
    a, b = p1._probs(teks)[0], p3._probs(teks)[0]
    assert a.argmax() == b.argmax() and b.max() < a.max() and abs(b.sum() - 1) < 1e-5
