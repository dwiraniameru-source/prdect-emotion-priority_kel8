"""Model transformer multi-task (backbone hasil seleksi di notebook) dan predictor yang dipakai bersama oleh API dan tes.

Arsitektur dan normalisasi teks HARUS sama persis dengan notebook pelatihan.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")


def normalize(t: str) -> str:
    """Normalisasi ringan, identik dengan notebook (Bagian 3)."""
    t = str(t).lower()
    t = URL_RE.sub(" ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def prep_indobertweet(t: str) -> str:
    """Pra-proses kartu model IndoBERTweet (Koto dkk., 2021), identik dengan notebook (Bagian 7)."""
    import emoji  # hanya dibutuhkan bila backbone terpilih IndoBERTweet

    t = str(t).lower()
    t = MENTION_RE.sub("@USER", t)
    t = URL_RE.sub("HTTPURL", t)
    return emoji.demojize(t)


TEXT_PREP = {"none": lambda t: t, "indobertweet": prep_indobertweet}


class MultiTaskBert(nn.Module):
    """Encoder BERT + head emosi (tugas utama) + head sentimen (tugas bantu)."""

    def __init__(self, encoder, drop: float = 0.1):
        super().__init__()
        self.enc = encoder
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(drop)
        self.head_emo = nn.Linear(h, 5)
        self.head_sent = nn.Linear(h, 2)

    def forward(self, **enc):
        cls = self.enc(**enc).last_hidden_state[:, 0]
        z = self.drop(cls)
        return self.head_emo(z), self.head_sent(z)


class EmotionPredictor:
    """Memuat folder hasil ekspor notebook (models/emotion-mt) dan melakukan prediksi."""

    def __init__(self, model_dir: str | Path, device: str | None = None):
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "config_app.json").read_text(encoding="utf-8"))
        self.labels: list[str] = self.cfg["labels"]
        self.priority_labels: list[str] = self.cfg.get("priority_labels", ["Anger", "Fear"])
        self.max_len: int = int(self.cfg["max_len"])
        self.priority_threshold: float = float(self.cfg.get("priority_threshold", 0.5))
        self.uncertain_threshold: float = float(self.cfg.get("uncertain_threshold", 0.5))
        # Temperature scaling dari notebook (kalibrasi keyakinan di data validasi); 1.0 = tanpa kalibrasi
        self.temperature: float = float(self.cfg.get("temperature", 1.0))
        prep_name = self.cfg.get("text_prep", "none")
        if prep_name not in TEXT_PREP:
            raise ValueError(f"text_prep tidak dikenal di config_app.json: {prep_name}")
        self.prep = TEXT_PREP[prep_name]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_dir))
        self.model = MultiTaskBert(encoder)
        state = torch.load(model_dir / "model.pt", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.n_params_m = sum(p.numel() for p in self.model.parameters()) / 1e6

    @torch.no_grad()
    def _probs(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer([self.prep(t) for t in texts], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits, _ = self.model(**enc)
        return torch.softmax(logits.float() / self.temperature, -1).cpu().numpy()

    def _top_tokens(self, text: str, k: int = 5) -> list[dict]:
        """Occlusion: turunnya probabilitas kelas prediksi saat satu kata dihapus (sama dengan notebook)."""
        words = text.split()
        if len(words) < 2:
            return []
        variants = [text] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        probs = self._probs(variants)
        c = probs[0].argmax()
        imp = probs[0, c] - probs[1:, c]
        order = np.argsort(-imp)[:k]
        return [{"word": words[i], "importance": round(float(imp[i]), 4)} for i in order if imp[i] > 0]

    def predict(self, texts: list[str], explain: bool = False) -> list[dict]:
        norm = [normalize(t) for t in texts]
        probs = self._probs(norm)
        out = []
        idx = {lab: i for i, lab in enumerate(self.labels)}
        for t, p in zip(norm, probs):
            j = int(p.argmax())
            pri_score = float(sum(p[idx[lab]] for lab in self.priority_labels))
            out.append({
                "emotion": self.labels[j],
                "confidence": round(float(p[j]), 4),
                "probabilities": {lab: round(float(p[i]), 4) for i, lab in enumerate(self.labels)},
                "priority_score": round(pri_score, 4),
                "priority": pri_score >= self.priority_threshold,
                "uncertain": float(p[j]) < self.uncertain_threshold,
                "top_tokens": self._top_tokens(t) if explain else [],
            })
        return out
