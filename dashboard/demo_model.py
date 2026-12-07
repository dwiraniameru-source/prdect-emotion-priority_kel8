# demo_model.py — memuat model usulan hasil ekspor notebook (models/emotion-mt)
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WORD_RE = re.compile(r"\w+", re.UNICODE)
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
NEGATIF = {"Anger", "Fear", "Sadness"}
# Aspek keluhan berbasis kata kunci (untuk memberi nama pada bagian kalimat yang negatif)
ASPEK = {
    "Pengiriman": r"\b(kirim\w*|pengiriman\w*|kurir|ekspedisi|lama|lambat|telat|sampai\w*)\b",
    "Kualitas barang": r"\b(rusak|cacat|jelek|kualitas|pecah|sobek|patah|mati|lecet)\b",
    "Tidak sesuai pesanan": r"(tidak|gak|ga|nggak|tdk) sesuai|\b(beda|berbeda|salah kirim|kurang)\b",
    "Respon penjual": r"\b(respon\w*|balas\w*|chat|slow|admin|penjual|seller)\b",
    "Keaslian barang": r"\b(asli|palsu|ori|original|kw|segel|replika)\b",
    "Kemasan": r"\b(packing\w*|kemasan|bungkus\w*|dus|kardus)\b",
}


# ID file Google Drive berisi model_emotion_mt.zip (lihat models/README.md).
# Dipakai saat dasbor berjalan di Streamlit Community Cloud, karena model (±411 MB)
# terlalu besar untuk GitHub. Link Drive harus diset "Anyone with the link".
GDRIVE_MODEL_ID = "1Ls4tw5I_50iR-IeU24ZIoMM0K3rF0zbJ"


def ensure_model(model_dir="models/emotion-mt", file_id=GDRIVE_MODEL_ID):
    """Unduh dan ekstrak model dari Google Drive jika folder model belum ada."""
    d = Path(model_dir)
    if (d / "model.pt").exists() and (d / "config_app.json").exists():
        return d
    import shutil
    import tempfile
    import zipfile

    import gdown

    tmp = Path(tempfile.mkdtemp())
    z = tmp / "model.zip"
    gdown.download(id=file_id, output=str(z), quiet=False)
    if not z.exists() or not zipfile.is_zipfile(z):
        raise RuntimeError("Gagal mengunduh model dari Google Drive. Pastikan link diset 'Anyone with the link'.")
    zipfile.ZipFile(z).extractall(tmp / "x")
    found = sorted((tmp / "x").rglob("model.pt"))
    if not found:
        raise RuntimeError("File model.pt tidak ditemukan di dalam zip model.")
    d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists():
        shutil.rmtree(d)
    shutil.move(str(found[0].parent), str(d))
    shutil.rmtree(tmp, ignore_errors=True)
    return d


def aspek(text):
    t = normalize(text)
    return next((nama for nama, pola in ASPEK.items() if re.search(pola, t)), "Lainnya")
# Kata/tanda yang memisahkan bagian kalimat yang isinya bisa berlawanan
SPLIT_RE = re.compile(r"[.!?;\n]+|,?\s*\b(?:tapi|tetapi|namun|tp|cuma|cuman|sayangnya|padahal|walaupun|meskipun)\b", re.I)


def normalize(t):
    # identik dengan notebook (Bagian 3)
    t = str(t).lower()
    t = URL_RE.sub(" ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


class MultiTaskBert(nn.Module):
    def __init__(self, encoder, drop=0.1):
        super().__init__()
        self.enc = encoder
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(drop)
        self.head_emo = nn.Linear(h, 5)
        self.head_sent = nn.Linear(h, 2)

    def forward(self, **enc):
        z = self.drop(self.enc(**enc).last_hidden_state[:, 0])
        return self.head_emo(z), self.head_sent(z)


class Predictor:
    def __init__(self, model_dir="models/emotion-mt", device=None):
        d = ensure_model(model_dir)
        self.cfg = json.loads((d / "config_app.json").read_text())
        self.labels = self.cfg["labels"]
        self.pri = [self.labels.index(x) for x in self.cfg["priority_labels"]]
        self.temperature = float(self.cfg.get("temperature", 1.0))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(d)
        self.model = MultiTaskBert(AutoModel.from_config(AutoConfig.from_pretrained(d)))
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def _infer(self, texts, bs=32):
        # Keluaran dua kepala model multi-task:
        # emosi (5 kelas, terkalibrasi temperature scaling) dan sentimen (indeks 0 = negatif, 1 = positif)
        emo, sent = [], []
        for i in range(0, len(texts), bs):
            enc = self.tok(list(texts[i:i + bs]), padding=True, truncation=True,
                           max_length=self.cfg["max_len"], return_tensors="pt")
            le, ls = self.model(**{k: v.to(self.device) for k, v in enc.items()})
            emo.append(torch.softmax(le.float() / self.temperature, -1).cpu().numpy())
            sent.append(torch.softmax(ls.float(), -1).cpu().numpy())
        if not emo:
            return np.zeros((0, len(self.labels))), np.zeros((0, 2))
        return np.concatenate(emo), np.concatenate(sent)

    def probs(self, texts, bs=32):
        # probabilitas emosi terkalibrasi (sama dengan notebook)
        return self._infer(texts, bs)[0]

    def _result(self, text, p):
        k = int(p.argmax())
        score = float(p[self.pri].sum())
        return {"teks": text, "emosi": self.labels[k], "keyakinan": float(p[k]),
                "skor_prioritas": score, "prioritas": score >= self.cfg["priority_threshold"],
                "ragu": float(p[k]) < self.cfg["uncertain_threshold"],
                **{f"p_{l}": float(v) for l, v in zip(self.labels, p)}}

    def predict(self, raw_texts, bagian=True):
        # Label utama = prediksi model untuk ulasan utuh (sama dengan yang dievaluasi di notebook).
        # Jika bagian=True, setiap bagian kalimat juga diprediksi untuk menandai ulasan campuran.
        P, S = self._infer([normalize(t) for t in raw_texts])
        res = [self._result(t, p) for t, p in zip(raw_texts, P)]
        for r, sp in zip(res, S):
            r["sentimen"] = "Positif" if sp[1] >= 0.5 else "Negatif"
        if not bagian:
            return res
        segs = [self.segments(t) for t in raw_texts]
        flat = [s for ss in segs for s in ss]
        Ps, Ss = self._infer([normalize(s) for s in flat])
        pos_idx = [j for j, l in enumerate(self.labels) if l not in NEGATIF]
        neg_idx = [j for j, l in enumerate(self.labels) if l in NEGATIF]
        i = 0
        for r, P_full, ss in zip(res, P, segs):
            # Komposisi emosi (hanya untuk TAMPILAN; label utama tetap dari model untuk ulasan utuh):
            # tiap bagian -> distribusi emosi yang dibatasi pada polaritasnya (dari kepala sentimen),
            # lalu komposisi = 50% probabilitas ulasan utuh + 50% rata-rata bagian.
            # Bagian negatif tanpa emosi yang jelas (tidak ada emosi negatif > 50%) dihitung sebagai Kecewa:
            # Marah (makian) dan Cemas (peringatan ke pembeli lain) punya ciri khas; keluhan biasa = Kecewa.
            seg_dist, seg_emosi = [], []
            for j in range(len(ss)):
                keep = pos_idx if Ss[i + j][1] >= 0.5 else neg_idx
                d = np.zeros(len(self.labels)); d[keep] = Ps[i + j][keep]
                d = d / max(d.sum(), 1e-9)
                if keep is neg_idx and d.max() <= 0.5:
                    d = np.zeros(len(self.labels)); d[self.labels.index("Sadness")] = 1.0
                seg_dist.append(d)
                seg_emosi.append(self.labels[int(d.argmax())])
            # Bagian kalimat dinilai dengan kepala SENTIMEN (positif/negatif), yang lebih andal untuk potongan pendek
            sub = [{"teks": s, "polaritas": "Positif" if Ss[i + j][1] >= 0.5 else "Negatif",
                    "keyakinan": float(Ss[i + j].max()), "condong": seg_emosi[j]} for j, s in enumerate(ss)]
            i += len(ss)
            neg = [b for b in sub if b["polaritas"] == "Negatif"]
            pos = [b for b in sub if b["polaritas"] == "Positif"]
            k = max(neg, key=lambda b: b["keyakinan"]) if (neg and pos) else None
            komp = 0.5 * P_full + 0.5 * np.mean(seg_dist, axis=0) if k is not None else P_full
            r["komposisi"] = {l: float(v) for l, v in zip(self.labels, komp)}
            r.update({"bagian": sub, "campuran": k is not None,
                      "aspek_keluhan": aspek(k["teks"]) if k else "", "bagian_keluhan": k["teks"] if k else "",
                      "emosi_keluhan": k["condong"] if k else "",
                      "keluhan_tersembunyi": k is not None and r["emosi"] not in NEGATIF})
            r["perlu_ditinjau"] = r["ragu"] or r["campuran"]
            alasan = (["keyakinan rendah"] if r["ragu"] else []) + ([f"ada keluhan {r['aspek_keluhan'].lower()}"] if k else [])
            r["alasan_cek"] = ", ".join(alasan)
        return res

    def segments(self, raw_text, min_words=1):
        # Pecah ulasan pada tanda baca akhir dan kata kontras ("tapi", "namun", ...)
        parts = [s.strip(" ,") for s in SPLIT_RE.split(str(raw_text))]
        parts = [s for s in parts if len(WORD_RE.findall(s)) >= min_words]
        return parts if len(parts) >= 2 else []

    def analyze_segments(self, raw_text):
        # Prediksi per bagian kalimat; dipakai untuk menandai ulasan campuran
        parts = self.segments(raw_text)
        return self.predict([raw_text])[0]["bagian"] if parts else []

    def explain(self, raw_text, top=5, max_words=60):
        # Occlusion: turunnya probabilitas kelas prediksi saat satu kata dihapus
        toks = TOKEN_RE.findall(normalize(raw_text))
        idx = [i for i, t in enumerate(toks) if WORD_RE.fullmatch(t)][:max_words]
        if not idx:
            return []
        variants = [" ".join(toks)] + [" ".join(toks[:i] + toks[i + 1:]) for i in idx]
        P = self.probs(variants)
        k = int(P[0].argmax())
        imp = P[0, k] - P[1:, k]
        return [(toks[idx[j]], float(imp[j])) for j in np.argsort(-imp)[:top] if imp[j] > 0]
