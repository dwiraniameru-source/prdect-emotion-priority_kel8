"""Antarmuka web prioritas ulasan (Streamlit). Jalankan: streamlit run app/streamlit_app.py"""
import os
import sys

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csv_utils import read_csv_safe, text_columns  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
EMO_ID = {"Anger": "Marah", "Fear": "Cemas", "Happy": "Senang", "Love": "Suka", "Sadness": "Sedih"}
MAX_ROWS = 5000

st.set_page_config(page_title="Prioritas Ulasan Pelanggan", layout="wide")


def call(method, path, **kw):
    """Panggil API dengan penanganan error yang ramah (prinsip UI W11)."""
    try:
        r = requests.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=120, **kw)
    except requests.RequestException:
        st.error("Layanan model tidak dapat dihubungi. Pastikan API berjalan, lalu coba lagi.")
        return None
    if r.status_code == 422:
        detail = r.json().get("detail")
        msg = detail[0].get("msg", "") if isinstance(detail, list) and detail else str(detail)
        st.warning(f"Input tidak valid: {msg.replace('Value error, ', '')}")
        return None
    if not r.ok:
        st.error(f"Terjadi kesalahan pada layanan model (kode {r.status_code}).")
        return None
    return r.json()


with st.sidebar:
    st.header("Status sistem")
    info = None
    try:
        ok = requests.get(f"{API_URL}/health", timeout=5).json().get("model_loaded")
        info = requests.get(f"{API_URL}/model-info", headers=HEADERS, timeout=5).json() if ok else None
    except requests.RequestException:
        ok = False
    if ok and info:
        st.success("Model aktif")
        st.caption(f"Versi {info.get('model_version')} · {info.get('base_model')}")
        st.caption(f"Ambang prioritas {info.get('priority_threshold')} · ambang ragu {info.get('uncertain_threshold')}")
    else:
        st.error("Model tidak aktif")

st.title("Prioritas Ulasan Pelanggan")
st.caption("Klasifikasi emosi ulasan berbahasa Indonesia. Ulasan bernada **marah** atau **cemas** ditandai prioritas. "
           "Keputusan akhir tetap pada petugas.")

tab1, tab2, tab3 = st.tabs(["Satu ulasan", "Banyak ulasan (CSV)", "Monitoring"])

with tab1:
    text = st.text_area("Tempel teks ulasan", height=120, placeholder="contoh: barang belum sampai, chat tidak dibalas")
    if st.button("Analisis", type="primary", key="btn_single"):
        if not text.strip():
            st.warning("Teks ulasan masih kosong.")
        else:
            with st.spinner("Menganalisis ulasan..."):
                res = call("POST", "/predict", json={"text": text, "explain": True})
            if res:
                st.session_state["last"] = res
    res = st.session_state.get("last")
    if res:
        c1, c2, c3 = st.columns(3)
        c1.metric("Emosi", f"{res['emotion']} ({EMO_ID.get(res['emotion'], '')})")
        c2.metric("Keyakinan", f"{res['confidence']:.0%}")
        c3.metric("Waktu proses", f"{res['latency_ms']:.0f} ms")
        if res["priority"]:
            st.error("PRIORITAS: tangani ulasan ini lebih dulu.")
        if res["uncertain"]:
            st.warning("Model ragu terhadap prediksi ini. Mohon periksa manual.")
        st.bar_chart(pd.Series(res["probabilities"], name="probabilitas"))
        if res["top_tokens"]:
            st.markdown("**Kata yang paling memengaruhi prediksi:** " +
                        ", ".join(f"`{t['word']}`" for t in res["top_tokens"]))
        with st.expander("Prediksi salah? Kirim koreksi"):
            corr = st.selectbox("Emosi yang benar", list(res["probabilities"]), key="corr")
            if st.button("Kirim koreksi", key="btn_fb"):
                if call("POST", "/feedback", json={"prediction_id": res["prediction_id"], "correct_emotion": corr}):
                    st.success("Terima kasih, koreksi tersimpan.")

with tab2:
    up = st.file_uploader("Unggah CSV berisi kolom teks ulasan", type=["csv"])
    if up is not None:
        try:
            df = read_csv_safe(up.getvalue())
        except Exception:
            df = None
            st.error("File CSV tidak dapat dibaca. Pastikan formatnya CSV yang valid.")
        if df is not None:
            text_cols = text_columns(df)
            if df.empty or not text_cols:
                st.error("CSV kosong atau tidak memiliki kolom teks.")
            elif len(df) > MAX_ROWS:
                st.error(f"Maksimal {MAX_ROWS} baris per unggahan.")
            else:
                default = text_cols.index("Customer Review") if "Customer Review" in text_cols else 0
                col = st.selectbox("Kolom teks ulasan", text_cols, index=default)
                if st.button("Analisis semua", type="primary", key="btn_batch"):
                    texts = df[col].fillna("").astype(str).tolist()
                    keep = [i for i, t in enumerate(texts) if t.strip()]
                    out, bar = [], st.progress(0.0, text="Memproses...")
                    for k in range(0, len(keep), 100):
                        chunk = [texts[i] for i in keep[k:k + 100]]
                        r = call("POST", "/predict/batch", json={"texts": chunk})
                        if r is None:
                            out = None; break
                        out += r["results"]; bar.progress(min(1.0, (k + 100) / len(keep)), text="Memproses...")
                    if out is not None:
                        res = df.iloc[keep].copy()
                        res["emosi"] = [o["emotion"] for o in out]
                        res["keyakinan"] = [o["confidence"] for o in out]
                        res["skor_prioritas"] = [o["priority_score"] for o in out]
                        res["prioritas"] = [o["priority"] for o in out]
                        res["ragu"] = [o["uncertain"] for o in out]
                        st.session_state["batch"] = (res, col, len(texts) - len(keep))
    if "batch" in st.session_state:
        res, col, skipped = st.session_state["batch"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Ulasan dianalisis", len(res))
        m2.metric("Prioritas", int(res["prioritas"].sum()))
        m3.metric("Perlu cek manual (ragu)", int(res["ragu"].sum()))
        if skipped:
            st.caption(f"{skipped} baris kosong dilewati.")
        st.bar_chart(res["emosi"].value_counts())
        st.subheader("Antrean prioritas")
        queue = res[res["prioritas"]].sort_values("skor_prioritas", ascending=False)
        st.dataframe(queue[[col, "emosi", "keyakinan", "skor_prioritas", "ragu"]], use_container_width=True)
        st.download_button("Unduh hasil (CSV)", res.to_csv(index=False).encode("utf-8"), "hasil_prioritas.csv", "text/csv")

with tab3:
    if st.button("Muat statistik", key="btn_stats"):
        s = call("GET", "/stats")
        if s:
            if s.get("n_predictions", 0) == 0:
                st.info("Belum ada prediksi.")
            else:
                a, b, c, d = st.columns(4)
                a.metric("Total prediksi", s["n_predictions"])
                b.metric("Latensi median", f"{s['latency_ms_median']} ms")
                c.metric("Latensi p95", f"{s['latency_ms_p95']} ms")
                d.metric("Tingkat ragu", f"{s['uncertain_rate']:.0%}")
                st.bar_chart(pd.Series(s["emotion_distribution"], name="jumlah"))
                if s.get("feedback_accuracy") is not None:
                    st.caption(f"Akurasi menurut {s['n_feedback']} koreksi pengguna: {s['feedback_accuracy']:.0%}")
