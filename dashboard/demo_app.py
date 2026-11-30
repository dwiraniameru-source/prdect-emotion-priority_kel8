# demo_app.py — Dasbor Prioritas Ulasan (jalankan: streamlit run demo_app.py)
import html
import io
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import importlib

import demo_model as dm

st.set_page_config(page_title="Dasbor Prioritas Ulasan", page_icon=":material/storefront:", layout="wide")

PRIMARY = "#00AA5B"
# label: (nama Indonesia, ikon Material, warna, tindakan yang disarankan)
EMO = {
    "Anger": ("Marah", "sentiment_very_dissatisfied", "#E11D48", "Hubungi pembeli segera dan selesaikan masalah pesanannya."),
    "Fear": ("Cemas", "sentiment_stressed", "#F59E0B", "Segera klarifikasi dan perbaiki; ulasan ini memperingatkan calon pembeli lain."),
    "Sadness": ("Kecewa", "sentiment_dissatisfied", "#3B82F6", "Tindak lanjuti keluhan kualitas barang atau pengiriman."),
    "Happy": ("Senang", "sentiment_satisfied", "#10B981", "Ucapkan terima kasih; tidak perlu tindakan khusus."),
    "Love": ("Sangat suka", "favorite", "#A855F7", "Ucapkan terima kasih; kandidat testimoni toko."),
}
CONTOH = [
    ("Marah", ":material/sentiment_very_dissatisfied:", "barang rusak, penjual tidak membalas chat sama sekali. kecewa berat, minta refund!"),
    ("Cemas", ":material/sentiment_stressed:", "hati-hati kalau beli di toko ini, barang tidak sesuai deskripsi. mending beli di sebelah"),
    ("Campuran", ":material/call_split:", "sebenernya barangnya ok, tapi pengirimannya lama banget"),
    ("Senang", ":material/sentiment_satisfied:", "barang bagus, pengiriman cepat, terima kasih seller"),
]
STOP = set("yang dan di ke dari ini itu untuk dengan tidak ga gak nya sudah udah aja saja juga ada karena tapi tp sama bisa jadi "
           "lagi kok kalau kalo mau buat pas saya aku kami kita sy yg dgn dg utk krn tdk blm belum masih sangat banget bgt atau "
           "seperti dalam pada akan agar lebih kurang the and barang".split())
MAX_CSV = 2000
CONTOH_DATA = Path("data/splits/test.csv")
KOLOM_EKSPOR = ["teks", "emosi", "keyakinan", "sentimen", "skor_prioritas", "prioritas", "perlu_ditinjau", "alasan_cek",
                "aspek_keluhan", "emosi_keluhan", "bagian_keluhan"]
POL = {"Positif": ("thumb_up", "#10B981"), "Negatif": ("thumb_down", "#E11D48")}


st.markdown(f'''<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
.stApp *:not([data-testid*="Icon"]):not(.msr) {{font-family:'Plus Jakarta Sans',Inter,system-ui,-apple-system,'Segoe UI',sans-serif;}}
.msr {{font-family:'Material Symbols Rounded';font-weight:normal;font-style:normal;line-height:1;display:inline-block;
       vertical-align:middle;-webkit-font-feature-settings:'liga';font-feature-settings:'liga';}}
.stApp {{background:#F4F6F8;}}
.block-container {{padding-top:3.4rem;max-width:1380px;}}
[data-testid="stSidebar"] {{background:#0F2419;}}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] div, [data-testid="stSidebar"] span {{color:#D7E6DC;}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button {{border:none;border-radius:10px;padding:9px 12px;background:transparent;}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div {{justify-content:flex-start;width:100%;gap:10px;}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button p {{font-size:15px;font-weight:500;text-align:left;}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {{background:rgba(255,255,255,.07);}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {{background:{PRIMARY};}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] * {{color:#fff;font-weight:700;}}
.brand {{display:flex;align-items:center;gap:12px;margin:2px 0 26px 2px;}}
.brand .logo {{background:{PRIMARY};border-radius:12px;width:40px;height:40px;display:flex;align-items:center;justify-content:center;}}
.brand .logo .msr {{color:#fff;font-size:24px;}}
.brand .nm {{font-size:17px;font-weight:800;color:#fff;line-height:1.15;}}
.brand .sb {{font-size:12px;color:#9FB8A8;}}
.side-box {{border:1px solid rgba(255,255,255,.1);border-radius:12px;padding:12px 14px;font-size:12.5px;line-height:1.65;}}
.side-box b {{color:#fff;}}
[class*="st-key-card"] {{background:#fff;border:1px solid #E5E7EB;border-radius:14px;padding:18px 20px;box-shadow:0 1px 2px rgba(16,24,40,.04);}}
.page-title {{font-size:28px;font-weight:800;color:#0F172A;line-height:1.2;letter-spacing:-.01em;}}
.page-sub {{color:#64748B;font-size:14px;margin:4px 0 16px 0;}}
.kpi {{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;}}
.kpi-l {{color:#64748B;font-size:13px;font-weight:500;}}
.kpi-v {{font-size:28px;font-weight:800;color:#0F172A;line-height:1.3;}}
.kpi-ic {{width:38px;height:38px;border-radius:10px;display:flex;align-items:center;justify-content:center;flex-shrink:0;}}
.kpi-pill {{background:#F8FAFC;border:1px solid #EEF2F6;border-radius:10px;padding:8px 14px;}}
.card-title {{font-weight:700;font-size:15px;color:#0F172A;margin-bottom:4px;display:flex;align-items:center;gap:8px;}}
.muted {{color:#64748B;font-size:13px;}}
.chip {{display:inline-flex;align-items:center;gap:8px;padding:8px 16px;border-radius:10px;font-size:20px;font-weight:800;}}
.banner {{display:flex;gap:10px;align-items:flex-start;border-radius:10px;padding:10px 14px;margin:10px 0;font-size:14px;font-weight:600;}}
.banner .msr {{font-size:20px;}}
.banner.red {{background:#FFF1F2;color:#BE123C;border:1px solid #FECDD3;}}
.banner.green {{background:#ECFDF5;color:#047857;border:1px solid #A7F3D0;}}
.banner.amber {{background:#FFFBEB;color:#B45309;border:1px solid #FDE68A;}}
.bar-row {{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:13.5px;}}
.bar-name {{width:150px;color:#334155;display:flex;align-items:center;gap:6px;}}
.bar-track {{flex:1;background:#F1F5F9;border-radius:999px;height:10px;overflow:hidden;}}
.bar-fill {{height:10px;border-radius:999px;}}
.bar-val {{width:96px;text-align:right;font-weight:600;color:#334155;}}
.word {{display:inline-block;background:#F1F5F9;color:#0F172A;border:1px solid #E2E8F0;border-radius:8px;padding:3px 10px;margin:3px 4px 3px 0;font-size:13px;}}
.seg {{display:flex;justify-content:space-between;gap:12px;border-left:4px solid #CBD5E1;padding:8px 12px;margin:6px 0;background:#F8FAFC;border-radius:8px;font-size:14px;}}
.dot {{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;}}
.empty {{text-align:center;padding:36px 10px;color:#64748B;}}
.pop {{text-align:center;padding:4px 0 10px;}}
.pop-t {{font-weight:800;font-size:20px;color:#0F172A;margin-top:6px;}}
.pop-row {{display:flex;justify-content:space-between;padding:7px 2px;border-bottom:1px solid #EEF2F6;font-size:14px;}}
.pop-row b {{color:#0F172A;}}
.empty .msr {{font-size:46px;color:#94A3B8;}}
.foot {{color:#94A3B8;font-size:12px;text-align:center;margin-top:28px;}}
</style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model ...")
def get_model(versi):
    # versi = waktu ubah demo_model.py: jika file diganti, modul dimuat ulang dan model dibuat baru
    importlib.reload(dm)
    return dm.Predictor()


pred = get_model(Path(dm.__file__).stat().st_mtime)
ASPEK, NEGATIF, normalize = dm.ASPEK, dm.NEGATIF, dm.normalize
cfg = pred.cfg
ss = st.session_state
for k, v in {"halaman": "ringkasan", "riwayat": [], "hasil": None, "teks": "", "data": None}.items():
    ss.setdefault(k, v)


# ---------------- utilitas ----------------
def esc(t):
    return html.escape(str(t))


def ic(name, color="#64748B", size=20):
    return f'<span class="msr" style="color:{color};font-size:{size}px">{name}</span>'


def label_emo(e, size=18):
    nama, ikon, warna, _ = EMO[e]
    return f'{ic(ikon, warna, size)} {nama}'


def ke(h):
    ss["halaman"] = h


def pakai_contoh(t):
    ss["teks"] = t


def bersihkan():
    ss["teks"] = ""
    ss["hasil"] = None


def hapus_riwayat():
    ss["riwayat"] = []
    ss["hasil"] = None


def bars(items):
    # items: (label HTML, nilai 0-1, warna, teks nilai)
    return "".join(f'<div class="bar-row"><div class="bar-name">{lab}</div><div class="bar-track">'
                   f'<div class="bar-fill" style="width:{max(v, 0) * 100:.1f}%;background:{w}"></div></div>'
                   f'<div class="bar-val">{esc(val)}</div></div>' for lab, v, w, val in items)


def kpi(label, value, icon, color):
    return (f'<div class="kpi"><div><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div></div>'
            f'<div class="kpi-ic" style="background:{color}14">{ic(icon, color, 22)}</div></div>')


def donut(dist, utama, sub="", size=180, tebal=26):
    # Diagram donat CSS murni (conic-gradient): langsung tampil tanpa memuat pustaka grafik tambahan
    dist = {k: float(v) for k, v in dict(dist).items()}
    labs = [l for l in EMO if dist.get(l, 0) > 0.005]
    total = sum(dist[l] for l in labs) or 1.0
    stops, acc = [], 0.0
    for l in labs:
        a = dist[l] / total * 100
        stops.append(f"{EMO[l][2]} {acc:.2f}% {acc + a:.2f}%")
        acc += a
    grad = ", ".join(stops) or "#E5E7EB 0% 100%"
    dalam = size - 2 * tebal
    return (f'<div style="display:flex;justify-content:center;margin:8px 0"><div style="width:{size}px;height:{size}px;border-radius:50%;'
            f'background:conic-gradient({grad});display:flex;align-items:center;justify-content:center">'
            f'<div style="width:{dalam}px;height:{dalam}px;border-radius:50%;background:#fff;display:flex;flex-direction:column;'
            f'align-items:center;justify-content:center;text-align:center;padding:8px;line-height:1.25">'
            f'<div style="font-weight:800;font-size:{18 if size >= 170 else 13}px;color:#0F172A">{esc(utama)}</div>'
            f'<div class="muted" style="font-size:12px">{esc(sub)}</div></div></div></div>')


def jalankan_prediksi(texts, kategori=None):
    hasil, t0 = [], time.perf_counter()
    with st.status(f"Memproses {len(texts)} ulasan ...", expanded=True) as status:
        st.write("Membersihkan teks ulasan")
        bar = st.progress(0.0, text="Model menebak emosi ...")
        for i in range(0, len(texts), 64):
            hasil += pred.predict(texts[i:i + 64])
            bar.progress(min(1.0, (i + 64) / len(texts)), text=f"Model menebak emosi: {min(i + 64, len(texts))}/{len(texts)} ulasan")
        st.write("Menyusun antrean prioritas dan grafik")
        status.update(label=f"Selesai: {len(texts)} ulasan diproses", state="complete", expanded=False)
    res = pd.DataFrame(hasil).drop(columns=["bagian", "komposisi"])
    if kategori is not None:
        res["kategori"] = list(kategori)[:len(res)]
    res = res.sort_values("skor_prioritas", ascending=False).reset_index(drop=True)
    return res, (time.perf_counter() - t0) * 1000 / len(texts)


def muat_contoh_data():
    df = pd.read_csv(CONTOH_DATA)
    res, ms = jalankan_prediksi(df["Customer Review"].astype(str).tolist(), df["Category"])
    ss["data"] = {"df": res, "ms": ms, "sumber": f"Data uji PRDECT-ID · {len(res)} ulasan"}
    ss["popup"] = info_data(res, ms)


def info_data(res, ms):
    return {"jenis": "data", "icon": "task_alt", "warna": PRIMARY, "judul": f"{len(res)} ulasan selesai dianalisis",
            "baris": [("Masuk antrean prioritas", int(res["prioritas"].sum())),
                      ("Perlu dicek petugas", int(res["perlu_ditinjau"].sum())),
                      ("Keluhan tersembunyi", int(res["keluhan_tersembunyi"].sum())),
                      ("Waktu proses", f"{ms * len(res) / 1000:.1f} detik")],
            "tombol": "Lihat Ringkasan", "ke": "ringkasan"}


def isi_popup(info):
    st.markdown(f'<div class="pop">{ic(info["icon"], info["warna"], 46)}<div class="pop-t">{esc(info["judul"])}</div></div>'
                + "".join(f'<div class="pop-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in info["baris"]),
                unsafe_allow_html=True)
    st.write("")
    if st.button(info["tombol"], type="primary", icon=":material/arrow_forward:", key="pop_ok", width="stretch"):
        if info.get("ke"):
            ss["halaman"] = info["ke"]
        st.rerun()


@st.dialog("Analisis selesai")
def popup_ulasan(info):
    isi_popup(info)


@st.dialog("Data selesai diproses")
def popup_data(info):
    isi_popup(info)


def baca_csv(isi):
    # Coba pemisah koma, titik koma, dan tab; pilih hasil dengan kolom terbanyak (aman juga untuk CSV satu kolom)
    hasil = []
    for sep in [",", ";", "\t"]:
        try:
            hasil.append(pd.read_csv(io.BytesIO(isi), sep=sep))
        except Exception:
            pass
    if not hasil:
        raise ValueError("format CSV tidak dikenali")
    return max(hasil, key=lambda d: d.shape[1])


def judul(t, sub):
    st.markdown(f'<div class="page-title">{esc(t)}</div><div class="page-sub">{esc(sub)}</div>', unsafe_allow_html=True)


TABEL_CFG = {"teks": st.column_config.TextColumn("Ulasan", width="large"), "emosi": "Emosi", "kategori": "Kategori",
             "prioritas": "Prioritas", "perlu_ditinjau": "Perlu dicek", "alasan_cek": "Alasan dicek", "sentimen": "Sentimen", "emosi_keluhan": "Emosi keluhan",
             "aspek_keluhan": "Aspek keluhan",
             "keyakinan": st.column_config.ProgressColumn("Keyakinan", min_value=0, max_value=1, format="%.2f"),
             "skor_prioritas": st.column_config.ProgressColumn("Skor prioritas", min_value=0, max_value=1, format="%.2f")}

# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown(f'<div class="brand"><div class="logo">{ic("storefront", "#fff", 24)}</div>'
                '<div><div class="nm">Prioritas Ulasan</div><div class="sb">Customer care analytics</div></div></div>',
                unsafe_allow_html=True)
    for key, label, icon in [("ringkasan", "Ringkasan", ":material/space_dashboard:"),
                             ("analisis", "Analisis Ulasan", ":material/rate_review:"),
                             ("unggah", "Unggah Data", ":material/upload_file:"),
                             ("cara", "Cara Kerja", ":material/info:")]:
        st.button(label, key=f"nav_{key}", icon=icon, on_click=ke, args=(key,), width="stretch",
                  type="primary" if ss["halaman"] == key else "tertiary")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'''<div class="side-box"><b>Model</b><br>{esc(cfg.get("base_model", "-"))}<br>Macro-F1 validasi
<b>{cfg.get("val_macro_f1", "-")}</b><br>Prioritas jika P(Marah)+P(Cemas) ≥ <b>{cfg["priority_threshold"]}</b><br>
Dicek jika keyakinan &lt; <b>{cfg["uncertain_threshold"]:.0%}</b></div>
<div class="side-box" style="margin-top:10px;border:none;opacity:.8">Keputusan akhir tetap pada petugas layanan pelanggan.</div>''',
                unsafe_allow_html=True)


# ================= RINGKASAN =================
def halaman_ringkasan():
    data = ss["data"]
    kiri, kanan = st.columns([3, 1.1], vertical_alignment="center")
    with kiri:
        judul("Ringkasan Ulasan", data["sumber"] if data else "Belum ada data")
    if data is None:
        with st.container(key="card_kosong"):
            st.markdown(f'<div class="empty">{ic("monitoring", "#94A3B8", 46)}<br><b>Belum ada data ulasan</b><br>'
                        'Muat contoh data uji, atau unggah CSV di menu <b>Unggah Data</b>.</div>', unsafe_allow_html=True)
            if CONTOH_DATA.exists():
                _, c, _ = st.columns([1, 1, 1])
                if c.button("Muat contoh data uji", icon=":material/dataset:", type="primary", key="muat_contoh", width="stretch"):
                    muat_contoh_data()
                    st.rerun()
        return
    res = data["df"]
    kanan.download_button("Ekspor Data", res[[c for c in KOLOM_EKSPOR + ["kategori"] if c in res]].to_csv(index=False).encode("utf-8"),
                          "hasil_prioritas.csv", "text/csv", key="ekspor", icon=":material/download:", type="primary", width="stretch")
    n = len(res)
    pos = res["emosi"].isin(["Happy", "Love"]).mean()
    n_pri, n_tinjau, n_sembunyi = int(res["prioritas"].sum()), int(res["perlu_ditinjau"].sum()), int(res["keluhan_tersembunyi"].sum())

    a, b, c, d = st.columns([2.5, 1, 1, 1])
    with a.container(key="card_total"):
        k1, k2, k3 = st.columns([1.1, 1, 1])
        k1.markdown(f'<div class="kpi-l">Total ulasan</div><div class="kpi-v">{n:,}</div>'.replace(",", "."), unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-pill"><div class="kpi-l"><span class="dot" style="background:#10B981"></span>Positif</div>'
                    f'<div class="kpi-v">{pos:.0%}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-pill"><div class="kpi-l"><span class="dot" style="background:#E11D48"></span>Negatif</div>'
                    f'<div class="kpi-v">{1 - pos:.0%}</div></div>', unsafe_allow_html=True)
    for col, key, lab, val, icon, color in [(b, "card_pri", "Antrean prioritas", n_pri, "priority_high", "#E11D48"),
                                            (c, "card_tinjau", "Perlu dicek petugas", n_tinjau, "fact_check", "#F59E0B"),
                                            (d, "card_sembunyi", "Keluhan tersembunyi", n_sembunyi, "report", "#3B82F6")]:
        with col.container(key=key):
            st.markdown(kpi(lab, val, icon, color), unsafe_allow_html=True)

    g1, g2 = st.columns([1, 1.6])
    with g1.container(key="card_donut"):
        st.markdown(f'<div class="card-title">{ic("donut_large", PRIMARY)} Sebaran emosi</div>', unsafe_allow_html=True)
        cnt = res["emosi"].value_counts()
        st.markdown(donut(cnt, f"{n:,}".replace(",", "."), "ulasan", size=200), unsafe_allow_html=True)
        st.markdown(" ".join(f'<span class="muted" style="margin-right:12px;white-space:nowrap"><span class="dot" style="background:{EMO[l][2]}">'
                             f'</span>{EMO[l][0]} {cnt.get(l, 0) / n:.0%}</span>' for l in EMO), unsafe_allow_html=True)
    with g2.container(key="card_kat"):
        if "kategori" in res:
            top = res["kategori"].value_counts().head(3).index.tolist()
            st.markdown(f'<div class="card-title">{ic("category", PRIMARY)} Sebaran emosi per kategori produk</div>'
                        '<div class="muted">3 kategori dengan ulasan terbanyak</div>', unsafe_allow_html=True)
            for i, (col, kat) in enumerate(zip(st.columns(len(top)), top)):
                sub = res[res["kategori"] == kat]
                col.markdown(donut(sub["emosi"].value_counts(), kat, size=160, tebal=22), unsafe_allow_html=True)
                col.markdown(f'<div class="muted" style="text-align:center">{len(sub)} ulasan · prioritas {sub["prioritas"].mean():.0%}</div>',
                             unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="card-title">{ic("bar_chart", PRIMARY)} Sebaran skor prioritas (Marah + Cemas)</div>'
                        f'<div class="muted">Ambang prioritas {cfg["priority_threshold"]}</div>', unsafe_allow_html=True)
            kel = pd.cut(res["skor_prioritas"], [0, .2, .4, .6, .8, 1.0001], right=False,
                         labels=["0,0–0,2", "0,2–0,4", "0,4–0,6", "0,6–0,8", "0,8–1,0"]).value_counts(sort=False)
            mx = max(int(kel.max()), 1)
            st.markdown(bars([(lab, c / mx, "#E11D48" if i >= 3 else PRIMARY, str(int(c))) for i, (lab, c) in enumerate(kel.items())]),
                        unsafe_allow_html=True)

    t1, t2 = st.columns(2)
    # Teks keluhan: ulasan berlabel negatif + bagian keluhan dari ulasan campuran berlabel positif ("keluhan tersembunyi")
    keluhan = pd.concat([res.loc[res["emosi"].isin(NEGATIF), ["teks", "emosi"]],
                         res.loc[res["keluhan_tersembunyi"], ["bagian_keluhan"]].set_axis(["teks"], axis=1).assign(emosi="")])
    with t1.container(key="card_topik"):
        st.markdown(f'<div class="card-title">{ic("report_problem", PRIMARY)} Topik keluhan teratas</div>'
                    f'<div class="muted">Kata kunci pada {len(keluhan)} ulasan/bagian bernada negatif · warna = emosi negatif terbanyak</div>',
                    unsafe_allow_html=True)
        rows = []
        for topik, pola in ASPEK.items():
            m = keluhan["teks"].map(lambda t: bool(re.search(pola, normalize(t))))
            if m.sum():
                em = keluhan.loc[m, "emosi"]; em = em[em != ""]
                dom = em.mode().iloc[0] if len(em) else None
                rows.append((topik, int(m.sum()), EMO[dom][2] if dom else "#64748B", f"{int(m.sum())}" + (f" · {EMO[dom][0]}" if dom else "")))
        rows.sort(key=lambda r: -r[1])
        st.markdown(bars([(esc(t), c / rows[0][1], w, v) for t, c, w, v in rows[:5]]) if rows
                    else '<div class="muted">Tidak ada topik keluhan terdeteksi.</div>', unsafe_allow_html=True)
    with t2.container(key="card_kata"):
        pri = res[res["prioritas"]]
        st.markdown(f'<div class="card-title">{ic("text_fields", PRIMARY)} Kata tersering di antrean prioritas</div>'
                    f'<div class="muted">{len(pri)} ulasan prioritas</div>', unsafe_allow_html=True)
        kata = Counter(w for t in pri["teks"] for w in re.findall(r"[a-z]{3,}", normalize(t)) if w not in STOP).most_common(6)
        st.markdown(bars([(esc(w), c / kata[0][1], "#334155", str(c)) for w, c in kata]) if kata else '<div class="muted">-</div>',
                    unsafe_allow_html=True)

    with st.container(key="card_antrean"):
        st.markdown(f'<div class="card-title">{ic("format_list_numbered", PRIMARY)} Antrean prioritas — tangani lebih dulu</div>',
                    unsafe_allow_html=True)
        cols = ["teks", "emosi", "skor_prioritas", "keyakinan", "aspek_keluhan"] + (["kategori"] if "kategori" in res else [])
        st.dataframe(res[res["prioritas"]][cols].head(10), hide_index=True, column_config=TABEL_CFG)
    if n_sembunyi:
        with st.container(key="card_sembunyi_tabel"):
            st.markdown(f'<div class="card-title">{ic("report", "#3B82F6")} Keluhan tersembunyi — label positif, tetapi ada bagian keluhan</div>',
                        unsafe_allow_html=True)
            st.dataframe(res[res["keluhan_tersembunyi"]][["teks", "emosi", "aspek_keluhan", "bagian_keluhan"]].head(10),
                         hide_index=True, column_config=TABEL_CFG)


# ================= ANALISIS SATU ULASAN =================
def halaman_analisis():
    judul("Analisis Ulasan", "Tempel satu ulasan pembeli untuk melihat emosi, status prioritas, dan alasannya")
    kiri, kanan = st.columns([2.3, 1])
    with kiri.container(key="card_input"):
        st.text_area("Ulasan pembeli", key="teks", height=110, max_chars=2000, placeholder="Tempel ulasan pembeli di sini ...")
        b1, b2, _ = st.columns([1, 1, 2.2])
        jalan = b1.button("Analisis", icon=":material/search:", type="primary", key="analisis", width="stretch")
        b2.button("Bersihkan", icon=":material/backspace:", key="bersihkan", on_click=bersihkan, width="stretch")
        st.markdown('<div class="muted" style="margin-top:6px">Coba contoh:</div>', unsafe_allow_html=True)
        for col, (nama, icon, t) in zip(st.columns(len(CONTOH)), CONTOH):
            col.button(nama, key=f"contoh_{nama}", icon=icon, on_click=pakai_contoh, args=(t,), width="stretch")

    if jalan:
        teks = ss["teks"].strip()
        if not teks:
            st.warning("Ulasan masih kosong. Tulis ulasan atau pilih contoh.", icon=":material/warning:")
        else:
            with st.status("Menganalisis ulasan ...", expanded=True) as status:
                t0 = time.perf_counter()
                st.write("Membersihkan teks dan memecah kalimat")
                st.write("Model menebak emosi dan sentimen tiap bagian")
                r = pred.predict([teks])[0]
                r["ms"] = (time.perf_counter() - t0) * 1000
                st.write("Mencari kata yang paling berpengaruh")
                r["kata"] = pred.explain(teks)
                status.update(label=f"Analisis selesai · {(time.perf_counter() - t0):.1f} detik", state="complete", expanded=False)
            r["no"] = len(ss["riwayat"]) + 1
            r["waktu"] = datetime.now().strftime("%H:%M:%S")
            ss["hasil"] = r
            ss["riwayat"].append({"No": r["no"], "Waktu": r["waktu"], "Ulasan": teks, "Emosi": EMO[r["emosi"]][0],
                                  "Keyakinan": r["keyakinan"], "Prioritas": "Ya" if r["prioritas"] else "Tidak",
                                  "Keluhan": r["aspek_keluhan"] if r["campuran"] else "-",
                                  "Perlu dicek": r["alasan_cek"].capitalize() if r["perlu_ditinjau"] else "-"})
            nama, icon, warna, _ = EMO[r["emosi"]]
            baris = [("Emosi", f"{nama} ({r['keyakinan']:.0%})"), ("Prioritas", "Ya, segera tangani" if r["prioritas"] else "Tidak")]
            if r["campuran"]:
                baris.append(("Keluhan", f"{r['aspek_keluhan']} ({EMO[r['emosi_keluhan']][0].lower()})"))
            if r["perlu_ditinjau"]:
                baris.append(("Perlu dicek petugas", r["alasan_cek"]))
            ss["popup"] = {"jenis": "ulasan", "icon": icon, "warna": warna, "judul": f"Analisis #{r['no']}: {nama}",
                           "baris": baris, "tombol": "Lihat detail hasil"}

    riw = ss["riwayat"]
    for key, lab, val, icon, color in [("card_s1", "Dianalisis (sesi ini)", len(riw), "analytics", PRIMARY),
                                       ("card_s2", "Masuk antrean prioritas", sum(x["Prioritas"] == "Ya" for x in riw), "priority_high", "#E11D48"),
                                       ("card_s3", "Perlu dicek petugas", sum(x["Perlu dicek"] != "-" for x in riw), "fact_check", "#F59E0B")]:
        with kanan.container(key=key):
            st.markdown(kpi(lab, val, icon, color), unsafe_allow_html=True)

    r = ss["hasil"]
    if r is None:
        st.info("Belum ada hasil. Tulis ulasan lalu klik **Analisis**. Setiap analisis baru muncul di sini dan tercatat di riwayat.",
                icon=":material/lightbulb:")
    else:
        nama, ikon, warna, aksi = EMO[r["emosi"]]
        if r["prioritas"]:
            status = (f'<div class="banner red">{ic("priority_high", "#BE123C")}<div>Prioritas — masuk antrean penanganan cepat '
                      f'<span style="font-weight:500">(skor Marah+Cemas {r["skor_prioritas"]:.2f} ≥ ambang {cfg["priority_threshold"]})</span></div></div>')
        else:
            status = (f'<div class="banner green">{ic("check_circle", "#047857")}<div>Bukan prioritas — diproses normal '
                      f'<span style="font-weight:500">(skor Marah+Cemas {r["skor_prioritas"]:.2f} &lt; ambang {cfg["priority_threshold"]})</span></div></div>')
        if r["perlu_ditinjau"]:
            alasan = []
            if r["campuran"]:
                alasan.append(f'ada keluhan <b>{EMO[r["emosi_keluhan"]][0].lower()}</b> soal <b>{esc(r["aspek_keluhan"].lower())}</b>: '
                              f'“{esc(r["bagian_keluhan"])}”')
            if r["ragu"]:
                alasan.append(f'keyakinan model rendah ({r["keyakinan"]:.0%})')
            status += (f'<div class="banner amber">{ic("fact_check", "#B45309")}<div>Perlu dicek petugas — '
                       f'<span style="font-weight:500">{"; ".join(alasan)}.</span></div></div>')
        if r["campuran"] and r["emosi"] not in NEGATIF:
            aksi = f'Tindak lanjuti keluhan {r["aspek_keluhan"].lower()}; pembeli tetap puas dengan hal lain.'
        elif r["campuran"]:
            aksi = f'{aksi} Fokus pada keluhan {r["aspek_keluhan"].lower()}.'
        seg = "".join(f'<div class="seg" style="border-left-color:{POL[b["polaritas"]][1]}"><span>“{esc(b["teks"])}”</span>'
                      f'<span style="white-space:nowrap;color:{POL[b["polaritas"]][1]};font-weight:600">{ic(POL[b["polaritas"]][0], POL[b["polaritas"]][1], 16)} '
                      f'{b["polaritas"]} · condong {EMO[b["condong"]][0].lower()}</span></div>' for b in r["bagian"])
        keluhan_chip = (f'<span class="chip" style="background:#FFFBEB;color:#B45309;font-size:15px">{ic("report", "#B45309", 20)} '
                        f'keluhan: {esc(r["aspek_keluhan"].lower())} ({EMO[r["emosi_keluhan"]][0].lower()})</span>') if r["campuran"] else ""
        c1, c2 = st.columns([1.2, 1])
        with c1.container(key="card_hasil"):
            st.markdown(f'''<div class="muted">Hasil analisis #{r["no"]} · pukul {r["waktu"]} · {r["ms"]:.0f} ms</div>
<div style="margin:12px 0;display:flex;align-items:center;gap:12px"><span class="chip" style="background:{warna}14;color:{warna}">
{ic(ikon, warna, 26)} {nama}</span>{keluhan_chip}<span class="muted">label: {r["emosi"]} · keyakinan <b>{r["keyakinan"]:.0%}</b></span></div>
{status}<div style="font-size:14px"><b>Tindakan yang disarankan:</b> {esc(aksi)}</div>
{('<div class="card-title" style="margin-top:14px">' + ic("segment", PRIMARY) + ' Analisis per bagian kalimat</div>'
   '<div class="muted">Tiap bagian dinilai terpisah oleh kepala sentimen model (positif/negatif)</div>' + seg) if seg else ""}''',
                        unsafe_allow_html=True)
        with c2.container(key="card_prob"):
            komp = r["komposisi"]
            urut = sorted(pred.labels, key=lambda l: -komp[l])
            top = urut[0]
            kata = "".join(f'<span class="word">{esc(w)}</span>' for w, _ in r["kata"]) or '<span class="muted">-</span>'
            if r["campuran"]:
                catatan = (f'Ulasan campuran: 50% penilaian ulasan utuh + 50% rata-rata tiap bagian kalimat. '
                           f'Label utama tetap dari model untuk ulasan utuh ({EMO[r["emosi"]][0]} {r["keyakinan"]:.0%}).')
            else:
                catatan = f'Probabilitas model untuk ulasan utuh. Sentimen keseluruhan: {r["sentimen"].lower()}.'
            st.markdown(f'<div class="card-title">{ic("donut_large", PRIMARY)} Komposisi emosi</div>'
                        f'<div class="muted">{esc(catatan)}</div>', unsafe_allow_html=True)
            g1, g2 = st.columns([1, 1.15], vertical_alignment="center")
            g1.markdown(donut(komp, f"{komp[top]:.0%}", EMO[top][0], size=170), unsafe_allow_html=True)
            g2.markdown(bars([(label_emo(l, 17), komp[l], EMO[l][2], f"{komp[l]:.0%}") for l in urut]), unsafe_allow_html=True)
            st.markdown(f'<div class="card-title" style="margin-top:6px">{ic("key", PRIMARY)} Kata paling berpengaruh</div>{kata}',
                        unsafe_allow_html=True)

    if riw:
        with st.container(key="card_riwayat"):
            st.markdown(f'<div class="card-title">{ic("history", PRIMARY)} Riwayat analisis sesi ini</div>', unsafe_allow_html=True)
            h = pd.DataFrame(riw).iloc[::-1]
            st.dataframe(h, hide_index=True,
                         column_config={"Keyakinan": st.column_config.ProgressColumn("Keyakinan", min_value=0, max_value=1, format="%.2f"),
                                        "Ulasan": st.column_config.TextColumn("Ulasan", width="large")})
            d1, d2, _ = st.columns([1, 1, 3])
            d1.download_button("Unduh riwayat", h.to_csv(index=False).encode("utf-8"), "riwayat_analisis.csv",
                               "text/csv", icon=":material/download:", width="stretch")
            d2.button("Hapus riwayat", key="hapus", icon=":material/delete:", on_click=hapus_riwayat, width="stretch")


# ================= UNGGAH CSV =================
def halaman_unggah():
    judul("Unggah Data", f"Analisis banyak ulasan sekaligus dari file CSV (pemisah koma/titik koma, maks. {MAX_CSV} baris). "
                         "Hasilnya tampil di halaman Ringkasan.")
    with st.container(key="card_unggah"):
        up = st.file_uploader("File CSV", type=["csv"], key="file")
        if up is not None:
            try:
                df = baca_csv(up.getvalue())
            except Exception as e:
                st.error(f"File tidak dapat dibaca sebagai CSV: {e}", icon=":material/error:")
                df = None
            cols = [] if df is None else [c for c in df.columns if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
            if df is not None and not cols:
                st.error("Tidak ada kolom teks di file ini.", icon=":material/error:")
            elif cols:
                c1, c2 = st.columns(2)
                col = c1.selectbox("Kolom teks ulasan", cols, index=cols.index("Customer Review") if "Customer Review" in cols else 0)
                opsi = ["(tidak ada)"] + [c for c in cols if c != col]
                kat = c2.selectbox("Kolom kategori produk (opsional)", opsi, index=opsi.index("Category") if "Category" in opsi else 0)
                df = df[df[col].fillna("").astype(str).str.strip() != ""].head(MAX_CSV)
                if df.empty:
                    st.warning("Kolom terpilih tidak berisi teks.", icon=":material/warning:")
                elif st.button(f"Proses {len(df)} ulasan", icon=":material/play_arrow:", type="primary", key="proses"):
                    res, ms = jalankan_prediksi(df[col].astype(str).tolist(), None if kat == "(tidak ada)" else df[kat].astype(str))
                    ss["data"] = {"df": res, "ms": ms, "sumber": f"{up.name} · {len(res)} ulasan"}
                    ss["popup"] = info_data(res, ms)
        else:
            st.markdown('<div class="muted">Contoh file: <code>data/splits/test.csv</code> dari notebook (kolom <i>Customer Review</i> dan <i>Category</i>).</div>',
                        unsafe_allow_html=True)
    data = ss["data"]
    if data is not None:
        res = data["df"]
        st.success(f"Data aktif: {data['sumber']} · rata-rata {data['ms']:.1f} ms/ulasan.", icon=":material/task_alt:")
        st.button("Lihat grafik di Ringkasan", icon=":material/space_dashboard:", key="ke_ringkasan", on_click=ke, args=("ringkasan",))
        with st.container(key="card_tabel"):
            f1, f2, f3 = st.columns([2, 1, 1])
            pilih = f1.multiselect("Tampilkan emosi", pred.labels, default=pred.labels, key="filter_emosi")
            hanya = f2.checkbox("Hanya antrean prioritas", key="hanya_prioritas")
            tinjau = f3.checkbox("Hanya perlu dicek", key="hanya_tinjau")
            view = res[res["emosi"].isin(pilih)]
            if hanya:
                view = view[view["prioritas"]]
            if tinjau:
                view = view[view["perlu_ditinjau"]]
            st.dataframe(view[["teks", "emosi", "keyakinan", "sentimen", "skor_prioritas", "prioritas", "perlu_ditinjau", "alasan_cek"]],
                         hide_index=True, column_config=TABEL_CFG)


# ================= CARA KERJA =================
def halaman_cara():
    judul("Cara Kerja", "Apa yang dilakukan model dan bagaimana membaca hasilnya")
    with st.container(key="card_cara"):
        st.markdown(f'''
**Alur.** Ulasan dinormalisasi (huruf kecil, URL dihapus, huruf berulang dipendekkan), lalu diklasifikasikan oleh
{esc(cfg.get("base_model", "model"))} yang di-fine-tune multi-task (emosi + sentimen) pada data PRDECT-ID.

| Keluaran | Arti |
|---|---|
| Emosi | Satu dari 5 emosi: Marah, Cemas, Kecewa, Senang, Sangat suka — prediksi model untuk ulasan utuh |
| Keyakinan | Probabilitas emosi terpilih, sudah dikalibrasi di data validasi (temperature scaling) |
| Prioritas | Ya jika P(Marah) + P(Cemas) ≥ {cfg["priority_threshold"]}; ambang dipilih agar ±{cfg.get("priority_target_recall", 0.8):.0%} ulasan prioritas tertangkap |
| Analisis per bagian | Ulasan dipecah pada tanda baca dan kata “tapi/namun”; tiap bagian dinilai **positif/negatif** oleh kepala sentimen model (tugas bantu multi-task), yang lebih andal untuk potongan pendek daripada 5 emosi |
| Perlu dicek petugas | Muncul jika (a) ada bagian positif **dan** negatif sekaligus — bagian negatifnya ditampilkan beserta aspeknya — atau (b) keyakinan model di bawah {cfg["uncertain_threshold"]:.0%} |
| Keluhan tersembunyi | Ulasan campuran yang label utamanya positif — keluhannya tetap perlu ditindaklanjuti |

**Beda Marah, Cemas, dan Kecewa** (dari kata yang paling khas di data latih PRDECT-ID):

| Emosi | Intinya | Kata/ciri khas | Contoh |
|---|---|---|---|
| Marah | Menyerang atau memaki penjual/barang | “sampah”, “payah”, “parah”, “jelek”, “masa …?”, menuntut uang kembali | “barang sampah, payah banget, balikin uang saya” |
| Cemas | **Memperingatkan pembeli lain** (bukan sekadar takut) | “hati-hati”, “jangan beli”, “mending beli di sebelah”, “not recommended”, “mohon” | “hati-hati beli di sini, mending di toko sebelah” |
| Kecewa | Sedih karena harapan tidak terpenuhi, nada lebih tenang | “kecewa” (muncul di 27% ulasan Kecewa), “mengecewakan”, “sayang”, “ekspektasi”, soal bahan/jahitan | “agak kecewa, bahannya tipis, tidak sesuai ekspektasi” |

**Komposisi emosi (diagram donat).** Untuk ulasan biasa, donat = probabilitas model untuk ulasan utuh. Untuk ulasan campuran,
donat = 50% probabilitas ulasan utuh + 50% rata-rata tiap bagian kalimat (bagian positif hanya ke Senang/Sangat suka, bagian negatif
hanya ke Marah/Cemas/Kecewa). Jika bagian negatif tidak punya ciri Marah atau Cemas yang jelas (tidak ada yang > 50%), bagian itu
dihitung **Kecewa**, karena keluhan biasa tanpa makian atau peringatan adalah kekecewaan. Ini hanya cara **menampilkan**; label utama, prioritas, dan evaluasi tetap dari model untuk ulasan utuh.

**Kenapa ulasan campuran bisa berlabel Senang?** Di data latih, ulasan seperti “sesuai deskripsi tapi pengiriman lama” dilabeli anotator
**separuh Senang, separuh Kecewa**. Model meniru pola itu, sehingga untuk ulasan campuran label utamanya bisa ke arah mana pun.
Karena itu dasbor menampilkan bagian keluhannya secara terpisah, bukan mengganti label model.

**Keterbatasan.** Satu label emosi per ulasan; sarkasme dan bahasa daerah masih sering salah. Aspek keluhan dihitung dari kata kunci.
''')


{"ringkasan": halaman_ringkasan, "analisis": halaman_analisis, "unggah": halaman_unggah, "cara": halaman_cara}[ss["halaman"]]()
# Pop-up "selesai" muncul sekali setelah analisis, lalu dihapus dari sesi
if ss.get("popup"):
    info = ss.pop("popup")
    (popup_ulasan if info["jenis"] == "ulasan" else popup_data)(info)
st.markdown('<div class="foot">Prototipe Tugas Besar Deep Learning · data latih: PRDECT-ID (ulasan Tokopedia, Sutoyo dkk., 2022) · '
            'bukan produk resmi Tokopedia</div>', unsafe_allow_html=True)
