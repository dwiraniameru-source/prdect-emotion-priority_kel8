# Prioritas Ulasan E-Commerce dengan Transformer Multi-Task

Tugas Besar Deep Learning — **Kelompok 8**.

**Anggota Kelompok 8:**
- Muhammad Zacky Dendra Putra
- Keziah El Charis Jaenette Taruk Lobo'
- Lintong Sahat Josua Sitohang
- Dwi Rani Amelia

**🔗 Demo dasbor (Streamlit):** https://prdect-emotion-prioritykel8-pv2qdqdzdqjxf8ewkcabmf.streamlit.app  
**🎬 Video demo:** [Google Drive](https://drive.google.com/drive/folders/1jmb4VU2rmcL_7Ekx8IG3cmmVfsdibK9U?usp=sharing)

> Jika dasbor menampilkan tombol *"Yes, get this app back up!"*, klik tombol itu dan tunggu beberapa menit (aplikasi sedang dibangunkan dan model diunduh).

Sistem mengklasifikasikan **5 emosi** (Anger, Fear, Happy, Love, Sadness) pada ulasan produk berbahasa Indonesia, lalu menandai ulasan **Anger/Fear sebagai prioritas** agar tim layanan pelanggan menanganinya lebih dulu. Keputusan akhir tetap pada manusia.

- **Dataset:** PRDECT-ID — ulasan produk Tokopedia, 5.400 baris, 29 kategori (Sutoyo dkk., *Data in Brief* 44, 2022, 108554; DOI data 10.17632/574v66hf2v.1; lisensi CC BY 4.0).
- **Baseline:** TF-IDF + regresi logistik, Bi-LSTM + FastText, TextCNN.
- **Model usulan:** fine-tuning multi-task (emosi + sentimen sebagai tugas bantu) dengan backbone yang **dipilih di data validasi** dari tiga kandidat: IndoBERT (`indobenchmark/indobert-base-p1`), IndoBERTweet (`indolem/indobertweet-base-uncased`), dan NusaBERT (`LazarusNLP/NusaBERT-base`). Backbone terpilih dan pra-prosesnya tercatat di `models/emotion-mt/config_app.json` (`backbone`, `base_model`, `text_prep`) dan dibaca otomatis oleh API.
- **Prototipe:** FastAPI (model) + Streamlit (antarmuka) + SQLite (log dan monitoring) + Docker Compose.

## Arsitektur

```mermaid
flowchart LR
    U[Petugas CS] --> S[Streamlit UI<br/>port 8501]
    S -- HTTP/JSON --> A[FastAPI<br/>port 8000]
    A --> M[Transformer multi-task<br/>models/emotion-mt]
    A --> D[(SQLite<br/>log prediksi & koreksi)]
    H[Google Drive] -. unduh bobot model .-> M
```

## Menjalankan prototipe (5 langkah)

1. Clone repositori: `git clone <url-repo> && cd <nama-repo>`
2. Unduh model hasil pelatihan dari Google Drive (link di [`models/README.md`](models/README.md)), ekstrak, lalu letakkan sehingga menjadi `models/emotion-mt/`.
3. Jalankan: `docker compose up --build`
4. Buka antarmuka di http://localhost:8501 dan dokumentasi API di http://localhost:8000/docs
5. (Opsional) Uji: `python scripts/uji_fungsional.py` dan `python scripts/benchmark_latency.py --n 100`

**Dasbor bisnis (Streamlit, tanpa API):** `pip install -r requirements-api.txt -r requirements-app.txt`, lalu `streamlit run dashboard/demo_app.py`. Dasbor memuat `models/emotion-mt` langsung dan berisi halaman Ringkasan (grafik emosi, topik keluhan, antrean prioritas), Analisis Ulasan, Unggah CSV, dan Cara Kerja. Versi yang sama dijalankan di akhir `notebooks/02_final.ipynb` lewat link Colab. Versi online berjalan di Streamlit Community Cloud (https://prdect-emotion-prioritykel8-pv2qdqdzdqjxf8ewkcabmf.streamlit.app) dengan *main file* `dashboard/demo_app.py`; dependensinya ada di `dashboard/requirements.txt`, dan model diunduh otomatis dari Google Drive saat pertama kali dijalankan.

Tanpa Docker: `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-api.txt -r requirements-app.txt`, lalu `uvicorn api.main:app --port 8000` dan `streamlit run app/streamlit_app.py` di terminal terpisah.

## Endpoint API

| Metode | Path | Fungsi |
|---|---|---|
| GET | `/health` | Status layanan |
| GET | `/model-info` | Versi model, label, ambang prioritas dan ambang ragu |
| POST | `/predict` | `{"text": "...", "explain": true}` → emosi, probabilitas, prioritas, ragu, kata penentu, latensi |
| POST | `/predict/batch` | `{"texts": [...]}` (maks. 500) → hasil per ulasan + ringkasan |
| POST | `/feedback` | Koreksi label oleh petugas |
| GET | `/stats` | Monitoring: volume, latensi median/p95, distribusi emosi, tingkat ragu, akurasi dari koreksi |

Keamanan: set `API_KEY` di environment untuk mewajibkan header `X-API-Key`. Teks ulasan **tidak disimpan** di log kecuali `LOG_TEXT=true`.

## Mereproduksi pelatihan

Ada dua notebook:

| Notebook | Isi | Waktu (Colab T4) |
|---|---|---|
| `notebooks/02_final.ipynb` | **Notebook utama.** Baseline B1 (TF-IDF + LR), B2 (BiLSTM), B3 (TextCNN), model usulan U (NusaBERT-MT, λ = 1,0), evaluasi, dampak bisnis, ekspor model, waktu respons, dan demo Streamlit | ±30–40 menit |
| `notebooks/01_eksplorasi.ipynb` | Seleksi backbone (IndoBERT, IndoBERTweet, NusaBERT), pemilihan λ, dan ablasi. Sumber tabel ablasi laporan | ±2–2,5 jam |

1. Buka `notebooks/02_final.ipynb` di Google Colab dengan runtime **T4 GPU**.
2. Runtime → **Run all**. Saat diminta, unggah file CSV PRDECT-ID resmi dari [Mendeley Data](https://data.mendeley.com/datasets/574v66hf2v/1). Pemisah koma atau titik koma dideteksi otomatis. Seed: 42, 1337, 2026. Pembagian data tersimpan di `data/splits/`.
3. Hasil: tabel di `outputs/tables/`, gambar di `outputs/figures/`, model di `models/emotion-mt/`, serta `MODEL_CARD.md`. Semuanya terunduh otomatis sebagai `hasil_run.zip` dan `model_emotion_mt.zip`.
4. Sel terakhir menjalankan demo Streamlit dan menampilkan link sementara `*.trycloudflare.com` untuk screenshot dan video demo.

## Hasil utama

Data uji: 765 ulasan (pembagian per produk, tidak ada produk yang muncul di dua bagian). Rata-rata ± simpangan baku 3 seed (42, 1337, 2026); TF-IDF bersifat deterministik (1 run). Sumber: `notebooks/02_final.ipynb`.

| Model | Accuracy | Macro-F1 | Recall Anger | Recall Fear | Param (M) | Inferensi (ms, GPU) |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0,614 | 0,581 | 0,567 | 0,486 | – | 1,29 |
| Bi-LSTM | 0,608 ± 0,019 | 0,567 ± 0,018 | 0,470 | 0,435 | 1,46 | 1,17 |
| TextCNN | 0,637 ± 0,013 | 0,592 ± 0,013 | 0,463 | 0,444 | 1,37 | 1,82 |
| **NusaBERT-MT (usulan)** | **0,685 ± 0,022** | **0,644 ± 0,017** | 0,493 | **0,552** | 110,65 | 15,93 |

- Keunggulan macro-F1 NusaBERT-MT atas Bi-LSTM dan TextCNN signifikan di ketiga seed (paired bootstrap 1.000×, p ≤ 0,008).
- **Antrean prioritas (Anger + Fear):** recall 0,821, precision 0,649, Precision@100 0,827; 32,2% ulasan ditandai.
- **Dampak (asumsi 1.000 ulasan/hari, 20 detik/ulasan):** ±3,77 jam baca/hari dihemat; 45,6 ulasan prioritas terlewat/hari (TextCNN 62,2).
- **Waktu respons dasbor di CPU (1 thread):** median 220 ms, p95 743 ms per ulasan; 8/8 uji fungsional lulus.
- **Keterbatasan:** recall Anger masih rendah (0,49); pada ablasi (notebook eksplorasi), varian tanpa tugas bantu dan tanpa augmentasi sedikit lebih tinggi di data uji; waktu baca masih asumsi.

## Struktur repositori

```
├── api/                 # FastAPI
├── app/                 # Streamlit
├── dashboard/           # dasbor bisnis Streamlit (demo_app.py + demo_model.py)
├── src/emotion_model.py # arsitektur model + predictor (dipakai API dan tes)
├── notebooks/           # 02_final.ipynb (utama), 01_eksplorasi.ipynb (seleksi + ablasi)
├── data/                # README (dataset diunduh dari Mendeley, tidak disertakan)
├── models/              # bobot model (tidak di-commit; unduh dari Google Drive, lihat models/README.md)
├── scripts/             # unduh model, uji latensi, uji fungsional
├── tests/               # pytest: API, antarmuka, CSV, pra-proses teks (model mini, tanpa unduhan)
├── docker/              # Dockerfile API dan UI
├── docker-compose.yml
└── requirements-*.txt   # daftar library per bagian
```

## Tes

`pip install -r requirements-dev.txt && pytest` — tes API, antarmuka, pembacaan CSV, dan pra-proses teks memakai model BERT mini acak, sehingga berjalan tanpa mengunduh model pretrained.

## Lisensi dan atribusi data

Dataset PRDECT-ID © Sutoyo dkk., dirilis dengan lisensi CC BY 4.0. File dataset tidak disertakan di repositori ini; unduh dari [Mendeley Data](https://data.mendeley.com/datasets/574v66hf2v/1).

## Video demo

[Video demo (Google Drive)](https://drive.google.com/drive/folders/1jmb4VU2rmcL_7Ekx8IG3cmmVfsdibK9U?usp=sharing)
