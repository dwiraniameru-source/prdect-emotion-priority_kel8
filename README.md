# Prioritas Ulasan E-Commerce dengan Transformer Multi-Task

Tugas Besar Deep Learning. Sistem mengklasifikasikan **5 emosi** (Anger, Fear, Happy, Love, Sadness) pada ulasan produk berbahasa Indonesia, lalu menandai ulasan **Anger/Fear sebagai prioritas** agar tim layanan pelanggan menanganinya lebih dulu. Keputusan akhir tetap pada manusia.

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
    H[Hugging Face Hub] -. unduh bobot model .-> M
```

## Menjalankan prototipe (5 langkah)

1. Clone repositori: `git clone <url-repo> && cd <nama-repo>`
2. Ambil model hasil pelatihan ke `models/emotion-mt/`, salah satu dari:
   - `pip install huggingface_hub && HF_MODEL_REPO=<akun>/prdect-emotion-mt python scripts/download_model.py`, atau
   - salin folder `models/emotion-mt` hasil notebook.
3. Jalankan: `docker compose up --build`
4. Buka antarmuka di http://localhost:8501 dan dokumentasi API di http://localhost:8000/docs
5. (Opsional) Uji: `python scripts/uji_fungsional.py` dan `python scripts/benchmark_latency.py --n 100`

**Dasbor bisnis (Streamlit, tanpa API):** `pip install -r requirements-api.txt -r requirements-app.txt`, lalu `streamlit run dashboard/demo_app.py`. Dasbor memuat `models/emotion-mt` langsung dan berisi halaman Ringkasan (grafik emosi, topik keluhan, antrean prioritas), Analisis Ulasan, Unggah CSV, dan Cara Kerja. Versi yang sama dijalankan di akhir `notebooks/02_final.ipynb` lewat link Colab.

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
3. Hasil: tabel di `outputs/tables/`, gambar di `outputs/figures/`, model di `models/emotion-mt/`, serta `DATA_CARD.md` dan `MODEL_CARD.md`. Semuanya terunduh otomatis sebagai `hasil_run.zip` dan `model_emotion_mt.zip`.
4. Sel terakhir menjalankan demo Streamlit dan menampilkan link sementara `*.trycloudflare.com` untuk screenshot dan video demo.

## Hasil utama

> Isi tabel ini dari `outputs/tables/tabel4_kinerja_uji.csv` setelah notebook dijalankan dalam mode `full`.

| Model | Accuracy | Macro-F1 | Param (M) | Inferensi (ms) |
|---|---|---|---|---|
| TF-IDF + LR | | | – | |
| Bi-LSTM | | | | |
| TextCNN | | | | |
| **NusaBERT-MT (usulan)** | | | | |

## Struktur repositori

```
├── api/                 # FastAPI
├── app/                 # Streamlit
├── src/emotion_model.py # arsitektur model + predictor (dipakai API dan tes)
├── notebooks/           # 02_final.ipynb (utama), 01_eksplorasi.ipynb (seleksi + ablasi)
├── data/                # dataset + splits/ + timing_study.csv
├── models/              # bobot model (tidak di-commit; unduh dari Hugging Face Hub)
├── scripts/             # unduh model, uji latensi, uji fungsional
├── tests/               # pytest: API, antarmuka, CSV, pra-proses teks (model mini, tanpa unduhan)
├── docker/              # Dockerfile API dan UI
├── docker-compose.yml
├── DATA_CARD.md, MODEL_CARD.md
└── .github/workflows/ci.yml
```

## Tes

`pip install -r requirements-dev.txt && pytest` — tes API, antarmuka, pembacaan CSV, dan pra-proses teks memakai model BERT mini acak, sehingga berjalan di CI tanpa mengunduh model pretrained.

## Lisensi dan atribusi data

Dataset PRDECT-ID © Sutoyo dkk., dirilis dengan lisensi CC BY 4.0 dan didistribusikan ulang di `data/` dengan atribusi ini.

## Video demo

[tautan video demo]
