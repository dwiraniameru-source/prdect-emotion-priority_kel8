| No | Skenario | Diharapkan | Hasil | Status |
|---|---|---|---|---|
| 1 | Ulasan normal (negatif) | HTTP 200 | HTTP 200 | Lulus |
| 2 | Ulasan normal (positif) | HTTP 200 | HTTP 200 | Lulus |
| 3 | Input kosong | HTTP 422 | HTTP 422 | Lulus |
| 4 | Hanya spasi | HTTP 422 | HTTP 422 | Lulus |
| 5 | Teks sangat panjang (>2000 karakter) | HTTP 422 | HTTP 422 | Lulus |
| 6 | Hanya emoji | HTTP 200 | HTTP 200 | Lulus |
| 7 | Bahasa campuran | HTTP 200 | HTTP 200 | Lulus |
| 8 | Huruf berulang dan URL | HTTP 200 | HTTP 200 | Lulus |
| 9 | Batch 3 ulasan | HTTP 200 | HTTP 200 | Lulus |
| 10 | Batch kosong | HTTP 422 | HTTP 422 | Lulus |
| 11 | Batch > 500 ulasan | HTTP 422 | HTTP 422 | Lulus |
| 12 | Feedback ke ID yang tidak ada | HTTP 404 | HTTP 404 | Lulus |
| 13 | Health check | HTTP 200 | HTTP 200 | Lulus |
