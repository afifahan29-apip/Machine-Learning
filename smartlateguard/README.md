# SmartLateGuard

Aplikasi web untuk memprediksi **risiko keterlambatan pengiriman paket** (Tugas Besar Machine Learning, Part 3).
Dataset: E-Commerce Shipping Data (Kaggle). Model: Random Forest hasil tuning (Part 2). Kelas 1 = terlambat.

Alur: Google Colab → `model/model_delay.pth` → API Flask (`app.py`) → antarmuka Vue.js (`static/index.html`).

## Menjalankan
1. Salin `model_delay.pth` dari Colab ke folder `model/`.
2. Pastikan versi scikit-learn di `requirements.txt` sama dengan Colab.
3. Jalankan:
```
pip install -r requirements.txt
python app.py
```
4. Buka http://localhost:5000

## Endpoint
- `GET /api/health` status model
- `GET /api/schema` daftar input
- `POST /api/predict` JSON berisi 9 fitur + `threshold` (opsional, default 0.5)

## Uji
`python tests/test_app.py` (memakai model sementara, bukan model asli).

## Catatan
- Fitur `biaya_per_kg` dan `diskon_per_biaya` dihitung otomatis di `app.py`, sama seperti di notebook.
- Antarmuka memuat Vue 3 dari CDN (butuh internet).
- `.pth` berisi pipeline scikit-learn yang disimpan dengan `torch.save`, jadi `torch` dibutuhkan untuk memuatnya.
- Hasil adalah estimasi, bukan kepastian.
