"""SmartLateGuard: API prediksi risiko keterlambatan pengiriman paket.

Alur (CRISP-DM, tahap Deployment):
Google Colab -> model_delay.pth -> Flask API (file ini) -> antarmuka web Vue.js (static/index.html)
"""
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model" / "model_delay.pth"))

app = Flask(__name__, static_folder=str(BASE_DIR / "static"), static_url_path="")

# Definisi input. Nama kolom HARUS sama dengan yang dipakai saat melatih model di Colab.
# "range" hanya dipakai untuk peringatan (rentang umum data latih), bukan batas keras.
FIELDS = [
    {"name": "Warehouse_block", "label": "Blok gudang", "type": "select", "options": ["A", "B", "C", "D", "F"]},
    {"name": "Mode_of_Shipment", "label": "Moda pengiriman", "type": "select", "options": ["Flight", "Road", "Ship"]},
    {"name": "Product_importance", "label": "Prioritas produk", "type": "select", "options": ["low", "medium", "high"]},
    {"name": "Gender", "label": "Jenis kelamin pelanggan", "type": "select", "options": ["F", "M"]},
    {"name": "Customer_care_calls", "label": "Jumlah panggilan customer care", "type": "int", "min": 0, "max": 50, "range": [2, 7]},
    {"name": "Prior_purchases", "label": "Jumlah pembelian sebelumnya", "type": "int", "min": 0, "max": 100, "range": [2, 10]},
    {"name": "Cost_of_the_Product", "label": "Biaya produk", "type": "float", "min": 1, "max": 100000, "range": [96, 310]},
    {"name": "Discount_offered", "label": "Diskon yang ditawarkan", "type": "float", "min": 0, "max": 100, "range": [1, 65]},
    {"name": "Weight_in_gms", "label": "Berat paket (gram)", "type": "float", "min": 1, "max": 1000000, "range": [1001, 7846]},
]

model = None
model_error = None


def load_model():
    global model, model_error
    try:
        if str(MODEL_PATH).endswith(".pth"):
            import torch  # model disimpan dengan torch.save (pipeline scikit-learn)
            model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        else:
            model = joblib.load(MODEL_PATH)
        model_error = None
    except FileNotFoundError:
        model = None
        model_error = f"File model tidak ditemukan di {MODEL_PATH}. Letakkan model_delay.pth dari Colab di folder model/."
    except Exception as exc:  # versi scikit-learn berbeda, file rusak, dsb.
        model = None
        model_error = f"Model gagal dimuat: {type(exc).__name__}: {exc}"


load_model()


def validate(payload):
    """Mengembalikan (nilai_bersih, daftar_error, daftar_peringatan)."""
    values, errors, warnings = {}, [], []
    for f in FIELDS:
        name, raw = f["name"], payload.get(f["name"])
        if raw is None or raw == "":
            errors.append(f"{f['label']} wajib diisi.")
            continue
        if f["type"] == "select":
            if raw not in f["options"]:
                errors.append(f"{f['label']} harus salah satu dari: {', '.join(f['options'])}.")
            else:
                values[name] = raw
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{f['label']} harus berupa angka.")
            continue
        if f["type"] == "int":
            if num != int(num):
                errors.append(f"{f['label']} harus bilangan bulat.")
                continue
            num = int(num)
        if not (f["min"] <= num <= f["max"]):
            errors.append(f"{f['label']} harus di antara {f['min']} dan {f['max']}.")
            continue
        lo, hi = f["range"]
        if not (lo <= num <= hi):
            warnings.append(f"{f['label']} ({num:g}) di luar rentang umum data latih ({lo}-{hi}); prediksi kurang andal.")
        values[name] = num
    return values, errors, warnings


def build_frame(values):
    """Susun satu baris data dengan feature engineering yang SAMA seperti di notebook Colab."""
    row = dict(values)
    berat_kg = max(row["Weight_in_gms"] / 1000, 0.001)
    row["biaya_per_kg"] = row["Cost_of_the_Product"] / berat_kg
    row["diskon_per_biaya"] = row["Discount_offered"] / max(row["Cost_of_the_Product"], 1)
    return pd.DataFrame([row])


@app.get("/api/health")
def health():
    return jsonify({
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model is not None else None,
        "error": model_error,
    })


@app.get("/api/schema")
def schema():
    return jsonify({"fields": FIELDS, "default_threshold": 0.5})


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify({"error": model_error or "Model belum dimuat."}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Body permintaan harus berupa JSON."}), 400

    values, errors, warnings = validate(payload)
    if errors:
        return jsonify({"error": "Input tidak valid.", "details": errors}), 400

    try:
        threshold = float(payload.get("threshold", 0.5))
    except (TypeError, ValueError):
        return jsonify({"error": "threshold harus berupa angka.", "details": []}), 400
    threshold = min(max(threshold, 0.05), 0.95)

    frame = build_frame(values)
    classes = list(model.classes_)
    p_late = float(model.predict_proba(frame)[0][classes.index(1)])  # kelas 1 = terlambat
    late = p_late >= threshold

    return jsonify({
        "probability_late": round(p_late, 4),
        "threshold": round(threshold, 2),
        "prediction": "terlambat" if late else "tepat waktu",
        "confidence": round(p_late if late else 1 - p_late, 4),
        "recommendation": (
            "Prioritaskan paket ini pada rute dan armada, serta kirim notifikasi proaktif ke pelanggan."
            if late else
            "Risiko keterlambatan rendah pada threshold ini; proses pengiriman dapat berjalan normal."
        ),
        "warnings": warnings,
    })


@app.get("/")
def index():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=bool(os.environ.get("FLASK_DEBUG")))
