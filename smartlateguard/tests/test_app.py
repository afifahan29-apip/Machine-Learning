"""Uji API. Jalankan: python -m unittest discover -s tests

Uji memakai model sementara yang dilatih pada data acak di folder temporer,
bukan model asli Anda. Hasil probabilitasnya hanya untuk menguji alur kode.
"""
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NUM = ["Customer_care_calls", "Cost_of_the_Product", "Prior_purchases", "Discount_offered",
       "Weight_in_gms", "biaya_per_kg", "diskon_per_biaya"]
CAT = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]


def make_dummy_model(path):
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "Warehouse_block": rng.choice(list("ABCDF"), n),
        "Mode_of_Shipment": rng.choice(["Flight", "Road", "Ship"], n),
        "Product_importance": rng.choice(["low", "medium", "high"], n),
        "Gender": rng.choice(["F", "M"], n),
        "Customer_care_calls": rng.integers(2, 8, n),
        "Cost_of_the_Product": rng.integers(96, 311, n),
        "Prior_purchases": rng.integers(2, 11, n),
        "Discount_offered": rng.integers(1, 66, n),
        "Weight_in_gms": rng.integers(1001, 7847, n),
    })
    df["biaya_per_kg"] = df["Cost_of_the_Product"] / (df["Weight_in_gms"] / 1000)
    df["diskon_per_biaya"] = df["Discount_offered"] / df["Cost_of_the_Product"]
    y = (df["Discount_offered"] + rng.normal(0, 10, n) > 20).astype(int)
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])
    pipe = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=30, max_depth=4, random_state=0))])
    pipe.fit(df, y)
    joblib.dump(pipe, path)


VALID = {
    "Warehouse_block": "F", "Mode_of_Shipment": "Ship", "Product_importance": "low", "Gender": "F",
    "Customer_care_calls": 4, "Prior_purchases": 3, "Cost_of_the_Product": 180,
    "Discount_offered": 45, "Weight_in_gms": 2500,
}


def load_app(model_path):
    os.environ["MODEL_PATH"] = str(model_path)
    if "app" in sys.modules:
        del sys.modules["app"]
    return importlib.import_module("app")


class WithModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "model_delay.joblib"
        make_dummy_model(path)
        cls.app = load_app(path).app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_health_and_schema(self):
        h = self.app.get("/api/health").get_json()
        self.assertTrue(h["model_loaded"])
        s = self.app.get("/api/schema").get_json()
        self.assertEqual(len(s["fields"]), 9)

    def test_index_served(self):
        r = self.app.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"SmartLateGuard", r.data)

    def test_predict_ok(self):
        r = self.app.post("/api/predict", json=VALID)
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(0 <= d["probability_late"] <= 1)
        self.assertIn(d["prediction"], ("terlambat", "tepat waktu"))
        self.assertAlmostEqual(d["confidence"], max(d["probability_late"], 1 - d["probability_late"]), places=3)

    def test_threshold_changes_label(self):
        lo = self.app.post("/api/predict", json={**VALID, "threshold": 0.05}).get_json()
        hi = self.app.post("/api/predict", json={**VALID, "threshold": 0.95}).get_json()
        self.assertEqual(lo["prediction"], "terlambat")
        self.assertEqual(hi["prediction"], "tepat waktu")

    def test_validation_errors(self):
        bad = {**VALID, "Mode_of_Shipment": "Kapal", "Discount_offered": "abc"}
        r = self.app.post("/api/predict", json=bad)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(len(r.get_json()["details"]), 2)
        r = self.app.post("/api/predict", json={k: v for k, v in VALID.items() if k != "Gender"})
        self.assertEqual(r.status_code, 400)
        r = self.app.post("/api/predict", data="bukan json", content_type="text/plain")
        self.assertEqual(r.status_code, 400)

    def test_out_of_range_warning(self):
        d = self.app.post("/api/predict", json={**VALID, "Weight_in_gms": 20000}).get_json()
        self.assertTrue(d["warnings"])


class WithoutModel(unittest.TestCase):
    def test_missing_model_gives_503(self):
        client = load_app(Path(tempfile.gettempdir()) / "tidak_ada" / "model_delay.joblib").app.test_client()
        self.assertFalse(client.get("/api/health").get_json()["model_loaded"])
        r = client.post("/api/predict", json=VALID)
        self.assertEqual(r.status_code, 503)
        self.assertIn("model_delay.joblib", r.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
