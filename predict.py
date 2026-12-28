"""
Skrip Inferensi: Prediksi Biaya Asuransi Kesehatan untuk Data Baru
Memuat model dan preprocessing yang sudah tersimpan di models/model_asuransi.joblib
"""

import json
import joblib
import pandas as pd


def predict_new_customers(model_path: str = "models/model_asuransi.joblib") -> None:
    pipeline = joblib.load(model_path)

    # Contoh data calon nasabah baru (tidak pernah dilihat saat training)
    new_data = pd.DataFrame(
        [
            {"age": 25, "sex": "female", "bmi": 22.4, "children": 0, "smoker": "no", "region": "southwest"},
            {"age": 48, "sex": "male", "bmi": 32.1, "children": 2, "smoker": "yes", "region": "southeast"},
            {"age": 60, "sex": "female", "bmi": 27.8, "children": 1, "smoker": "no", "region": "northwest"},
        ]
    )

    preds = pipeline.predict(new_data)
    new_data["prediksi_biaya_usd"] = [round(float(p), 2) for p in preds]

    print("=== Hasil Prediksi Data Baru ===")
    print(new_data.to_string(index=False))


if __name__ == "__main__":
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    predict_new_customers(cfg["model_output_path"])
