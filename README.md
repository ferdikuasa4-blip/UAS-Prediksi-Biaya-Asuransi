# Prediksi Biaya Asuransi Kesehatan (Regresi)
**Project UAS Individu Pembelajaran Mesin**  
Program Studi Informatika, Fakultas Sains dan Teknologi  
Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar

> **Catatan Revisi UTS:** Tema ini merupakan revisi pasca-UTS berdasarkan masukan dosen agar solusi yang diangkat lebih bermanfaat dan relevan di dunia nyata.

## 1. Masalah, Pengguna, dan Target
- **Masalah:** Estimasi biaya medis tahunan calon nasabah masih sulit ditentukan secara konsisten karena dipengaruhi banyak faktor sekaligus.
- **Pengguna:** Perusahaan asuransi (estimasi risiko premi) dan calon nasabah (simulasi biaya kesehatan).
- **Target (Regresi):** `charges` — biaya medis tahunan yang ditagihkan asuransi (satuan USD).
- **Metrik Utama:** **MAE** (*Mean Absolute Error*) karena langsung menunjukkan rata-rata meleset prediksi dalam satuan USD. Metrik pendukung: **RMSE** dan **R²**.

## 2. Sumber Dataset
- Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance
- Mirror GitHub (CSV langsung): https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv
- Jumlah data mentah: 1.338 baris, 7 kolom (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`).

## 3. Struktur Folder
```text
project_uas/
├── config.json                             # Seed, split, parameter CV, path file
├── requirements.txt                        # Dependensi Python
├── train.py                                # Training, tuning CV, evaluasi, 4 grafik PNG
├── predict.py                              # Inferensi data baru memakai model tersimpan
├── README.md                               # Dokumentasi & cara menjalankan
├── data/
│   └── insurance.csv                       # Otomatis diunduh oleh train.py jika belum ada
├── models/
│   └── model_asuransi.joblib               # Pipeline preprocessing + model terbaik
├── outputs/
│   ├── hasil_evaluasi.json                 # Metrik MAE, RMSE, R2 & best_params
│   ├── contoh_prediksi.csv                 # 3 contoh prediksi representatif data test
│   ├── perbandingan_model.png
│   ├── aktual_vs_prediksi.png
│   ├── distribusi_error.png
│   └── feature_importance.png
├── Presentasi_UAS_Prediksi_Asuransi.pptx   # Template presentasi 5 slide (maks 5 menit)
└── NIM_Nama_ProjectUAS_PM.pdf              # Draf laporan PDF (3 halaman)
```

## 4. Cara Menjalankan
```bash
# 1. Buat virtual environment (opsional tapi disarankan)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan training, tuning CV, evaluasi, dan pembuatan grafik
python train.py

# 4. Uji inferensi pada data baru menggunakan pipeline tersimpan
python predict.py
```

## 5. Ringkasan Pipeline Anti Data Leakage
- Baris duplikat persis dihapus terlebih dahulu.
- Data dibagi **80% Train / 20% Test** (`random_state=42`).
- `SimpleImputer`, `StandardScaler`, dan `OneHotEncoder(drop="first", handle_unknown="ignore")` dibungkus dalam `ColumnTransformer` + `Pipeline`, sehingga hanya di-`fit` pada **data train**.
- Penyetelan parameter (`Ridge` dan `RandomForestRegressor`) memakai **5-fold GridSearchCV** khusus pada data train.

## 6. Pernyataan Penggunaan AI
Sebagian kerangka kode (`train.py`, `predict.py`), dokumentasi, draf slide, dan draf laporan disusun dengan bantuan asisten AI. Seluruh eksekusi pelatihan model, verifikasi angka evaluasi, pemahaman kode, dan penyesuaian akhir dilakukan oleh mahasiswa.
