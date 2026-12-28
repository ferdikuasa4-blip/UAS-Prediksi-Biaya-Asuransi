"""
Training & Evaluasi Pipeline Prediksi Biaya Asuransi Kesehatan (Regresi)
Project UAS Individu Pembelajaran Mesin - UHN I Gusti Bagus Sugriwa Denpasar

Fitur utama sesuai ketentuan UAS:
1. Reproducible (random_seed dari config.json)
2. Anti data leakage: imputasi, encoding, dan scaling hanya di-fit pada data train
   melalui scikit-learn Pipeline + ColumnTransformer.
3. Validasi silang (5-fold GridSearchCV) khusus pada data train untuk tuning parameter.
4. Perbandingan 3 algoritma regresi: Linear Regression, Ridge Regression, Random Forest.
5. Evaluasi lengkap (MAE sebagai metrik utama, RMSE, R2), 3 contoh prediksi test,
   penyimpanan model+preprocessing (.joblib), dan pembuatan 4 grafik evaluasi PNG.
"""

import json
import os
import urllib.request

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dataset(config: dict) -> pd.DataFrame:
    """Memuat insurance.csv; otomatis mengunduh dari mirror GitHub jika belum ada."""
    data_path = config["data_path"]
    if not os.path.exists(data_path):
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        print(f"[INFO] {data_path} belum ditemukan. Mengunduh dari GitHub...")
        try:
            urllib.request.urlretrieve(config["data_url_github"], data_path)
            print(f"[INFO] Dataset berhasil diunduh ke {data_path}")
        except Exception as exc:
            raise FileNotFoundError(
                f"Gagal mengunduh dataset otomatis ({exc}). "
                f"Silakan unduh manual dari {config['data_url_kaggle']} "
                f"lalu simpan sebagai {data_path}"
            ) from exc
    return pd.read_csv(data_path)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Perbaikan data dasar sebelum split: hapus duplikat persis."""
    rows_before = len(df)
    missing_total = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())

    df_clean = df.drop_duplicates().reset_index(drop=True)
    rows_after = len(df_clean)

    summary = {
        "rows_before": rows_before,
        "duplicate_rows_removed": dup_count,
        "rows_after": rows_after,
        "missing_values_raw": missing_total,
    }
    return df_clean, summary


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """
    Preprocessing terpisah untuk fitur numerik dan kategorikal.
    Semua transformer ini hanya di-fit pada data train saat pipeline.fit() dipanggil.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def plot_model_comparison(results: list[dict], out_path: str) -> None:
    names = [r["model"] for r in results]
    maes = [r["MAE"] for r in results]
    rmses = [r["RMSE"] for r in results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars1 = ax.bar(x - width / 2, maes, width, label="MAE (USD)", color="#1D4ED8")
    bars2 = ax.bar(x + width / 2, rmses, width, label="RMSE (USD)", color="#0EA5E9")

    ax.set_ylabel("Kesalahan Prediksi (USD)")
    ax.set_title("Perbandingan Error Model pada Data Test (Lebih Rendah = Lebih Baik)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"${h:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_actual_vs_pred(y_true: pd.Series, y_pred: np.ndarray, model_name: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.scatter(y_true, y_pred, alpha=0.65, color="#1D4ED8", edgecolors="white", linewidth=0.5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Prediksi Sempurna (y = x)")
    ax.set_xlabel("Biaya Aktual (USD)")
    ax.set_ylabel("Biaya Prediksi (USD)")
    ax.set_title(f"Aktual vs Prediksi — {model_name}")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_residuals(y_true: pd.Series, y_pred: np.ndarray, model_name: str, out_path: str) -> None:
    residuals = y_true.values - y_pred
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.hist(residuals, bins=25, color="#0D9488", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Error = 0")
    ax.set_xlabel("Residual (Aktual - Prediksi) [USD]")
    ax.set_ylabel("Jumlah Sampel Test")
    ax.set_title(f"Distribusi Residual — {model_name}")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_feature_importance(best_pipeline: Pipeline, model_name: str, out_path: str) -> None:
    model = best_pipeline.named_steps["model"]
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        xlabel = "Tingkat Kepentingan Fitur (Feature Importance)"
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_)
        xlabel = "Magnitudo Koefisien (|coef|, Fitur Terstandar)"
    else:
        return

    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.barh([clean_names[i] for i in order], values[order], color="#2563EB")
    ax.set_xlabel(xlabel)
    ax.set_title(f"Faktor Paling Berpengaruh — {model_name}")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def select_three_examples(X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Memilih 3 contoh prediksi representatif dari data test:
    1) Prediksi paling akurat (error terkecil)
    2) Kasus menengah (error sekitar median)
    3) Kasus meleset terbesar (error terbesar - untuk bahan analisis kesalahan)
    """
    df_res = X_test.copy().reset_index(drop=True)
    df_res["aktual_usd"] = y_test.values.round(2)
    df_res["prediksi_usd"] = np.round(y_pred, 2)
    df_res["error_usd"] = np.round(df_res["aktual_usd"] - df_res["prediksi_usd"], 2)
    df_res["abs_error_usd"] = np.round(np.abs(df_res["error_usd"]), 2)
    df_res["error_pct"] = np.round((df_res["abs_error_usd"] / df_res["aktual_usd"]) * 100, 1)

    sorted_df = df_res.sort_values("abs_error_usd").reset_index(drop=True)
    idx_best = 0
    idx_mid = len(sorted_df) // 2
    idx_worst = len(sorted_df) - 1

    examples = sorted_df.iloc[[idx_best, idx_mid, idx_worst]].copy()
    examples.insert(0, "kategori_contoh", ["Akurasi Terbaik", "Error Median", "Error Terbesar"])
    return examples


def main() -> None:
    config = load_config("config.json")
    seed = config["random_seed"]
    out_dir = config["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config["model_output_path"]), exist_ok=True)

    # 1. Load & pembersihan dasar
    df_raw = ensure_dataset(config)
    df_clean, clean_summary = clean_data(df_raw)
    print("[INFO] Ringkasan pembersihan data:", json.dumps(clean_summary, indent=2))

    X = df_clean[config["numeric_features"] + config["categorical_features"]]
    y = df_clean[config["target_column"]]

    # 2. Split train & test sebelum fit preprocessing apa pun (anti data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["test_size"], random_state=seed
    )
    print(f"[INFO] Pembagian data -> Train: {len(X_train)} baris, Test: {len(X_test)} baris")

    preprocessor = build_preprocessor(config["numeric_features"], config["categorical_features"])

    # 3. Definisi 3 model kandidat
    models = {
        "Linear Regression": (
            Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())]),
            None,
        ),
        "Ridge Regression": (
            Pipeline([("preprocessor", preprocessor), ("model", Ridge())]),
            {"model__alpha": config["ridge_alpha_grid"]},
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    ("model", RandomForestRegressor(random_state=seed)),
                ]
            ),
            config["rf_param_grid"],
        ),
    }

    results = []
    fitted_pipelines = {}
    best_params_map = {}

    # 4. Training & tuning (5-fold CV khusus pada data train)
    for name, (pipe, param_grid) in models.items():
        if param_grid:
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=config["cv_folds"],
                scoring="neg_mean_absolute_error",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            cv_mae = round(-float(search.best_score_), 2)
            best_params_map[name] = search.best_params_
        else:
            best_pipe = pipe.fit(X_train, y_train)
            cv_mae = None
            best_params_map[name] = {"fit_intercept": True}

        y_pred = best_pipe.predict(X_test)
        metrics = evaluate_regression(y_test.values, y_pred)
        results.append(
            {
                "model": name,
                "cv_train_MAE": cv_mae,
                **metrics,
                "best_params": best_params_map[name],
            }
        )
        fitted_pipelines[name] = (best_pipe, y_pred)
        print(
            f"[HASIL] {name:18s} | MAE: ${metrics['MAE']:,.2f} | "
            f"RMSE: ${metrics['RMSE']:,.2f} | R2: {metrics['R2']:.4f}"
        )

    # 5. Pilih model terbaik berdasarkan metrik utama (MAE terendah)
    results_sorted = sorted(results, key=lambda r: r["MAE"])
    best_result = results_sorted[0]
    best_model_name = best_result["model"]
    best_pipeline, best_y_pred = fitted_pipelines[best_model_name]

    # Simpan model & preprocessing pipeline lengkap
    joblib.dump(best_pipeline, config["model_output_path"])
    print(f"\n[INFO] Model terbaik: {best_model_name} (MAE=${best_result['MAE']:,.2f})")
    print(f"[INFO] Pipeline disimpan ke: {config['model_output_path']}")

    # 6. 3 contoh prediksi & analisis kesalahan
    examples_df = select_three_examples(X_test, y_test, best_y_pred)
    examples_csv = os.path.join(out_dir, "contoh_prediksi.csv")
    examples_df.to_csv(examples_csv, index=False)
    print("\n[INFO] 3 Contoh Prediksi pada Data Test:")
    print(examples_df.to_string(index=False))

    # 7. Simpan ringkasan evaluasi JSON & buat 4 grafik PNG
    summary_payload = {
        "data_cleaning": clean_summary,
        "split": {"train_rows": len(X_train), "test_rows": len(X_test), "seed": seed},
        "primary_metric": config["primary_metric"],
        "best_model": best_model_name,
        "model_results": results_sorted,
    }
    with open(os.path.join(out_dir, "hasil_evaluasi.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    plot_model_comparison(results_sorted, os.path.join(out_dir, "perbandingan_model.png"))
    plot_actual_vs_pred(
        y_test, best_y_pred, best_model_name, os.path.join(out_dir, "aktual_vs_prediksi.png")
    )
    plot_residuals(
        y_test, best_y_pred, best_model_name, os.path.join(out_dir, "distribusi_error.png")
    )
    plot_feature_importance(
        best_pipeline, best_model_name, os.path.join(out_dir, "feature_importance.png")
    )
    print(f"\n[INFO] Semua grafik dan hasil evaluasi disimpan di folder '{out_dir}/'")


if __name__ == "__main__":
    main()
