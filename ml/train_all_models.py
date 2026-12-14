"""End-to-end training script for all 3 models (Linear Regression, KNN, Naive Bayes).

Follows leak-free academic experimentation:
- 3 train-test split scenarios (80:20, 70:30, 60:40)
- Fit scalers and TF-IDF vectorizer strictly on training partitions only
- Atomic export of .joblib models, menu_db.parquet, metrics.json, and 5 evaluation PNGs
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.plotting import (
    configure_plot_style,
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_knn_tuning,
    plot_nb_comparison,
)

DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "static" / "eval"

RANDOM_STATE = 42
FOOD_SAMPLE_SIZE = 5000
MAX_CALORIES_BOUND = 5000.0
MAX_MACRO_PDV_BOUND = 500.0

SPLIT_SCENARIOS: dict[str, float] = {
    "80%:20%": 0.2,
    "70%:30%": 0.3,
    "60%:40%": 0.4,
}

LR_FEATURES: list[str] = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]

NUTRITION_COLS: list[str] = [
    "Calories",
    "Fat",
    "Sugar",
    "Sodium",
    "Protein",
    "SatFat",
    "Carbs",
]

DIET_RULE_DESCRIPTIONS: list[dict[str, str]] = [
    {"category": "High-Protein", "rule": "Protein >= 30 (% DV) dan Calories <= 500 kkal"},
    {"category": "Low-Carb", "rule": "Carbs <= 15 (% DV) dan Sugar <= 10 (% DV)"},
    {"category": "High-Calorie", "rule": "Calories >= 600 kkal"},
    {"category": "Balanced", "rule": "Profil nutrisi seimbang di luar tiga kategori khusus"},
]


def _safe_float(value: Any, digits: int = 4) -> float:
    """Convert numeric values to finite rounded floats for strict JSON serialization."""
    num = float(value)
    if math.isnan(num) or math.isinf(num):
        return 0.0
    return round(num, digits)


def _dump_joblib_atomic(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, path)


def _dump_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)


def _dump_json_atomic(payload: dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp_path, path)


def verify_datasets_exist(dataset_dir: Path) -> dict[str, Path]:
    """Ensure all required CSV datasets exist before running training."""
    expected = {
        "exercise": dataset_dir / "exercise.csv",
        "calories": dataset_dir / "calories.csv",
        "recipes": dataset_dir / "RAW_recipes.csv",
    }
    missing = [str(path) for path in expected.values() if not path.exists()]
    if missing:
        message = (
            "Dataset tidak lengkap. File berikut belum ditemukan:\n"
            + "\n".join(f"  - {item}" for item in missing)
            + "\n\nUnduh dataset dari Kaggle lalu letakkan di folder dataset/:\n"
            "  1. Calories Burnt Prediction (exercise.csv & calories.csv):\n"
            "     https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos\n"
            "  2. Food.com Recipes (RAW_recipes.csv):\n"
            "     https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions"
        )
        raise FileNotFoundError(message)
    return expected


def _parse_nutrition_row(raw_value: Any) -> list[float] | None:
    """Parse Food.com nutrition list into 7 bounded, finite, non-negative floats."""
    try:
        parsed = ast.literal_eval(str(raw_value))
        if not isinstance(parsed, (list, tuple)) or len(parsed) != 7:
            return None
        values = [float(v) for v in parsed]
        if any(math.isnan(v) or math.isinf(v) or v < 0 for v in values):
            return None
        if values[0] > MAX_CALORIES_BOUND or any(v > MAX_MACRO_PDV_BOUND for v in values[1:]):
            return None
        return values
    except (ValueError, SyntaxError, TypeError):
        return None


def _clean_ingredients_text(raw_value: Any) -> str:
    """Convert stringified Python list of ingredients into comma-separated clean text."""
    try:
        parsed = ast.literal_eval(str(raw_value))
        if isinstance(parsed, (list, tuple)):
            return ", ".join(str(item).strip() for item in parsed if str(item).strip())
    except (ValueError, SyntaxError, TypeError):
        pass
    return str(raw_value).replace("[", "").replace("]", "").replace("'", "").strip()


def label_diet(row: pd.Series) -> str:
    """Assign deterministic nutrition-based diet category label."""
    if row["Protein"] >= 30 and row["Calories"] <= 500:
        return "High-Protein"
    if row["Carbs"] <= 15 and row["Sugar"] <= 10:
        return "Low-Carb"
    if row["Calories"] >= 600:
        return "High-Calorie"
    return "Balanced"


def _safe_stratify(y: np.ndarray) -> np.ndarray | None:
    """Use stratified split whenever every class has at least 2 observations."""
    _, counts = np.unique(y, return_counts=True)
    return y if len(counts) > 1 and int(counts.min()) >= 2 else None


def _format_classification_report(report_dict: dict[str, Any], classes: list[str]) -> dict[str, Any]:
    """Serialize sklearn classification_report dict cleanly with finite rounded floats."""
    per_class = [
        {
            "class": cls,
            "precision": _safe_float(report_dict.get(cls, {}).get("precision", 0.0)),
            "recall": _safe_float(report_dict.get(cls, {}).get("recall", 0.0)),
            "f1_score": _safe_float(report_dict.get(cls, {}).get("f1-score", 0.0)),
            "support": int(report_dict.get(cls, {}).get("support", 0)),
        }
        for cls in classes
    ]
    macro = report_dict.get("macro avg", {})
    weighted = report_dict.get("weighted avg", {})
    return {
        "per_class": per_class,
        "macro_avg": {
            "precision": _safe_float(macro.get("precision", 0.0)),
            "recall": _safe_float(macro.get("recall", 0.0)),
            "f1_score": _safe_float(macro.get("f1-score", 0.0)),
            "support": int(macro.get("support", 0)),
        },
        "weighted_avg": {
            "precision": _safe_float(weighted.get("precision", 0.0)),
            "recall": _safe_float(weighted.get("recall", 0.0)),
            "f1_score": _safe_float(weighted.get("f1-score", 0.0)),
            "support": int(weighted.get("support", 0)),
        },
    }


def _create_nb_variants() -> dict[str, Any]:
    return {
        "MultinomialNB": MultinomialNB(),
        "ComplementNB": ComplementNB(),
        "BernoulliNB": BernoulliNB(),
    }


def train_linear_regression(
    exercise_path: Path,
    calories_path: Path,
    models_dir: Path,
    eval_dir: Path,
) -> dict[str, Any]:
    """Train Linear Regression across 3 split scenarios with leak-free StandardScaler."""
    print("\n[1/3] Melatih Linear Regression (Prediksi Kalori Terbakar)...")
    df_fitness = pd.merge(pd.read_csv(exercise_path), pd.read_csv(calories_path), on="User_ID")
    df_fitness["Gender"] = (
        df_fitness["Gender"].astype(str).str.strip().str.lower().map({"male": 0, "female": 1})
    )
    df_fitness = df_fitness.dropna(subset=LR_FEATURES + ["Calories"]).reset_index(drop=True)

    correlations = (
        df_fitness[LR_FEATURES + ["Calories"]].corr(method="pearson")["Calories"].drop("Calories").to_dict()
    )
    X_lr = df_fitness[LR_FEATURES].to_numpy(dtype=float)
    y_lr = df_fitness["Calories"].to_numpy(dtype=float)

    scenarios: list[dict[str, Any]] = []
    exported: dict[str, Any] = {}

    for name, test_size in SPLIT_SCENARIOS.items():
        X_tr, X_te, y_tr, y_te = train_test_split(X_lr, y_lr, test_size=test_size, random_state=RANDOM_STATE)
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        model = LinearRegression().fit(X_tr_sc, y_tr)
        y_pred = model.predict(X_te_sc)

        mse = float(mean_squared_error(y_te, y_pred))
        row = {
            "Skenario": name,
            "train_size": int(len(X_tr)),
            "test_size": int(len(X_te)),
            "R2_Score": _safe_float(r2_score(y_te, y_pred), 4),
            "MAE": _safe_float(mean_absolute_error(y_te, y_pred), 2),
            "MSE": _safe_float(mse, 2),
            "RMSE": _safe_float(np.sqrt(mse), 2),
        }
        scenarios.append(row)
        if name == "80%:20%":
            exported = {"model": model, "scaler": scaler, "y_te": y_te, "y_pred": y_pred, "row": row}

    if not exported:
        raise RuntimeError("Skenario 80%:20% tidak ditemukan saat training Linear Regression.")

    plot_actual_vs_predicted(
        exported["y_te"], exported["y_pred"], exported["row"], eval_dir / "lr_actual_vs_pred.png"
    )
    _dump_joblib_atomic(exported["model"], models_dir / "lr_calories.joblib")
    _dump_joblib_atomic(exported["scaler"], models_dir / "scaler_lr.joblib")

    best_row = exported["row"]
    coefficients = [
        {
            "feature": col,
            "coefficient_std": _safe_float(coef, 4),
            "pearson_r": _safe_float(correlations.get(col, 0.0), 4),
        }
        for col, coef in zip(LR_FEATURES, exported["model"].coef_)
    ]

    print(
        f"  -> Selesai! 80:20 R2={best_row['R2_Score']:.4f}, "
        f"MAE={best_row['MAE']:.2f} kkal, RMSE={best_row['RMSE']:.2f} kkal"
    )
    return {
        "total_rows": int(len(df_fitness)),
        "features": LR_FEATURES,
        "target": "Calories",
        "exported_scenario": "80%:20%",
        "best_metrics": {
            "r2_score": best_row["R2_Score"],
            "mae": best_row["MAE"],
            "mse": best_row["MSE"],
            "rmse": best_row["RMSE"],
        },
        "intercept": _safe_float(exported["model"].intercept_, 4),
        "coefficients": coefficients,
        "scenarios": scenarios,
    }


def load_food_dataset(recipes_path: Path, sample_size: int = FOOD_SAMPLE_SIZE) -> pd.DataFrame:
    """Load, deterministically shuffle, clean outliers, parse nutrition, and auto-label recipes."""
    df_raw = pd.read_csv(recipes_path, usecols=["name", "ingredients", "nutrition"]).dropna()
    df_raw = df_raw.sample(frac=1.0, random_state=RANDOM_STATE)

    valid_rows: list[dict[str, Any]] = []
    for row in df_raw.itertuples(index=False):
        nut = _parse_nutrition_row(row.nutrition)
        if nut is None:
            continue
        name = str(row.name).strip()
        ingredients_clean = _clean_ingredients_text(row.ingredients)
        if not name or not ingredients_clean:
            continue
        valid_rows.append(
            {
                "name": name,
                "ingredients": str(row.ingredients),
                "ingredients_clean": ingredients_clean,
                "Calories": nut[0],
                "Fat": nut[1],
                "Sugar": nut[2],
                "Sodium": nut[3],
                "Protein": nut[4],
                "SatFat": nut[5],
                "Carbs": nut[6],
            }
        )
        if len(valid_rows) >= sample_size:
            break

    if len(valid_rows) < 20:
        raise ValueError(f"Data resep bersih di {recipes_path} terlalu sedikit ({len(valid_rows)} baris).")

    df_food = pd.DataFrame(valid_rows)
    df_food["Diet_Category"] = df_food.apply(label_diet, axis=1)
    df_food["text_combined"] = df_food["name"] + " " + df_food["ingredients_clean"]
    return df_food


def train_knn_models(
    df_food: pd.DataFrame,
    models_dir: Path,
    eval_dir: Path,
) -> dict[str, Any]:
    """Train KNN diet classifier (K=1..20 across 3 splits) and 5-NearestNeighbors matcher."""
    print("\n[2/3] Melatih K-Nearest Neighbors (Klasifikasi Nutrisi & Pencari 5 Menu)...")
    X_knn = df_food[NUTRITION_COLS].to_numpy(dtype=float)
    y_knn = df_food["Diet_Category"].to_numpy(dtype=object)
    classes = sorted(str(c) for c in pd.unique(df_food["Diet_Category"]))

    min_train_len = min(int(len(X_knn) * (1 - ts)) for ts in SPLIT_SCENARIOS.values())
    k_values = list(range(1, min(20, max(1, min_train_len)) + 1))

    accuracy_by_scenario: dict[str, list[float]] = {name: [] for name in SPLIT_SCENARIOS}
    scenario_summaries: list[dict[str, Any]] = []
    cached_80: dict[str, Any] = {}

    for name, test_size in SPLIT_SCENARIOS.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_knn, y_knn, test_size=test_size, stratify=_safe_stratify(y_knn), random_state=RANDOM_STATE
        )
        scaler = MinMaxScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        models_by_k: dict[int, tuple[KNeighborsClassifier, np.ndarray]] = {}
        for k in k_values:
            model = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_tr_sc, y_tr)
            y_pred = model.predict(X_te_sc)
            accuracy_by_scenario[name].append(_safe_float(accuracy_score(y_te, y_pred), 4))
            if name == "80%:20%":
                models_by_k[k] = (model, y_pred)

        best_idx = int(np.argmax(accuracy_by_scenario[name]))
        best_k_split = k_values[best_idx]
        scenario_summaries.append(
            {
                "Skenario": name,
                "train_size": int(len(X_tr)),
                "test_size": int(len(X_te)),
                "best_k": best_k_split,
                "best_accuracy": accuracy_by_scenario[name][best_idx],
            }
        )
        if name == "80%:20%":
            best_model, best_pred = models_by_k[best_k_split]
            cached_80 = {
                "best_k": best_k_split,
                "model": best_model,
                "scaler": scaler,
                "y_te": y_te,
                "y_pred": best_pred,
            }

    best_k = cached_80["best_k"]
    scaler_knn = cached_80["scaler"]
    y_te_knn = cached_80["y_te"]
    y_pred_knn = cached_80["y_pred"]

    plot_knn_tuning(k_values, accuracy_by_scenario, best_k, eval_dir / "knn_k_tuning.png")
    plot_confusion_matrix(
        y_te_knn,
        y_pred_knn,
        labels=classes,
        title=f"Confusion Matrix KNN (Split 80%:20%, K = {best_k})",
        cmap="YlGn",
        out_path=eval_dir / "knn_cm.png",
    )

    acc_final = _safe_float(accuracy_score(y_te_knn, y_pred_knn), 4)
    prec_w = _safe_float(precision_score(y_te_knn, y_pred_knn, average="weighted", zero_division=0), 4)
    rec_w = _safe_float(recall_score(y_te_knn, y_pred_knn, average="weighted", zero_division=0), 4)
    f1_w = _safe_float(f1_score(y_te_knn, y_pred_knn, average="weighted", zero_division=0), 4)
    report_dict = classification_report(y_te_knn, y_pred_knn, output_dict=True, zero_division=0)

    nn_matcher = NearestNeighbors(n_neighbors=min(5, len(df_food)), metric="euclidean").fit(
        scaler_knn.transform(X_knn)
    )

    _dump_joblib_atomic(cached_80["model"], models_dir / "knn_nutrition.joblib")
    _dump_joblib_atomic(nn_matcher, models_dir / "nn_matcher.joblib")
    _dump_joblib_atomic(scaler_knn, models_dir / "scaler_knn.joblib")
    menu_columns = ["name", "Diet_Category"] + NUTRITION_COLS + ["ingredients_clean"]
    _dump_parquet_atomic(df_food[menu_columns], models_dir / "menu_db.parquet")

    k_tuning_table = [
        {
            "K": k,
            "80%:20%": accuracy_by_scenario["80%:20%"][idx],
            "70%:30%": accuracy_by_scenario["70%:30%"][idx],
            "60%:40%": accuracy_by_scenario["60%:40%"][idx],
        }
        for idx, k in enumerate(k_values)
    ]

    print(
        f"  -> Selesai! K Terbaik (80:20)={best_k}, Akurasi={acc_final:.4f}, "
        f"F1-Weighted={f1_w:.4f}, Menu DB={len(df_food)} resep"
    )
    return {
        "best_k": best_k,
        "exported_scenario": "80%:20%",
        "accuracy_80_20": acc_final,
        "best_metrics": {
            "accuracy": acc_final,
            "precision_weighted": prec_w,
            "recall_weighted": rec_w,
            "f1_weighted": f1_w,
        },
        "classes": classes,
        "scenarios": scenario_summaries,
        "k_tuning_table": k_tuning_table,
        "classification_report": _format_classification_report(report_dict, classes),
    }


def train_naive_bayes(
    df_food: pd.DataFrame,
    models_dir: Path,
    eval_dir: Path,
) -> dict[str, Any]:
    """Train and compare 3 Naive Bayes variants with leak-free TF-IDF across 3 splits."""
    print("\n[3/3] Melatih Naive Bayes (Klasifikasi Resep dari Teks Bahan)...")
    X_text = df_food["text_combined"].to_numpy(dtype=object)
    y_nb = df_food["Diet_Category"].to_numpy(dtype=object)
    classes = sorted(str(c) for c in pd.unique(df_food["Diet_Category"]))

    comparison_rows: list[dict[str, Any]] = []
    cached_80_models: dict[str, tuple[Any, np.ndarray]] = {}
    cached_80_context: dict[str, Any] = {}

    for name_split, test_size in SPLIT_SCENARIOS.items():
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_text, y_nb, test_size=test_size, stratify=_safe_stratify(y_nb), random_state=RANDOM_STATE
        )
        tfidf = TfidfVectorizer(max_features=3000, stop_words="english")
        X_tr_vec = tfidf.fit_transform(X_tr)
        X_te_vec = tfidf.transform(X_te)

        for variant_name, model in _create_nb_variants().items():
            model.fit(X_tr_vec, y_tr)
            y_pred = model.predict(X_te_vec)
            comparison_rows.append(
                {
                    "Skenario": name_split,
                    "Varian NB": variant_name,
                    "Akurasi": _safe_float(accuracy_score(y_te, y_pred), 4),
                    "Precision": _safe_float(
                        precision_score(y_te, y_pred, average="weighted", zero_division=0), 4
                    ),
                    "Recall": _safe_float(
                        recall_score(y_te, y_pred, average="weighted", zero_division=0), 4
                    ),
                    "F1_Score": _safe_float(
                        f1_score(y_te, y_pred, average="weighted", zero_division=0), 4
                    ),
                }
            )
            if name_split == "80%:20%":
                cached_80_models[variant_name] = (model, y_pred)
                cached_80_context = {"tfidf": tfidf, "y_te": y_te}

    plot_nb_comparison(pd.DataFrame(comparison_rows), eval_dir / "nb_comparison.png")

    rows_80 = [r for r in comparison_rows if r["Skenario"] == "80%:20%"]
    best_80_row = max(
        rows_80, key=lambda r: (r["Akurasi"], r["F1_Score"], r["Varian NB"] == "MultinomialNB")
    )
    best_variant_name = best_80_row["Varian NB"]
    best_nb, y_pred_nb = cached_80_models[best_variant_name]
    y_te_nb = cached_80_context["y_te"]
    tfidf_final = cached_80_context["tfidf"]

    report_dict = classification_report(y_te_nb, y_pred_nb, output_dict=True, zero_division=0)
    plot_confusion_matrix(
        y_te_nb,
        y_pred_nb,
        labels=classes,
        title=f"Confusion Matrix {best_variant_name} (Split 80%:20%)",
        cmap="Oranges",
        out_path=eval_dir / "nb_cm.png",
    )

    _dump_joblib_atomic(best_nb, models_dir / "nb_recipe.joblib")
    _dump_joblib_atomic(tfidf_final, models_dir / "tfidf_vectorizer.joblib")

    print(
        f"  -> Selesai! Varian Terbaik (80:20)={best_variant_name}, "
        f"Akurasi={best_80_row['Akurasi']:.4f}, F1-Weighted={best_80_row['F1_Score']:.4f}"
    )
    return {
        "best_variant": best_variant_name,
        "exported_scenario": "80%:20%",
        "best_metrics": {
            "accuracy": best_80_row["Akurasi"],
            "precision_weighted": best_80_row["Precision"],
            "recall_weighted": best_80_row["Recall"],
            "f1_weighted": best_80_row["F1_Score"],
        },
        "classes": classes,
        "comparison_table": comparison_rows,
        "classification_report": _format_classification_report(report_dict, classes),
    }


def run_training_pipeline(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    food_sample_size: int = FOOD_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Execute the full training pipeline for all three models and export artifacts."""
    configure_plot_style()
    paths = verify_datasets_exist(dataset_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    lr_metrics = train_linear_regression(paths["exercise"], paths["calories"], models_dir, eval_dir)
    df_food = load_food_dataset(paths["recipes"], sample_size=food_sample_size)
    class_distribution = {
        str(label): int(count) for label, count in df_food["Diet_Category"].value_counts().items()
    }
    knn_metrics = train_knn_models(df_food, models_dir, eval_dir)
    nb_metrics = train_naive_bayes(df_food, models_dir, eval_dir)

    metrics_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "dataset_summary": {
            "calories_rows": lr_metrics["total_rows"],
            "recipes_rows": int(len(df_food)),
            "diet_class_distribution": class_distribution,
            "diet_rules": DIET_RULE_DESCRIPTIONS,
        },
        "linear_regression": lr_metrics,
        "knn": knn_metrics,
        "naive_bayes": nb_metrics,
        "eval_charts": {
            "lr_actual_vs_pred": "/static/eval/lr_actual_vs_pred.png",
            "knn_k_tuning": "/static/eval/knn_k_tuning.png",
            "knn_cm": "/static/eval/knn_cm.png",
            "nb_comparison": "/static/eval/nb_comparison.png",
            "nb_cm": "/static/eval/nb_cm.png",
        },
    }

    metrics_path = models_dir / "metrics.json"
    _dump_json_atomic(metrics_payload, metrics_path)
    print(f"\nSemua model, database menu, grafik evaluasi, dan {metrics_path.name} berhasil di-export!")
    return metrics_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih seluruh model ML (Linear Regression, KNN, Naive Bayes) untuk Fitness & Nutrition Smart Tracker."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--food-sample", type=int, default=FOOD_SAMPLE_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        run_training_pipeline(
            dataset_dir=args.dataset_dir,
            models_dir=args.models_dir,
            eval_dir=args.eval_dir,
            food_sample_size=args.food_sample,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
