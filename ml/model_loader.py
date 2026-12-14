"""Resilient thread-safe lazy model loader and inference helpers for FastAPI endpoints.

Never crashes at startup if .joblib/.parquet/metrics.json artifacts do not exist yet.
Automatically reloads artifacts whenever files on disk are created or updated.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "static" / "eval"

EVAL_CHART_FILES: dict[str, str] = {
    "lr_actual_vs_pred": "lr_actual_vs_pred.png",
    "knn_k_tuning": "knn_k_tuning.png",
    "knn_cm": "knn_cm.png",
    "nb_comparison": "nb_comparison.png",
    "nb_cm": "nb_cm.png",
}

MODULE_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "linear_regression": ("lr_calories.joblib", "scaler_lr.joblib"),
    "knn": ("knn_nutrition.joblib", "nn_matcher.joblib", "scaler_knn.joblib", "menu_db.parquet"),
    "naive_bayes": ("nb_recipe.joblib", "tfidf_vectorizer.joblib"),
}

REQUIRED_MENU_COLUMNS: set[str] = {
    "name",
    "Diet_Category",
    "Calories",
    "Fat",
    "Sugar",
    "Sodium",
    "Protein",
    "SatFat",
    "Carbs",
}


class ModelNotReadyError(RuntimeError):
    """Raised when required serialized model artifacts are missing or unreadable."""

    def __init__(self, module_label: str, missing_files: list[str], detail: str | None = None) -> None:
        self.module_label = module_label
        self.missing_files = missing_files
        message = detail or (
            f"Model {module_label} belum tersedia ({', '.join(missing_files)} belum ditemukan). "
            "Letakkan dataset Kaggle di folder dataset/ lalu jalankan 'python ml/train_all_models.py'."
        )
        super().__init__(message)
        self.message = message


def classify_workout_intensity(calories: float, duration: float, heart_rate: float) -> dict[str, str]:
    """Derive exercise intensity category from predicted burn rate and heart rate."""
    kcal_per_min = calories / max(duration, 1.0)
    if heart_rate >= 120 or kcal_per_min >= 9.0 or calories >= 200:
        return {
            "category": "Intensitas Tinggi",
            "description": (
                "Pembakaran energi tinggi dengan beban kardiovaskular kuat. "
                "Pastikan rehidrasi dan asupan protein pemulihan."
            ),
        }
    if heart_rate >= 98 or kcal_per_min >= 5.5 or calories >= 100:
        return {
            "category": "Intensitas Sedang",
            "description": (
                "Zona pembakaran aerobik seimbang yang efektif untuk kebugaran rutin "
                "dan pengelolaan berat badan."
            ),
        }
    return {
        "category": "Intensitas Ringan",
        "description": "Aktivitas ringan hingga pemulihan aktif dengan kebutuhan energi relatif rendah.",
    }


def _sorted_class_probabilities(
    classes: Any,
    proba_values: Any,
    predicted_category: str,
    pct_digits: int = 2,
) -> list[dict[str, Any]]:
    """Sort class probabilities deterministically with tie-breaks favoring predicted_category."""
    ranked = sorted(
        [(str(cls), float(prob)) for cls, prob in zip(classes, proba_values)],
        key=lambda pair: (pair[1], pair[0] == predicted_category),
        reverse=True,
    )
    return [
        {
            "category": cls,
            "probability": round(prob, 4),
            "percentage": round(prob * 100.0, pct_digits),
        }
        for cls, prob in ranked
    ]


class ModelRegistry:
    """Thread-safe lazy cache with file mtime/size validation for ML artifacts."""

    def __init__(
        self,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        eval_dir: Path | str = DEFAULT_EVAL_DIR,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.eval_dir = Path(eval_dir)
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[tuple[tuple[int, int], ...], dict[str, Any]]] = {}

    def _missing_files(self, key: str) -> list[str]:
        return [fname for fname in MODULE_ARTIFACTS[key] if not (self.models_dir / fname).exists()]

    def _signature(self, key: str) -> tuple[tuple[int, int], ...]:
        sig = []
        for fname in MODULE_ARTIFACTS[key]:
            stat = (self.models_dir / fname).stat()
            sig.append((stat.st_mtime_ns, stat.st_size))
        return tuple(sig)

    def _validate_knn_bundle(self, bundle: dict[str, Any]) -> None:
        menu_db = bundle["menu_db.parquet"]
        nn_matcher = bundle["nn_matcher.joblib"]
        if not isinstance(menu_db, pd.DataFrame) or menu_db.empty:
            raise ValueError("menu_db.parquet kosong atau tidak valid.")
        missing_cols = REQUIRED_MENU_COLUMNS - set(menu_db.columns)
        if missing_cols:
            raise ValueError(f"Kolom wajib hilang di menu_db.parquet: {sorted(missing_cols)}")
        expected_rows = int(getattr(nn_matcher, "n_samples_fit_", 0))
        if len(menu_db) < expected_rows:
            raise ValueError(
                f"Jumlah baris menu_db.parquet ({len(menu_db)}) lebih kecil dari index NearestNeighbors ({expected_rows})."
            )

    def _load_bundle(self, key: str, module_label: str) -> dict[str, Any]:
        with self._lock:
            missing = self._missing_files(key)
            if missing:
                self._cache.pop(key, None)
                raise ModelNotReadyError(module_label, missing)

            try:
                signature = self._signature(key)
                cached = self._cache.get(key)
                if cached is not None and cached[0] == signature:
                    return cached[1]

                bundle: dict[str, Any] = {}
                for fname in MODULE_ARTIFACTS[key]:
                    path = self.models_dir / fname
                    bundle[fname] = pd.read_parquet(path) if fname.endswith(".parquet") else joblib.load(path)

                if key == "knn":
                    self._validate_knn_bundle(bundle)
            except ModelNotReadyError:
                raise
            except Exception as exc:
                self._cache.pop(key, None)
                raise ModelNotReadyError(
                    module_label,
                    list(MODULE_ARTIFACTS[key]),
                    detail=(
                        f"Gagal memuat artefak model {module_label} ({exc}). "
                        "Jalankan ulang 'python ml/train_all_models.py' untuk membuat ulang file model."
                    ),
                ) from exc

            self._cache[key] = (signature, bundle)
            return bundle

    def _is_metrics_valid(self) -> bool:
        metrics_path = self.models_dir / "metrics.json"
        if not metrics_path.exists():
            return False
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return isinstance(data, dict)
        except (OSError, json.JSONDecodeError, ValueError):
            return False

    def get_status(self) -> dict[str, Any]:
        """Return availability status for every model bundle, metrics.json, and eval chart."""
        models_status: dict[str, dict[str, Any]] = {}
        for key in MODULE_ARTIFACTS:
            missing = self._missing_files(key)
            models_status[key] = {"ready": len(missing) == 0, "missing_files": missing}

        eval_images = {
            key: {"url": f"/static/eval/{fname}", "exists": (self.eval_dir / fname).exists()}
            for key, fname in EVAL_CHART_FILES.items()
        }
        metrics_ready = self._is_metrics_valid()
        return {
            "all_ready": all(item["ready"] for item in models_status.values()) and metrics_ready,
            "models": models_status,
            "metrics_ready": metrics_ready,
            "eval_images": eval_images,
        }

    def predict_calories(
        self,
        gender: str,
        age: float,
        height: float,
        weight: float,
        duration: float,
        heart_rate: float,
        body_temp: float,
    ) -> dict[str, Any]:
        """Run Linear Regression inference for estimated calories burnt."""
        normalized_gender = gender.strip().lower()
        if normalized_gender not in {"male", "female"}:
            raise ValueError("Gender harus 'male' atau 'female'.")

        bundle = self._load_bundle("linear_regression", "Linear Regression")
        model = bundle["lr_calories.joblib"]
        scaler = bundle["scaler_lr.joblib"]

        gender_encoded = 0.0 if normalized_gender == "male" else 1.0
        features = np.array(
            [[gender_encoded, age, height, weight, duration, heart_rate, body_temp]],
            dtype=float,
        )
        raw_prediction = float(model.predict(scaler.transform(features))[0])
        predicted_calories = round(max(0.0, raw_prediction), 2)
        intensity = classify_workout_intensity(predicted_calories, duration, heart_rate)

        return {
            "predicted_calories": predicted_calories,
            "calories_per_minute": round(predicted_calories / max(duration, 1.0), 2),
            "intensity_category": intensity["category"],
            "intensity_description": intensity["description"],
        }

    def predict_knn(
        self,
        calories: float,
        fat: float,
        sugar: float,
        sodium: float,
        protein: float,
        sat_fat: float,
        carbs: float,
    ) -> dict[str, Any]:
        """Classify diet category via KNN and retrieve Top-5 nearest recipes via Euclidean distance."""
        bundle = self._load_bundle("knn", "KNN")
        knn_model = bundle["knn_nutrition.joblib"]
        nn_matcher = bundle["nn_matcher.joblib"]
        scaler = bundle["scaler_knn.joblib"]
        menu_db: pd.DataFrame = bundle["menu_db.parquet"]

        features = np.array([[calories, fat, sugar, sodium, protein, sat_fat, carbs]], dtype=float)
        scaled = scaler.transform(features)

        predicted_category = str(knn_model.predict(scaled)[0])
        probabilities: list[dict[str, Any]] = []
        if hasattr(knn_model, "predict_proba"):
            probabilities = _sorted_class_probabilities(
                knn_model.classes_, knn_model.predict_proba(scaled)[0], predicted_category, pct_digits=1
            )

        distances, indices = nn_matcher.kneighbors(scaled)
        recommendations: list[dict[str, Any]] = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
            row = menu_db.iloc[int(idx)]
            recommendations.append(
                {
                    "rank": rank,
                    "name": str(row["name"]),
                    "diet_category": str(row["Diet_Category"]),
                    "euclidean_distance": round(float(dist), 4),
                    "calories": round(float(row["Calories"]), 1),
                    "fat": round(float(row["Fat"]), 1),
                    "sugar": round(float(row["Sugar"]), 1),
                    "sodium": round(float(row["Sodium"]), 1),
                    "protein": round(float(row["Protein"]), 1),
                    "sat_fat": round(float(row["SatFat"]), 1),
                    "carbs": round(float(row["Carbs"]), 1),
                    "ingredients": str(row["ingredients_clean"]) if "ingredients_clean" in row else "",
                }
            )

        return {
            "predicted_category": predicted_category,
            "k_neighbors": int(getattr(knn_model, "n_neighbors", 5)),
            "probabilities": probabilities,
            "recommendations": recommendations,
        }

    def predict_naive_bayes(self, recipe_text: str) -> dict[str, Any]:
        """Classify recipe diet category from name/ingredients text and return class probabilities."""
        bundle = self._load_bundle("naive_bayes", "Naive Bayes")
        nb_model = bundle["nb_recipe.joblib"]
        vectorizer = bundle["tfidf_vectorizer.joblib"]

        vec = vectorizer.transform([recipe_text.strip()])
        predicted_category = str(nb_model.predict(vec)[0])
        probabilities = _sorted_class_probabilities(
            nb_model.classes_, nb_model.predict_proba(vec)[0], predicted_category, pct_digits=2
        )
        matched_entry = next(
            (item for item in probabilities if item["category"] == predicted_category),
            probabilities[0] if probabilities else None,
        )

        feature_names = vectorizer.get_feature_names_out()
        nonzero_cols = vec.nonzero()[1]
        matched_tokens = sorted(
            [(str(feature_names[col]), round(float(vec[0, col]), 4)) for col in nonzero_cols],
            key=lambda pair: pair[1],
            reverse=True,
        )[:10]

        return {
            "predicted_category": predicted_category,
            "confidence": matched_entry["percentage"] if matched_entry else 0.0,
            "model_variant": type(nb_model).__name__,
            "probabilities": probabilities,
            "matched_tokens": [{"token": t, "tfidf": score} for t, score in matched_tokens],
        }

    def load_metrics(self) -> dict[str, Any]:
        """Load models/metrics.json gracefully alongside live artifact/image status."""
        status = self.get_status()
        metrics_path = self.models_dir / "metrics.json"
        if not metrics_path.exists():
            return {
                "available": False,
                "message": (
                    "File models/metrics.json belum tersedia. Letakkan dataset Kaggle di folder dataset/ "
                    "lalu jalankan 'python ml/train_all_models.py'."
                ),
                "status": status,
                "metrics": None,
            }

        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Format root metrics.json harus berupa JSON object.")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return {
                "available": False,
                "message": f"File models/metrics.json rusak atau tidak dapat dibaca ({exc}). Jalankan ulang training.",
                "status": status,
                "metrics": None,
            }

        return {
            "available": True,
            "message": "Metrik evaluasi berhasil dimuat.",
            "status": status,
            "metrics": data,
        }
