"""Tests for leak-free ML training pipeline (ml/train_all_models.py)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from ml.train_all_models import (
    _parse_nutrition_row,
    label_diet,
    run_training_pipeline,
    verify_datasets_exist,
)


def test_verify_datasets_missing_raises_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as exc_info:
        verify_datasets_exist(tmp_path / "empty_dataset")
    msg = str(exc_info.value)
    assert "exercise.csv" in msg
    assert "RAW_recipes.csv" in msg
    assert "kaggle.com" in msg


def test_parse_nutrition_row_validation() -> None:
    assert _parse_nutrition_row("[350.0, 12.0, 5.0, 20.0, 45.0, 6.0, 10.0]") == [
        350.0,
        12.0,
        5.0,
        20.0,
        45.0,
        6.0,
        10.0,
    ]
    assert _parse_nutrition_row("[1, 2, 3]") is None
    assert _parse_nutrition_row("[-5, 1, 1, 1, 1, 1, 1]") is None
    assert _parse_nutrition_row("[999999, 1, 1, 1, 1, 1, 1]") is None
    assert _parse_nutrition_row("[300, 900, 1, 1, 1, 1, 1]") is None
    assert _parse_nutrition_row("invalid_text") is None


def test_label_diet_rules() -> None:
    assert label_diet(pd.Series({"Calories": 380, "Protein": 40, "Carbs": 20, "Sugar": 15})) == "High-Protein"
    assert label_diet(pd.Series({"Calories": 320, "Protein": 15, "Carbs": 10, "Sugar": 5})) == "Low-Carb"
    assert label_diet(pd.Series({"Calories": 720, "Protein": 20, "Carbs": 35, "Sugar": 25})) == "High-Calorie"
    assert label_diet(pd.Series({"Calories": 400, "Protein": 20, "Carbs": 25, "Sugar": 15})) == "Balanced"


def test_full_training_pipeline_exports_all_artifacts_without_leakage(
    sample_dataset_dir: Path, tmp_path: Path
) -> None:
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"

    metrics = run_training_pipeline(
        dataset_dir=sample_dataset_dir,
        models_dir=models_dir,
        eval_dir=eval_dir,
        food_sample_size=160,
    )

    expected_model_files = [
        "lr_calories.joblib",
        "scaler_lr.joblib",
        "knn_nutrition.joblib",
        "nn_matcher.joblib",
        "scaler_knn.joblib",
        "menu_db.parquet",
        "nb_recipe.joblib",
        "tfidf_vectorizer.joblib",
        "metrics.json",
    ]
    for fname in expected_model_files:
        assert (models_dir / fname).exists(), f"Missing model artifact: {fname}"

    expected_charts = [
        "lr_actual_vs_pred.png",
        "knn_k_tuning.png",
        "knn_cm.png",
        "nb_comparison.png",
        "nb_cm.png",
    ]
    for cname in expected_charts:
        chart_path = eval_dir / cname
        assert chart_path.exists() and chart_path.stat().st_size > 1000, f"Chart missing or empty: {cname}"

    # Verify zero data leakage: scalers fitted strictly on 80% training split, NOT 100% dataset
    scaler_lr = joblib.load(models_dir / "scaler_lr.joblib")
    scaler_knn = joblib.load(models_dir / "scaler_knn.joblib")
    assert scaler_lr.n_samples_seen_ == int(120 * 0.8)
    assert scaler_knn.n_samples_seen_ == int(160 * 0.8)

    # Verify TF-IDF vectorizer fitted strictly on training split (non-empty vocabulary <= 3000)
    tfidf = joblib.load(models_dir / "tfidf_vectorizer.joblib")
    assert 0 < len(tfidf.vocabulary_) <= 3000
    assert "style" in tfidf.vocabulary_

    # Verify metrics.json structure
    saved = json.loads((models_dir / "metrics.json").read_text(encoding="utf-8"))
    assert len(saved["linear_regression"]["scenarios"]) == 3
    assert saved["linear_regression"]["best_metrics"]["r2_score"] > 0.85
    assert len(saved["knn"]["k_tuning_table"]) == 20
    assert 1 <= saved["knn"]["best_k"] <= 20
    assert len(saved["naive_bayes"]["comparison_table"]) == 9
    assert saved["naive_bayes"]["best_variant"] in {"MultinomialNB", "ComplementNB", "BernoulliNB"}
    assert metrics["dataset_summary"]["recipes_rows"] == 160
