"""Shared pytest fixtures for isolated DB, synthetic CSV datasets, and trained model artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_fixture_datasets(dataset_dir: Path) -> Path:
    """Create small deterministic CSVs matching the exact Kaggle schemas for automated testing."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. exercise.csv & calories.csv (120 rows)
    n_ex = 120
    user_ids = np.arange(10001, 10001 + n_ex)
    genders = rng.choice(["male", "female"], size=n_ex)
    ages = rng.integers(18, 65, size=n_ex)
    heights = rng.normal(170, 10, size=n_ex).clip(145, 200).round(1)
    weights = rng.normal(70, 12, size=n_ex).clip(45, 115).round(1)
    durations = rng.uniform(5, 35, size=n_ex).round(1)
    heart_rates = (75 + durations * 1.4 + rng.normal(0, 5, size=n_ex)).clip(70, 145).round(1)
    body_temps = (38.0 + durations * 0.08 + rng.normal(0, 0.2, size=n_ex)).clip(37.5, 41.2).round(1)

    calories = (
        durations * 5.2
        + (heart_rates - 70) * 1.1
        + (weights - 50) * 0.4
        + rng.normal(0, 4, size=n_ex)
    ).clip(10, 450).round(1)

    pd.DataFrame(
        {
            "User_ID": user_ids,
            "Gender": genders,
            "Age": ages,
            "Height": heights,
            "Weight": weights,
            "Duration": durations,
            "Heart_Rate": heart_rates,
            "Body_Temp": body_temps,
        }
    ).to_csv(dataset_dir / "exercise.csv", index=False)

    pd.DataFrame({"User_ID": user_ids, "Calories": calories}).to_csv(
        dataset_dir / "calories.csv", index=False
    )

    # 2. RAW_recipes.csv (160 clean rows covering all 4 diet classes equally)
    templates = [
        (
            "High-Protein",
            ["grilled chicken breast", "baked salmon fillet", "turkey protein bowl", "tuna steak herb"],
            "['chicken breast', 'salmon', 'egg whites', 'spinach', 'garlic', 'olive oil', 'lemon']",
            lambda r: [
                float(r.uniform(220, 460)),
                float(r.uniform(8, 22)),
                float(r.uniform(1, 10)),
                float(r.uniform(12, 30)),
                float(r.uniform(35, 85)),
                float(r.uniform(4, 15)),
                float(r.uniform(4, 20)),
            ],
        ),
        (
            "Low-Carb",
            ["avocado spinach salad", "zucchini herb omelette", "cauliflower garlic saute", "cucumber feta bowl"],
            "['avocado', 'spinach', 'zucchini', 'olive oil', 'cucumber', 'basil', 'salt']",
            lambda r: [
                float(r.uniform(140, 380)),
                float(r.uniform(12, 35)),
                float(r.uniform(0, 8)),
                float(r.uniform(8, 28)),
                float(r.uniform(8, 25)),
                float(r.uniform(6, 20)),
                float(r.uniform(1, 12)),
            ],
        ),
        (
            "High-Calorie",
            ["creamy mac and cheese", "double chocolate fudge cake", "loaded bacon burger", "butter alfredo pasta"],
            "['heavy cream', 'cheddar cheese', 'butter', 'sugar', 'macaroni pasta', 'flour', 'chocolate']",
            lambda r: [
                float(r.uniform(640, 1150)),
                float(r.uniform(40, 95)),
                float(r.uniform(20, 85)),
                float(r.uniform(25, 65)),
                float(r.uniform(15, 45)),
                float(r.uniform(30, 80)),
                float(r.uniform(25, 70)),
            ],
        ),
        (
            "Balanced",
            ["garden vegetable soup", "mediterranean quinoa stew", "oatmeal berry bowl", "rice lentil pilaf"],
            "['carrots', 'tomatoes', 'quinoa', 'lentils', 'onion', 'vegetable broth', 'oats', 'celery']",
            lambda r: [
                float(r.uniform(250, 520)),
                float(r.uniform(8, 24)),
                float(r.uniform(12, 30)),
                float(r.uniform(12, 32)),
                float(r.uniform(10, 26)),
                float(r.uniform(4, 16)),
                float(r.uniform(18, 42)),
            ],
        ),
    ]

    recipe_rows = []
    for i in range(160):
        _, names, ingredients, nut_fn = templates[i % 4]
        vals = [round(v, 1) for v in nut_fn(rng)]
        recipe_rows.append(
            {
                "name": f"{names[i % len(names)]} style {i}",
                "ingredients": ingredients,
                "nutrition": str(vals),
            }
        )

    pd.DataFrame(recipe_rows).to_csv(dataset_dir / "RAW_recipes.csv", index=False)
    return dataset_dir


@pytest.fixture
def sample_dataset_dir(tmp_path: Path) -> Path:
    return build_fixture_datasets(tmp_path / "dataset")
