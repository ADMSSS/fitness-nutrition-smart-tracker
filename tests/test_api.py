"""API integration tests covering missing-model resilience, validation, inference, and SQLite history."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from ml.train_all_models import run_training_pipeline


def test_api_graceful_handling_when_models_missing(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "empty.db",
        models_dir=tmp_path / "no_models",
        eval_dir=tmp_path / "no_eval",
    )
    with TestClient(app) as client:
        assert client.get("/").status_code == 200

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["models"]["all_ready"] is False

        metrics = client.get("/api/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["available"] is False

        lr_res = client.post(
            "/api/predict/calories",
            json={
                "gender": "male",
                "age": 25,
                "height": 175,
                "weight": 70,
                "duration": 25,
                "heart_rate": 110,
                "body_temp": 40.2,
            },
        )
        assert lr_res.status_code == 503
        assert lr_res.json()["code"] == "MODEL_NOT_READY"

        knn_res = client.post(
            "/api/predict/knn",
            json={
                "calories": 360,
                "fat": 14,
                "sugar": 4,
                "sodium": 20,
                "protein": 55,
                "sat_fat": 8,
                "carbs": 10,
            },
        )
        assert knn_res.status_code == 503
        assert knn_res.json()["code"] == "MODEL_NOT_READY"

        nb_res = client.post(
            "/api/predict/naive-bayes",
            json={"recipe_text": "grilled chicken breast, olive oil, garlic, spinach"},
        )
        assert nb_res.status_code == 503
        assert nb_res.json()["code"] == "MODEL_NOT_READY"


def test_api_validation_errors(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "val.db",
        models_dir=tmp_path / "models",
        eval_dir=tmp_path / "eval",
    )
    with TestClient(app) as client:
        bad_lr = client.post(
            "/api/predict/calories",
            json={
                "gender": "unknown",
                "age": -5,
                "height": 170,
                "weight": 70,
                "duration": 20,
                "heart_rate": 100,
                "body_temp": 39.5,
            },
        )
        assert bad_lr.status_code == 422

        bad_nb = client.post("/api/predict/naive-bayes", json={"recipe_text": "  "})
        assert bad_nb.status_code == 422

        bad_knn = client.post(
            "/api/predict/knn",
            json={
                "calories": -10,
                "fat": 10,
                "sugar": 5,
                "sodium": 10,
                "protein": 20,
                "sat_fat": 5,
                "carbs": 10,
            },
        )
        assert bad_knn.status_code == 422

        bad_hist = client.get("/api/history?module=InvalidAlgo")
        assert bad_hist.status_code == 400

        bad_clear = client.delete("/api/history?module=InvalidAlgo")
        assert bad_clear.status_code == 400

        overflow_del = client.delete("/api/history/99999999999999999999999")
        assert overflow_del.status_code == 422


def test_end_to_end_predictions_history_and_metrics(
    sample_dataset_dir: Path, tmp_path: Path
) -> None:
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    db_path = tmp_path / "e2e.db"

    run_training_pipeline(
        dataset_dir=sample_dataset_dir,
        models_dir=models_dir,
        eval_dir=eval_dir,
        food_sample_size=160,
    )

    app = create_app(db_path=db_path, models_dir=models_dir, eval_dir=eval_dir)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["models"]["all_ready"] is True

        # 1. Linear Regression prediction
        lr_resp = client.post(
            "/api/predict/calories",
            json={
                "gender": "male",
                "age": 26,
                "height": 175,
                "weight": 72,
                "duration": 25,
                "heart_rate": 112,
                "body_temp": 40.3,
            },
        )
        assert lr_resp.status_code == 200
        lr_body = lr_resp.json()
        assert lr_body["data"]["predicted_calories"] > 0
        assert lr_body["data"]["intensity_category"] in {
            "Intensitas Ringan",
            "Intensitas Sedang",
            "Intensitas Tinggi",
        }

        # 2. KNN prediction + 5 nearest recipes
        knn_resp = client.post(
            "/api/predict/knn",
            json={
                "calories": 340,
                "fat": 14,
                "sugar": 4,
                "sodium": 18,
                "protein": 60,
                "sat_fat": 8,
                "carbs": 9,
            },
        )
        assert knn_resp.status_code == 200
        knn_data = knn_resp.json()["data"]
        assert knn_data["predicted_category"] == "High-Protein"
        assert len(knn_data["recommendations"]) == 5
        distances = [item["euclidean_distance"] for item in knn_data["recommendations"]]
        assert distances == sorted(distances)

        # 3. Naive Bayes text classification
        nb_resp = client.post(
            "/api/predict/naive-bayes",
            json={"recipe_text": "grilled chicken breast, salmon, spinach, garlic, olive oil"},
        )
        assert nb_resp.status_code == 200
        nb_data = nb_resp.json()["data"]
        assert nb_data["predicted_category"] in {"High-Protein", "Low-Carb", "High-Calorie", "Balanced"}
        total_pct = sum(item["percentage"] for item in nb_data["probabilities"])
        assert 99.5 <= total_pct <= 100.5

        # 4. SQLite History check & deletion
        hist_all = client.get("/api/history").json()
        assert hist_all["summary"]["total"] == 3
        assert len(hist_all["data"]) == 3

        hist_knn = client.get("/api/history?module=KNN").json()
        assert len(hist_knn["data"]) == 1
        knn_id = hist_knn["data"][0]["id"]

        del_resp = client.delete(f"/api/history/{knn_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["summary"]["total"] == 2

        del_missing = client.delete(f"/api/history/{knn_id}")
        assert del_missing.status_code == 404

        clear_resp = client.delete("/api/history")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["deleted_count"] == 2

        # 5. Evaluation metrics & static chart serving check
        metrics_resp = client.get("/api/metrics").json()
        assert metrics_resp["available"] is True
        assert metrics_resp["metrics"]["knn"]["best_k"] >= 1
        assert len(metrics_resp["metrics"]["linear_regression"]["scenarios"]) == 3
        assert len(metrics_resp["metrics"]["naive_bayes"]["comparison_table"]) == 9
        chart_resp = client.get("/static/eval/lr_actual_vs_pred.png")
        assert chart_resp.status_code == 200
        assert chart_resp.headers["x-content-type-options"] == "nosniff"

        # 6. Out-of-vocabulary Naive Bayes input stays safe and returns probabilities
        oov_resp = client.post(
            "/api/predict/naive-bayes",
            json={"recipe_text": "zzzzqqqqxxxx unseenword123"},
        )
        assert oov_resp.status_code == 200
        assert oov_resp.json()["data"]["matched_tokens"] == []

        # 7. Filtered clear history
        clear_nb = client.delete("/api/history?module=Naive Bayes")
        assert clear_nb.status_code == 200
        assert clear_nb.json()["deleted_count"] == 1


def test_corrupt_artifacts_and_hot_reload(sample_dataset_dir: Path, tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "eval"
    db_path = tmp_path / "corrupt.db"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Write intentionally corrupted files before server boots
    (models_dir / "lr_calories.joblib").write_bytes(b"corrupted-binary")
    (models_dir / "scaler_lr.joblib").write_bytes(b"corrupted-binary")
    (models_dir / "metrics.json").write_text("[1, 2, 3]", encoding="utf-8")

    app = create_app(db_path=db_path, models_dir=models_dir, eval_dir=eval_dir)
    with TestClient(app) as client:
        # Must NOT return 500 on corrupt artifacts
        corrupt_lr = client.post(
            "/api/predict/calories",
            json={
                "gender": "female",
                "age": 24,
                "height": 165,
                "weight": 58,
                "duration": 20,
                "heart_rate": 100,
                "body_temp": 39.9,
            },
        )
        assert corrupt_lr.status_code == 503
        assert corrupt_lr.json()["code"] == "MODEL_NOT_READY"

        corrupt_metrics = client.get("/api/metrics").json()
        assert corrupt_metrics["available"] is False

        # Now run real training into the same models_dir and verify automatic hot-reload
        run_training_pipeline(
            dataset_dir=sample_dataset_dir,
            models_dir=models_dir,
            eval_dir=eval_dir,
            food_sample_size=160,
        )

        reloaded_lr = client.post(
            "/api/predict/calories",
            json={
                "gender": "female",
                "age": 24,
                "height": 165,
                "weight": 58,
                "duration": 20,
                "heart_rate": 100,
                "body_temp": 39.9,
            },
        )
        assert reloaded_lr.status_code == 200
        assert reloaded_lr.json()["data"]["predicted_calories"] > 0

        reloaded_metrics = client.get("/api/metrics").json()
        assert reloaded_metrics["available"] is True
