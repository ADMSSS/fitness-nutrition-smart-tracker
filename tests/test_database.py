"""Unit tests for SQLite CRUD operations in database.py."""

from __future__ import annotations

from pathlib import Path

import pytest

import database


def test_init_and_crud_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "test_tracker.db"
    database.init_db(db_file)

    row_lr = database.insert_history(
        module="Linear Regression",
        input_summary="Laki-laki, 25 thn, Durasi 25 mnt",
        prediction_result="162.40 kkal (Intensitas Sedang)",
        extra_info="Laju: 6.50 kkal/mnt",
        db_path=db_file,
    )
    row_knn = database.insert_history(
        module="KNN",
        input_summary="Kal 360, Protein 60%",
        prediction_result="Kategori Diet: High-Protein",
        extra_info="Menu terdekat: grilled chicken",
        db_path=db_file,
    )
    row_nb = database.insert_history(
        module="Naive Bayes",
        input_summary="chicken breast, spinach, olive oil",
        prediction_result="Kategori Diet: High-Protein (84.2%)",
        extra_info="Model: MultinomialNB",
        db_path=db_file,
    )

    assert row_lr["id"] < row_knn["id"] < row_nb["id"]
    assert row_lr["created_at"]

    all_rows = database.get_history(db_path=db_file)
    assert [r["id"] for r in all_rows] == [row_nb["id"], row_knn["id"], row_lr["id"]]

    knn_rows = database.get_history(module="KNN", db_path=db_file)
    assert len(knn_rows) == 1
    assert knn_rows[0]["module"] == "KNN"

    summary = database.get_history_summary(db_path=db_file)
    assert summary["total"] == 3
    assert summary["by_module"] == {"Linear Regression": 1, "KNN": 1, "Naive Bayes": 1}

    assert database.delete_history(row_knn["id"], db_path=db_file) is True
    assert database.delete_history(999999, db_path=db_file) is False

    removed_lr = database.clear_history(module="Linear Regression", db_path=db_file)
    assert removed_lr == 1
    remaining = database.get_history(db_path=db_file)
    assert len(remaining) == 1
    assert remaining[0]["module"] == "Naive Bayes"

    removed_all = database.clear_history(db_path=db_file)
    assert removed_all == 1
    assert database.get_history(db_path=db_file) == []


def test_invalid_module_rejected(tmp_path: Path) -> None:
    db_file = tmp_path / "test_invalid.db"
    database.init_db(db_file)

    with pytest.raises(ValueError):
        database.insert_history(
            module="Random Forest",
            input_summary="test",
            prediction_result="test",
            db_path=db_file,
        )

    with pytest.raises(ValueError):
        database.get_history(module="Unknown", db_path=db_file)

    with pytest.raises(ValueError):
        database.clear_history(module="Unknown", db_path=db_file)

    assert database.delete_history(database.SQLITE_MAX_INT + 10, db_path=db_file) is False
    assert database.delete_history(0, db_path=db_file) is False


def test_history_limit_clamping(tmp_path: Path) -> None:
    db_file = tmp_path / "test_limit.db"
    database.init_db(db_file)
    for i in range(5):
        database.insert_history(
            module="KNN",
            input_summary=f"input {i}",
            prediction_result="Balanced",
            db_path=db_file,
        )
    assert len(database.get_history(limit=2, db_path=db_file)) == 2
    assert len(database.get_history(limit=0, db_path=db_file)) == 1

