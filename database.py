"""SQLite database initialization and CRUD operations for Fitness & Nutrition Smart Tracker."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "fitness_tracker.db"

VALID_MODULES = ("Linear Regression", "KNN", "Naive Bayes")
SQLITE_MAX_INT = 9_223_372_036_854_775_807

CREATE_ACTIVITY_HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS activity_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    module TEXT NOT NULL CHECK (module IN ('Linear Regression', 'KNN', 'Naive Bayes')),
    input_summary TEXT NOT NULL,
    prediction_result TEXT NOT NULL,
    extra_info TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CREATE_MODULE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_activity_history_module_id
ON activity_history (module, id DESC);
"""


@contextmanager
def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with row access by column name."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the activity_history table and index if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(CREATE_ACTIVITY_HISTORY_SQL)
        conn.execute(CREATE_MODULE_INDEX_SQL)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "module": row["module"],
        "input_summary": row["input_summary"],
        "prediction_result": row["prediction_result"],
        "extra_info": row["extra_info"] or "",
        "created_at": row["created_at"],
    }


def insert_history(
    module: str,
    input_summary: str,
    prediction_result: str,
    extra_info: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert a prediction record into activity_history and return the created row."""
    if module not in VALID_MODULES:
        raise ValueError(f"Module tidak valid: {module}. Pilih salah satu dari {VALID_MODULES}.")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO activity_history (module, input_summary, prediction_result, extra_info)
            VALUES (?, ?, ?, ?)
            """,
            (module, input_summary, prediction_result, extra_info),
        )
        row_id = cursor.lastrowid
        row = conn.execute(
            "SELECT id, module, input_summary, prediction_result, extra_info, created_at "
            "FROM activity_history WHERE id = ?",
            (row_id,),
        ).fetchone()
        return _row_to_dict(row)


def get_history(
    module: str | None = None,
    limit: int = 100,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch history rows ordered from newest to oldest, optionally filtered by module."""
    safe_limit = max(1, min(int(limit), 500))
    if module is not None and module not in VALID_MODULES:
        raise ValueError(f"Filter module tidak valid: {module}.")

    with get_connection(db_path) as conn:
        if module:
            rows = conn.execute(
                """
                SELECT id, module, input_summary, prediction_result, extra_info, created_at
                FROM activity_history
                WHERE module = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (module, safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, module, input_summary, prediction_result, extra_info, created_at
                FROM activity_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
    return [_row_to_dict(row) for row in rows]


def delete_history(record_id: int, db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    """Delete a single activity_history row by id. Returns True if a row was removed."""
    try:
        numeric_id = int(record_id)
    except (TypeError, ValueError):
        return False
    if not (1 <= numeric_id <= SQLITE_MAX_INT):
        return False

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM activity_history WHERE id = ?",
            (numeric_id,),
        )
        return cursor.rowcount > 0


def clear_history(
    module: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Delete all history rows or only rows belonging to a specific module."""
    if module is not None and module not in VALID_MODULES:
        raise ValueError(f"Filter module tidak valid: {module}.")

    with get_connection(db_path) as conn:
        if module:
            cursor = conn.execute(
                "DELETE FROM activity_history WHERE module = ?",
                (module,),
            )
        else:
            cursor = conn.execute("DELETE FROM activity_history")
        return cursor.rowcount


def get_history_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return total and per-module record counts from activity_history."""
    counts = {name: 0 for name in VALID_MODULES}
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT module, COUNT(*) AS total FROM activity_history GROUP BY module"
        ).fetchall()
        for row in rows:
            if row["module"] in counts:
                counts[row["module"]] = int(row["total"])
    return {
        "total": sum(counts.values()),
        "by_module": counts,
    }
