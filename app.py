"""FastAPI web server for Fitness & Nutrition Smart Tracker.

Serves the desktop dashboard HTML/static assets and exposes resilient REST API
endpoints for Linear Regression, KNN, Naive Bayes, SQLite history, and metrics.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Path as FastAPIPath, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import database
from ml.model_loader import ModelNotReadyError, ModelRegistry

logger = logging.getLogger("fitness_tracker")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


class CaloriesPredictRequest(BaseModel):
    """Validated input schema for Linear Regression calories burnt prediction."""

    gender: Literal["male", "female"] = Field(..., description="Jenis kelamin: male atau female")
    age: float = Field(..., ge=5, le=120, description="Usia dalam tahun")
    height: float = Field(..., ge=50, le=250, description="Tinggi badan dalam cm")
    weight: float = Field(..., ge=20, le=300, description="Berat badan dalam kg")
    duration: float = Field(..., ge=1, le=300, description="Durasi latihan dalam menit")
    heart_rate: float = Field(..., ge=40, le=230, description="Detak jantung rata-rata dalam bpm")
    body_temp: float = Field(..., ge=34.0, le=43.0, description="Suhu tubuh dalam derajat Celsius")

    @field_validator("gender", mode="before")
    @classmethod
    def normalize_gender(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


class KNNPredictRequest(BaseModel):
    """Validated input schema for KNN macronutrient profile & 5-nearest menu search."""

    calories: float = Field(..., ge=0, le=5000, description="Target kalori (kkal)")
    fat: float = Field(..., ge=0, le=500, description="Target lemak total (% DV)")
    sugar: float = Field(..., ge=0, le=500, description="Target gula (% DV)")
    sodium: float = Field(..., ge=0, le=500, description="Target sodium (% DV)")
    protein: float = Field(..., ge=0, le=500, description="Target protein (% DV)")
    sat_fat: float = Field(..., ge=0, le=500, description="Target lemak jenuh (% DV)")
    carbs: float = Field(..., ge=0, le=500, description="Target karbohidrat (% DV)")


class NaiveBayesPredictRequest(BaseModel):
    """Validated input schema for Naive Bayes recipe text classification."""

    recipe_text: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        description="Nama masakan dan daftar bahan resep (teks bahasa Inggris)",
    )

    @field_validator("recipe_text")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Masukkan minimal 3 karakter teks nama masakan atau bahan.")
        return cleaned


def _truncate_text(text: str, max_len: int = 140) -> str:
    cleaned = " ".join(text.split())
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 3] + "..."


def _build_api_router(registry: ModelRegistry, db_path: Path) -> APIRouter:
    """Create API router using synchronous def handlers so FastAPI runs blocking I/O in threadpool."""
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health_check() -> dict[str, Any]:
        return {
            "success": True,
            "status": "ok",
            "models": registry.get_status(),
            "history": database.get_history_summary(db_path),
        }

    @router.post("/predict/calories")
    def predict_calories_endpoint(payload: CaloriesPredictRequest) -> dict[str, Any]:
        result = registry.predict_calories(
            gender=payload.gender,
            age=payload.age,
            height=payload.height,
            weight=payload.weight,
            duration=payload.duration,
            heart_rate=payload.heart_rate,
            body_temp=payload.body_temp,
        )
        gender_label = "Laki-laki" if payload.gender == "male" else "Perempuan"
        input_summary = (
            f"{gender_label}, {payload.age:g} thn, {payload.height:g} cm, {payload.weight:g} kg, "
            f"Durasi {payload.duration:g} mnt, HR {payload.heart_rate:g} bpm, Suhu {payload.body_temp:g} °C"
        )
        history_row = database.insert_history(
            module="Linear Regression",
            input_summary=input_summary,
            prediction_result=f"{result['predicted_calories']:.2f} kkal ({result['intensity_category']})",
            extra_info=f"Laju pembakaran: {result['calories_per_minute']:.2f} kkal/menit",
            db_path=db_path,
        )
        return {"success": True, "data": result, "history_id": history_row["id"]}

    @router.post("/predict/knn")
    def predict_knn_endpoint(payload: KNNPredictRequest) -> dict[str, Any]:
        result = registry.predict_knn(
            calories=payload.calories,
            fat=payload.fat,
            sugar=payload.sugar,
            sodium=payload.sodium,
            protein=payload.protein,
            sat_fat=payload.sat_fat,
            carbs=payload.carbs,
        )
        input_summary = (
            f"Kal {payload.calories:g}, Lemak {payload.fat:g}%, Gula {payload.sugar:g}%, "
            f"Sodium {payload.sodium:g}%, Protein {payload.protein:g}%, "
            f"Lemak Jenuh {payload.sat_fat:g}%, Karbo {payload.carbs:g}%"
        )
        top_names = [item["name"] for item in result["recommendations"][:3]]
        nearest_dist = (
            result["recommendations"][0]["euclidean_distance"] if result["recommendations"] else 0.0
        )
        extra_info = (
            f"Menu terdekat (d={nearest_dist:.4f}): {', '.join(top_names)}"
            if top_names
            else "Tidak ada rekomendasi menu"
        )
        history_row = database.insert_history(
            module="KNN",
            input_summary=input_summary,
            prediction_result=f"Kategori Diet: {result['predicted_category']}",
            extra_info=extra_info,
            db_path=db_path,
        )
        return {"success": True, "data": result, "history_id": history_row["id"]}

    @router.post("/predict/naive-bayes")
    def predict_naive_bayes_endpoint(payload: NaiveBayesPredictRequest) -> dict[str, Any]:
        result = registry.predict_naive_bayes(payload.recipe_text)
        history_row = database.insert_history(
            module="Naive Bayes",
            input_summary=_truncate_text(payload.recipe_text),
            prediction_result=f"Kategori Diet: {result['predicted_category']} ({result['confidence']:.1f}%)",
            extra_info=f"Model: {result['model_variant']} | Fitur TF-IDF cocok: {len(result['matched_tokens'])}",
            db_path=db_path,
        )
        return {"success": True, "data": result, "history_id": history_row["id"]}

    @router.get("/history")
    def list_history_endpoint(
        module: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if module is not None and module not in database.VALID_MODULES:
            raise HTTPException(
                status_code=400,
                detail=f"Parameter module harus salah satu dari: {', '.join(database.VALID_MODULES)}.",
            )
        rows = database.get_history(module=module, limit=limit, db_path=db_path)
        return {"success": True, "data": rows, "summary": database.get_history_summary(db_path)}

    @router.delete("/history/{record_id}")
    def delete_history_item_endpoint(
        record_id: int = FastAPIPath(..., ge=1, le=database.SQLITE_MAX_INT),
    ) -> dict[str, Any]:
        if not database.delete_history(record_id, db_path=db_path):
            raise HTTPException(status_code=404, detail=f"Riwayat dengan ID {record_id} tidak ditemukan.")
        return {
            "success": True,
            "deleted_id": record_id,
            "summary": database.get_history_summary(db_path),
        }

    @router.delete("/history")
    def clear_history_endpoint(module: str | None = Query(default=None)) -> dict[str, Any]:
        if module is not None and module not in database.VALID_MODULES:
            raise HTTPException(
                status_code=400,
                detail=f"Parameter module harus salah satu dari: {', '.join(database.VALID_MODULES)}.",
            )
        deleted_count = database.clear_history(module=module, db_path=db_path)
        return {
            "success": True,
            "deleted_count": deleted_count,
            "summary": database.get_history_summary(db_path),
        }

    @router.get("/metrics")
    def get_metrics_endpoint() -> dict[str, Any]:
        return {"success": True, **registry.load_metrics()}

    return router


def create_app(
    db_path: Path | str = database.DEFAULT_DB_PATH,
    models_dir: Path | str | None = None,
    eval_dir: Path | str | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance (supports isolated test injection)."""
    resolved_models_dir = Path(models_dir) if models_dir else BASE_DIR / "models"
    resolved_eval_dir = Path(eval_dir) if eval_dir else STATIC_DIR / "eval"
    resolved_db_path = Path(db_path)

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    resolved_eval_dir.mkdir(parents=True, exist_ok=True)

    registry = ModelRegistry(models_dir=resolved_models_dir, eval_dir=resolved_eval_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        database.init_db(resolved_db_path)
        yield

    application = FastAPI(
        title="Fitness & Nutrition Smart Tracker",
        description=(
            "Aplikasi web desktop lokal menggabungkan Linear Regression, "
            "K-Nearest Neighbors (KNN), dan Naive Bayes dengan penyimpanan SQLite."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    @application.exception_handler(ModelNotReadyError)
    async def handle_model_not_ready(_request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "code": "MODEL_NOT_READY",
                "module": exc.module_label,
                "missing_files": exc.missing_files,
                "detail": exc.message,
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "code": "INTERNAL_SERVER_ERROR",
                "detail": "Terjadi kesalahan internal saat memproses permintaan. Periksa log server.",
            },
        )

    application.include_router(_build_api_router(registry, resolved_db_path))

    # Mount custom eval_dir first so isolated test/custom chart directories resolve at /static/eval
    application.mount("/static/eval", StaticFiles(directory=str(resolved_eval_dir)), name="static-eval")
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = TEMPLATES_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="File templates/index.html tidak ditemukan.")
        return FileResponse(str(index_path))

    return application


app = create_app()
