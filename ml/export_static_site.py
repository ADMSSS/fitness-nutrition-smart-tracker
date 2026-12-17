"""Export trained ML models & dashboard assets into a self-contained static site in docs/ for GitHub Pages.

Exports the exact mathematical parameters of all 3 trained scikit-learn models:
- Linear Regression: StandardScaler (mean, scale) + coefficients + intercept
- KNN: MinMaxScaler (scale, min) + 5,000 clean Food.com recipes + exact train split mask
- Naive Bayes: TfidfVectorizer (vocabulary, idf) + MultinomialNB/ComplementNB/BernoulliNB log-probs
- Evaluation: models/metrics.json + all 5 high-DPI PNG charts in docs/eval/
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.train_all_models import NUTRITION_COLS, RANDOM_STATE

MODELS_DIR = PROJECT_ROOT / "models"
EVAL_DIR = PROJECT_ROOT / "static" / "eval"
STATIC_JS_DIR = PROJECT_ROOT / "static" / "js"
STATIC_CSS_DIR = PROJECT_ROOT / "static" / "css"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
DOCS_DIR = PROJECT_ROOT / "docs"


def _round_list(arr: Any, digits: int = 6) -> list[float]:
    return [round(float(v), digits) for v in arr]


def _export_lr(data_dir: Path) -> None:
    model = joblib.load(MODELS_DIR / "lr_calories.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler_lr.joblib")
    payload = {
        "mean": _round_list(scaler.mean_, 6),
        "scale": _round_list(scaler.scale_, 6),
        "coef": _round_list(model.coef_, 6),
        "intercept": round(float(model.intercept_), 6),
    }
    (data_dir / "lr_model.json").write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )


def _export_knn(data_dir: Path) -> None:
    knn_model = joblib.load(MODELS_DIR / "knn_nutrition.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler_knn.joblib")
    menu_db: pd.DataFrame = pd.read_parquet(MODELS_DIR / "menu_db.parquet")

    classes = [str(c) for c in knn_model.classes_]
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    # Reconstruct exact 80:20 training mask used during train_knn_models and verify against _fit_X
    indices = np.arange(len(menu_db))
    y_all = menu_db["Diet_Category"].to_numpy(dtype=object)
    train_idx, _ = train_test_split(
        indices, test_size=0.2, stratify=y_all, random_state=RANDOM_STATE
    )
    X_all_raw = menu_db[NUTRITION_COLS].to_numpy(dtype=float)
    X_train_reconstructed = scaler.transform(X_all_raw[train_idx])
    if not np.allclose(X_train_reconstructed, knn_model._fit_X, atol=1e-6):
        raise RuntimeError("Train split mask mismatch against knn_nutrition._fit_X.")

    train_set = set(int(i) for i in train_idx)

    # Compact array-of-arrays format keeps 5,000 recipes lightweight for fast browser download:
    # [name, class_idx, in_train(0/1), Calories, Fat, Sugar, Sodium, Protein, SatFat, Carbs, ingredients_short]
    recipes: list[list[Any]] = []
    for idx, row in enumerate(menu_db.itertuples(index=False)):
        ing = str(getattr(row, "ingredients_clean", "") or "")
        if len(ing) > 95:
            ing = ing[:92].rsplit(",", 1)[0] + "..."
        recipes.append(
            [
                str(row.name),
                class_to_idx[str(row.Diet_Category)],
                1 if idx in train_set else 0,
                round(float(row.Calories), 1),
                round(float(row.Fat), 1),
                round(float(row.Sugar), 1),
                round(float(row.Sodium), 1),
                round(float(row.Protein), 1),
                round(float(row.SatFat), 1),
                round(float(row.Carbs), 1),
                ing,
            ]
        )

    payload = {
        "k": int(knn_model.n_neighbors),
        "classes": classes,
        "scale": _round_list(scaler.scale_, 8),
        "min": _round_list(scaler.min_, 8),
        "recipes": recipes,
    }
    (data_dir / "knn_model.json").write_text(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )


def _export_nb(data_dir: Path) -> None:
    nb_model = joblib.load(MODELS_DIR / "nb_recipe.joblib")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    variant_name = type(nb_model).__name__
    supported_variants = {"MultinomialNB", "ComplementNB", "BernoulliNB"}
    if variant_name not in supported_variants:
        raise RuntimeError(f"Unsupported Naive Bayes variant for static export: {variant_name}")

    vocab = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
    idf = _round_list(vectorizer.idf_, 6)
    classes = [str(c) for c in nb_model.classes_]

    payload: dict[str, Any] = {
        "variant": variant_name,
        "classes": classes,
        "vocab": vocab,
        "idf": idf,
        "class_log_prior": _round_list(nb_model.class_log_prior_, 6),
        "feature_log_prob": [_round_list(row, 6) for row in nb_model.feature_log_prob_],
    }
    if variant_name == "BernoulliNB":
        neg_prob = np.log(np.clip(1.0 - np.exp(nb_model.feature_log_prob_), 1e-15, 1.0))
        payload["neg_log_prob_sum"] = _round_list(neg_prob.sum(axis=1), 6)
    (data_dir / "nb_model.json").write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )


def _export_metrics_and_charts(data_dir: Path, docs_eval_dir: Path) -> None:
    docs_eval_dir.mkdir(parents=True, exist_ok=True)
    for png in EVAL_DIR.glob("*.png"):
        shutil.copy2(png, docs_eval_dir / png.name)

    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    if "eval_charts" in metrics and isinstance(metrics["eval_charts"], dict):
        metrics["eval_charts"] = {
            k: v.replace("/static/eval/", "eval/") for k, v in metrics["eval_charts"].items()
        }
    (data_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _build_docs_html(docs_dir: Path) -> None:
    html = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    css_target = '<link rel="stylesheet" href="/static/css/app.css" />'
    css_replacement = '<link rel="stylesheet" href="css/app.css" />'
    if css_target not in html:
        raise RuntimeError("Local stylesheet anchor not found in templates/index.html")
    html = html.replace(css_target, css_replacement)

    # Convert absolute /static/js/... script paths to relative paths + inject static-engine.js before main.js
    target = (
        '  <script defer src="/static/js/evaluation.js"></script>\n'
        '  <script defer src="/static/js/main.js"></script>'
    )
    replacement = (
        '  <script defer src="js/static-engine.js"></script>\n'
        '  <script defer src="js/evaluation.js"></script>\n'
        '  <script defer src="js/main.js"></script>'
    )
    if target not in html:
        raise RuntimeError("Script tag anchor not found in templates/index.html")
    html = html.replace(target, replacement)

    # Clarify persistence labels for public GitHub Pages mode
    caption_target = '<span id="sidebar-storage-caption" class="nav-caption">Database SQLite</span>'
    caption_replacement = '<span id="sidebar-storage-caption" class="nav-caption">Penyimpanan Browser</span>'
    if caption_target not in html:
        raise RuntimeError("Sidebar storage caption anchor not found in templates/index.html")
    html = html.replace(caption_target, caption_replacement)

    footer_target = '<p id="footer-storage-mode">Mode penyimpanan: Database SQLite lokal</p>'
    footer_replacement = '<p id="footer-storage-mode">Mode penyimpanan: Penyimpanan browser lokal (GitHub Pages)</p>'
    if footer_target not in html:
        raise RuntimeError("Footer storage mode anchor not found in templates/index.html")
    html = html.replace(footer_target, footer_replacement)
    (docs_dir / "index.html").write_text(html, encoding="utf-8", newline="\n")


def export_static_site(docs_dir: Path = DOCS_DIR) -> None:
    """Build the complete static GitHub Pages bundle under docs/."""
    data_dir = docs_dir / "data"
    js_dir = docs_dir / "js"
    css_dir = docs_dir / "css"
    eval_dir = docs_dir / "eval"
    stale_vendor_dir = docs_dir / "vendor"

    for d in (docs_dir, data_dir, js_dir, css_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    if stale_vendor_dir.exists():
        shutil.rmtree(stale_vendor_dir)

    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    _export_lr(data_dir)
    _export_knn(data_dir)
    _export_nb(data_dir)
    _export_metrics_and_charts(data_dir, eval_dir)

    shutil.copy2(STATIC_CSS_DIR / "app.css", css_dir / "app.css")
    shutil.copy2(STATIC_JS_DIR / "main.js", js_dir / "main.js")
    shutil.copy2(STATIC_JS_DIR / "evaluation.js", js_dir / "evaluation.js")
    source_static_engine = DOCS_DIR / "js" / "static-engine.js"
    target_static_engine = js_dir / "static-engine.js"
    if source_static_engine.exists() and source_static_engine.resolve() != target_static_engine.resolve():
        shutil.copy2(source_static_engine, target_static_engine)
    _build_docs_html(docs_dir)

    print("Static GitHub Pages site exported to:", docs_dir)
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(docs_dir).as_posix():<32} {path.stat().st_size:>10,} bytes")


if __name__ == "__main__":
    export_static_site()
