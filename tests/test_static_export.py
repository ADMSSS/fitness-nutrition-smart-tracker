"""Tests for static GitHub Pages HTML export anchors and asset parity."""

from __future__ import annotations

from pathlib import Path

from ml.export_static_site import DOCS_DIR, PROJECT_ROOT, _build_docs_html


def test_build_docs_html_rewrites_assets_and_storage_labels(tmp_path: Path) -> None:
    _build_docs_html(tmp_path)
    out_html = (tmp_path / "index.html").read_text(encoding="utf-8")

    assert 'href="css/app.css"' in out_html
    assert '/static/css/app.css' not in out_html
    assert 'src="js/static-engine.js"' in out_html
    assert 'src="js/evaluation.js"' in out_html
    assert 'src="js/main.js"' in out_html
    assert '/static/js/' not in out_html
    assert 'cdn.tailwindcss.com' not in out_html
    assert 'Penyimpanan Browser' in out_html
    assert 'Mode penyimpanan: Penyimpanan browser lokal (GitHub Pages)' in out_html


def test_committed_docs_assets_match_static_sources() -> None:
    if not (DOCS_DIR / "index.html").exists():
        return
    assert (DOCS_DIR / "css" / "app.css").read_bytes() == (
        PROJECT_ROOT / "static" / "css" / "app.css"
    ).read_bytes()
    assert (DOCS_DIR / "js" / "main.js").read_bytes() == (
        PROJECT_ROOT / "static" / "js" / "main.js"
    ).read_bytes()
    assert (DOCS_DIR / "js" / "evaluation.js").read_bytes() == (
        PROJECT_ROOT / "static" / "js" / "evaluation.js"
    ).read_bytes()
