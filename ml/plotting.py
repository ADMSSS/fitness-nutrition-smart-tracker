"""Matplotlib and Seaborn evaluation chart builders for academic presentation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PALETTE_PRIMARY = "#14342B"
PALETTE_ACCENT = "#1F6E5C"
PALETTE_WARM = "#C2572A"
PALETTE_MUTED = "#64748B"


def configure_plot_style() -> None:
    """Configure consistent, readable academic plot styling."""
    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#1E293B",
            "text.color": "#1E293B",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "font.size": 10,
        }
    )


def _save_figure_atomic(fig: plt.Figure, out_path: Path) -> None:
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    fig.savefig(tmp_path, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp_path, out_path)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics_row: dict[str, Any],
    out_path: Path,
) -> None:
    """Save Actual vs Predicted scatter plot with diagonal y=x reference line."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    ax.scatter(
        y_true,
        y_pred,
        alpha=0.45,
        s=22,
        color=PALETTE_ACCENT,
        edgecolors="none",
        label="Data Uji (80%:20%)",
    )
    min_val = float(min(y_true.min(), y_pred.min()))
    max_val = float(max(y_true.max(), y_pred.max()))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color=PALETTE_WARM,
        linestyle="--",
        linewidth=2,
        label="Garis Ideal (y = x)",
    )
    ax.set_title(
        "Linear Regression: Kalori Aktual vs Prediksi (Split 80%:20%)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Kalori Aktual (kkal)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Kalori Prediksi (kkal)", fontsize=10, fontweight="bold")
    metrics_box = (
        f"R² Score : {metrics_row['R2_Score']:.4f}\n"
        f"MAE      : {metrics_row['MAE']:.2f} kkal\n"
        f"RMSE     : {metrics_row['RMSE']:.2f} kkal"
    )
    ax.text(
        0.04,
        0.95,
        metrics_box,
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=9,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _save_figure_atomic(fig, out_path)


def plot_knn_tuning(
    k_values: list[int],
    accuracy_by_scenario: dict[str, list[float]],
    best_k: int,
    out_path: Path,
) -> None:
    """Save multi-scenario KNN accuracy curve for K = 1..20."""
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    styles = [
        ("80%:20%", "o", PALETTE_ACCENT),
        ("70%:30%", "s", PALETTE_WARM),
        ("60%:40%", "^", PALETTE_MUTED),
    ]
    for name, marker, color in styles:
        ax.plot(
            k_values,
            accuracy_by_scenario[name],
            marker=marker,
            linewidth=2,
            markersize=6,
            color=color,
            label=f"Skenario {name}",
        )

    best_acc_80 = accuracy_by_scenario["80%:20%"][best_k - 1]
    ax.axvline(best_k, color=PALETTE_PRIMARY, linestyle=":", linewidth=1.5, alpha=0.8)
    x_offset = -125 if best_k >= max(k_values) - 4 else 14
    ax.annotate(
        f"K Terbaik = {best_k} ({best_acc_80 * 100:.2f}%)",
        xy=(best_k, best_acc_80),
        xytext=(x_offset, -22),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE_PRIMARY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": PALETTE_PRIMARY, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE_PRIMARY, "lw": 1.3},
    )
    ax.set_xticks(k_values)
    ax.set_xlabel("Nilai K (Jumlah Tetangga Terdekat)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Akurasi", fontsize=10, fontweight="bold")
    ax.set_title(
        "Perbandingan Akurasi KNN (K = 1 s.d. 20) pada 3 Skenario Split",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _save_figure_atomic(fig, out_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
    cmap: str,
    out_path: Path,
) -> None:
    """Save a presentation-ready confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="#E2E8F0",
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Aktual", fontsize=10, fontweight="bold")
    plt.xticks(rotation=18, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    _save_figure_atomic(fig, out_path)


def plot_nb_comparison(df_comp: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing 3 Naive Bayes variants across 3 split scenarios."""
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    sns.barplot(
        data=df_comp,
        x="Varian NB",
        y="Akurasi",
        hue="Skenario",
        palette=[PALETTE_ACCENT, PALETTE_WARM, PALETTE_MUTED],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3)
    ax.set_title(
        "Perbandingan Akurasi Varian Naive Bayes pada 3 Skenario Split",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Varian Algoritma Naive Bayes", fontsize=10, fontweight="bold")
    ax.set_ylabel("Akurasi", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.legend(title="Skenario Split", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    _save_figure_atomic(fig, out_path)
