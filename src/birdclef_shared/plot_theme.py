from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt


BASE_PALETTE = {
    "ink": "#243447",
    "muted": "#687782",
    "axis": "#2B3E50",
    "grid": "#DDE8EB",
    "paper": "#FFFFFF",
    "neutral": "#A9B7C0",
    "blue": "#3F83A8",
    "blue_light": "#A9CFD9",
    "teal": "#55B5B2",
    "teal_light": "#BFE1DB",
    "green": "#91C7A5",
    "green_light": "#CFE8D4",
    "warm": "#D89273",
    "warm_light": "#EBC1A7",
    "purple": "#7A88A8",
    "danger": "#C56B6B",
}

MODEL_COLORS = {
    "logistic_regression": BASE_PALETTE["blue_light"],
    "linear_svm": BASE_PALETTE["teal_light"],
    "random_forest": BASE_PALETTE["blue"],
    "knn": BASE_PALETTE["green"],
    "cnn_logmel": BASE_PALETTE["warm"],
    "crnn_logmel": BASE_PALETTE["teal"],
    "crnn_logmel_specaug": BASE_PALETTE["warm_light"],
}

ABLATION_COLORS = {
    "A0_full": BASE_PALETTE["blue"],
    "A1_no_pitch": BASE_PALETTE["blue_light"],
    "A2_no_rhythm": BASE_PALETTE["teal"],
    "A3_no_timbre": BASE_PALETTE["warm"],
    "A4_no_mfcc": BASE_PALETTE["green"],
    "A5_no_volume": BASE_PALETTE["purple"],
    "A6_only_mfcc": BASE_PALETTE["neutral"],
    "A7_only_mfcc_timbre": BASE_PALETTE["teal_light"],
}

MM_PER_INCH = 25.4
SINGLE_COL_MM = 89
MID_COL_MM = 136
DOUBLE_COL_MM = 183


def mm_to_inch(value: float) -> float:
    return value / MM_PER_INCH


def figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    return mm_to_inch(width_mm), mm_to_inch(height_mm)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "dejavusans",
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.55,
            "axes.edgecolor": BASE_PALETTE["axis"],
            "axes.labelcolor": BASE_PALETTE["ink"],
            "xtick.color": BASE_PALETTE["ink"],
            "ytick.color": BASE_PALETTE["ink"],
            "text.color": BASE_PALETTE["ink"],
            "lines.linewidth": 1.1,
            "patch.linewidth": 0.45,
            "savefig.dpi": 600,
            "savefig.facecolor": BASE_PALETTE["paper"],
            "figure.facecolor": BASE_PALETTE["paper"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASE_PALETTE["axis"])
    ax.spines["bottom"].set_color(BASE_PALETTE["axis"])
    ax.tick_params(axis="both", width=0.55, length=2.6, pad=2.0, colors=BASE_PALETTE["ink"])
    ax.grid(axis=grid_axis, color=BASE_PALETTE["grid"], linewidth=0.55, alpha=0.8, zorder=0)


def panel_label(ax: plt.Axes, label: str, *, x: float = -0.08, y: float = 1.03) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=BASE_PALETTE["ink"],
    )


def wrap_labels(labels: list[str], width: int = 14) -> list[str]:
    return [fill(str(label), width=width, break_long_words=False) for label in labels]


def save_figure(fig: plt.Figure, output_path: Path, *, bundle: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.035)
    if bundle:
        stem = output_path.with_suffix("")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def format_model_label(name: str) -> str:
    mapping = {
        "logistic_regression": "Logistic\nRegression",
        "linear_svm": "Linear\nSVM",
        "random_forest": "Random\nForest",
        "knn": "KNN",
        "cnn_logmel": "CNN",
        "crnn_logmel": "CRNN",
        "crnn_logmel_specaug": "CRNN +\nSpecAugment",
    }
    return mapping.get(name, name)


def format_subset_label(name: str) -> str:
    mapping = {
        "A0_full": "全特征",
        "A1_no_pitch": "去基音",
        "A2_no_rhythm": "去节奏",
        "A3_no_timbre": "去音色",
        "A4_no_mfcc": "去 MFCC",
        "A5_no_volume": "去能量",
        "A6_only_mfcc": "仅 MFCC",
        "A7_only_mfcc_timbre": "MFCC + 音色",
    }
    return mapping.get(name, name)


def color_for_model(name: str) -> str:
    return MODEL_COLORS.get(name, BASE_PALETTE["blue"])


def color_for_subset(name: str) -> str:
    return ABLATION_COLORS.get(name, BASE_PALETTE["blue"])
