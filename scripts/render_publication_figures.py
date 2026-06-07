from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import librosa
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_shared.plot_theme import (  # noqa: E402
    BASE_PALETTE,
    DOUBLE_COL_MM,
    MID_COL_MM,
    SINGLE_COL_MM,
    apply_style,
    clean_axis,
    color_for_model,
    color_for_subset,
    figure_size,
    format_model_label,
    format_subset_label,
    panel_label,
    save_figure,
    wrap_labels,
)


ARTIFACTS = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "birdclef-2026"
REPORT_FIGURES = PROJECT_ROOT / "report" / "jcip_course_report" / "figures"


def _save_to_all(fig: plt.Figure, output_name: str, *artifact_targets: Path) -> None:
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    temp_target = REPORT_FIGURES / output_name
    save_figure(fig, temp_target)
    for target in artifact_targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(temp_target.read_bytes())


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _plot_top_counts(
    df: pd.DataFrame,
    *,
    label_col: str,
    value_col: str,
    output_name: str,
    artifact_target: Path,
    bar_color: str,
    width_mm: float = SINGLE_COL_MM,
    height_mm: float = 72,
) -> None:
    plot_df = df.sort_values(value_col, ascending=False).copy()
    fig, ax = plt.subplots(figsize=figure_size(width_mm, height_mm))
    labels = wrap_labels(plot_df[label_col].tolist(), width=19)
    positions = np.arange(len(plot_df))
    ax.barh(
        positions,
        plot_df[value_col].to_numpy(),
        color=bar_color,
        edgecolor=BASE_PALETTE["axis"],
        linewidth=0.45,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("数量")
    ax.invert_yaxis()
    ax.margins(y=0.03)
    clean_axis(ax, grid_axis="x")
    fig.tight_layout(pad=0.4)
    _save_to_all(fig, output_name, artifact_target)


def _resolve_sample_audio_path(source: str, filename: str) -> Path:
    if source == "train_audio":
        audio_path = DATA_DIR / "train_audio" / filename
    elif source == "train_soundscapes":
        audio_path = DATA_DIR / "train_soundscapes" / filename
    else:
        raise ValueError(f"Unsupported sample audio source: {source}")
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)
    return audio_path


def _render_sample_audio_overview() -> None:
    rows = _load_csv(ARTIFACTS / "step1" / "tables" / "sample_audio_records.csv").head(3)
    if rows.empty:
        return

    fig, axes = plt.subplots(len(rows), 2, figsize=figure_size(DOUBLE_COL_MM, 126))
    if len(rows) == 1:
        axes = np.array([axes])

    source_names = {
        "train_audio": "训练录音",
        "train_soundscapes": "声景录音",
    }
    last_image = None
    for index, row in rows.reset_index(drop=True).iterrows():
        audio_path = _resolve_sample_audio_path(str(row["source"]), str(row["filename"]))
        audio, sample_rate = librosa.load(audio_path, sr=32000, mono=True, duration=12.0)
        duration_seconds = len(audio) / sample_rate if sample_rate else 0.0
        time_axis = np.linspace(0.0, duration_seconds, num=len(audio))
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=128,
            hop_length=320,
            n_fft=1024,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)

        source_label = source_names.get(str(row["source"]), str(row["source"]))
        file_stem = Path(str(row["filename"])).stem
        if str(row["source"]) == "train_soundscapes":
            label_text = "多标签声景窗口"
        else:
            label_text = str(row.get("label_summary", "")).split("|")[0].strip()
        if len(label_text) > 18:
            label_text = label_text[:18] + "..."
        if len(file_stem) > 26:
            file_stem = file_stem[:26] + "..."

        wave_ax = axes[index, 0]
        wave_ax.plot(time_axis, audio, color=BASE_PALETTE["ink"], linewidth=0.45, rasterized=True)
        wave_ax.set_title(f"样本 {index + 1} 波形  {source_label}", pad=3)
        wave_ax.set_ylabel("振幅")
        wave_ax.text(
            0.01,
            0.92,
            file_stem,
            transform=wave_ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
            color=BASE_PALETTE["muted"],
        )
        clean_axis(wave_ax, grid_axis="y")

        mel_ax = axes[index, 1]
        last_image = mel_ax.imshow(
            mel_db,
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=-80,
            vmax=0,
            extent=[0.0, duration_seconds, 0, 128],
        )
        mel_ax.set_title(f"样本 {index + 1} log-Mel  {label_text}", pad=3)
        mel_ax.set_ylabel("Mel bin")
        clean_axis(mel_ax, grid_axis="y")

        if index != len(rows) - 1:
            wave_ax.set_xlabel("")
            mel_ax.set_xlabel("")
            wave_ax.set_xticklabels([])
            mel_ax.set_xticklabels([])
        else:
            wave_ax.set_xlabel("时间 (s)")
            mel_ax.set_xlabel("时间 (s)")

    fig.subplots_adjust(left=0.06, right=0.90, top=0.96, bottom=0.07, hspace=0.42, wspace=0.22)
    if last_image is not None:
        cax = fig.add_axes([0.925, 0.12, 0.012, 0.76])
        colorbar = fig.colorbar(last_image, cax=cax)
        colorbar.set_label("dB")
        colorbar.outline.set_linewidth(0.45)
    _save_to_all(
        fig,
        "sample_audio_overview.png",
        ARTIFACTS / "step1" / "figures" / "sample_audio_overview.png",
    )


def render_step1_figures() -> None:
    class_df = _load_csv(ARTIFACTS / "step1" / "tables" / "train_class_distribution.csv")
    labels_df = _load_csv(ARTIFACTS / "step1" / "tables" / "labels_per_window_distribution.csv")
    top_train_df = _load_csv(ARTIFACTS / "step1" / "tables" / "top_train_labels.csv").head(8)
    top_soundscape_df = _load_csv(ARTIFACTS / "step1" / "tables" / "top_soundscape_labels.csv").head(8)

    fig, ax = plt.subplots(figsize=figure_size(SINGLE_COL_MM, 58))
    ordered = class_df.sort_values("count", ascending=False)
    ax.barh(
        ordered["class_name"],
        ordered["count"],
        color=BASE_PALETTE["blue"],
        edgecolor=BASE_PALETTE["axis"],
        linewidth=0.45,
    )
    ax.invert_yaxis()
    ax.set_xlabel("录音数")
    clean_axis(ax, grid_axis="x")
    fig.tight_layout(pad=0.4)
    _save_to_all(
        fig,
        "train_class_distribution.png",
        ARTIFACTS / "step1" / "figures" / "train_class_distribution.png",
    )

    fig, ax = plt.subplots(figsize=figure_size(SINGLE_COL_MM, 56))
    x_vals = labels_df["labels_per_window"].to_numpy()
    y_vals = labels_df["window_count"].to_numpy()
    ax.bar(
        x_vals,
        y_vals,
        width=0.78,
        color=BASE_PALETTE["warm"],
        edgecolor=BASE_PALETTE["axis"],
        linewidth=0.45,
    )
    ax.set_xlabel("窗口标签数")
    ax.set_ylabel("窗口数")
    ax.set_xticks(x_vals)
    clean_axis(ax, grid_axis="y")
    fig.tight_layout(pad=0.4)
    _save_to_all(
        fig,
        "labels_per_window.png",
        ARTIFACTS / "step1" / "figures" / "labels_per_window.png",
    )

    _plot_top_counts(
        top_train_df,
        label_col="common_name",
        value_col="count",
        output_name="top_train_labels.png",
        artifact_target=ARTIFACTS / "step1" / "figures" / "top_train_labels.png",
        bar_color=BASE_PALETTE["teal"],
    )
    _plot_top_counts(
        top_soundscape_df,
        label_col="common_name",
        value_col="count",
        output_name="top_soundscape_labels.png",
        artifact_target=ARTIFACTS / "step1" / "figures" / "top_soundscape_labels.png",
        bar_color=BASE_PALETTE["green"],
    )
    _render_sample_audio_overview()


def render_step3_figures() -> None:
    cv_df = _load_csv(ARTIFACTS / "step3" / "tables" / "cv_results.csv")
    per_label_df = _load_csv(ARTIFACTS / "step3" / "tables" / "per_label_results.csv")
    active_labels_df = _load_csv(ARTIFACTS / "step2" / "tables" / "active_labels.csv")

    order = ["logistic_regression", "linear_svm", "random_forest", "knn"]
    cv_df["model"] = pd.Categorical(cv_df["model"], categories=order, ordered=True)
    plot_df = cv_df.sort_values("model").copy()
    plot_df["label"] = plot_df["model"].astype(str).map(format_model_label)
    colors = [color_for_model(str(name)) for name in plot_df["model"]]
    x = np.arange(len(plot_df))

    fig, axes = plt.subplots(1, 2, figsize=figure_size(MID_COL_MM, 54))
    metrics = [
        ("macro_roc_auc", "macro_roc_auc_std", "Macro ROC-AUC", 0.92, 0.99),
        ("macro_f1", "macro_f1_std", "Macro F1", 0.45, 0.62),
    ]
    for idx, (metric, metric_std, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        ax.bar(
            x,
            plot_df[metric].to_numpy(),
            yerr=plot_df[metric_std].to_numpy(),
            color=colors,
            edgecolor=BASE_PALETTE["axis"],
            linewidth=0.45,
            capsize=2.4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(plot_df["label"].tolist())
        ax.set_ylabel(ylabel)
        ax.set_ylim(ymin, ymax)
        clean_axis(ax, grid_axis="y")
        panel_label(ax, "A" if idx == 0 else "B")
    fig.tight_layout(pad=0.5, w_pad=1.0)
    _save_to_all(
        fig,
        "model_comparison.png",
        ARTIFACTS / "step3" / "figures" / "model_comparison.png",
    )

    merged = per_label_df.merge(active_labels_df[["label", "common_name"]], on="label", how="left")
    rf_df = merged[(merged["model"] == "random_forest") & merged["roc_auc"].notna()].copy()
    rf_df["display"] = rf_df["common_name"].fillna("").astype(str)
    rf_df["display"] = rf_df.apply(
        lambda row: row["display"] if row["display"] else str(row["label"]),
        axis=1,
    )
    bottom = rf_df.nsmallest(5, "roc_auc")
    top = rf_df.nlargest(5, "roc_auc")
    plot_rf = pd.concat([bottom, top], ignore_index=True)
    plot_rf["display"] = wrap_labels(plot_rf["display"].tolist(), width=20)
    colors_rf = [BASE_PALETTE["danger"]] * len(bottom) + [BASE_PALETTE["teal"]] * len(top)

    fig, ax = plt.subplots(figsize=figure_size(MID_COL_MM, 78))
    ypos = np.arange(len(plot_rf))
    ax.barh(
        ypos,
        plot_rf["roc_auc"].to_numpy(),
        color=colors_rf,
        edgecolor=BASE_PALETTE["axis"],
        linewidth=0.45,
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels(plot_rf["display"].tolist())
    ax.set_xlabel("Per-label ROC-AUC")
    ax.set_xlim(0.0, 1.0)
    ax.invert_yaxis()
    clean_axis(ax, grid_axis="x")
    fig.tight_layout(pad=0.5)
    _save_to_all(
        fig,
        "per_label_auc_rf.png",
        ARTIFACTS / "step3" / "figures" / "per_label_auc_top_bottom.png",
    )


def render_step3b_figure() -> None:
    df = _load_csv(ARTIFACTS / "step3b" / "tables" / "ablation_results.csv")
    order = [
        "A0_full",
        "A1_no_pitch",
        "A2_no_rhythm",
        "A3_no_timbre",
        "A4_no_mfcc",
        "A5_no_volume",
        "A6_only_mfcc",
        "A7_only_mfcc_timbre",
    ]
    df["subset"] = pd.Categorical(df["subset"], categories=order, ordered=True)
    df = df.sort_values("subset").copy()
    df["label"] = df["subset"].astype(str).map(format_subset_label)
    colors = [color_for_subset(str(name)) for name in df["subset"]]
    y = np.arange(len(df))

    fig, axes = plt.subplots(2, 1, figsize=figure_size(SINGLE_COL_MM, 104))
    metrics = [
        ("macro_roc_auc", "macro_roc_auc_std", "Macro ROC-AUC", 0.948, 0.986),
        ("mAP", "mAP_std", "mAP", 0.798, 0.865),
    ]
    base_auc = float(df.loc[df["subset"].astype(str) == "A0_full", "macro_roc_auc"].iloc[0])
    base_map = float(df.loc[df["subset"].astype(str) == "A0_full", "mAP"].iloc[0])
    baselines = [base_auc, base_map]
    for idx, (metric, metric_std, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        ax.barh(
            y,
            df[metric].to_numpy(),
            xerr=df[metric_std].to_numpy(),
            color=colors,
            edgecolor=BASE_PALETTE["axis"],
            linewidth=0.45,
            capsize=2.4,
        )
        ax.axvline(baselines[idx], color=BASE_PALETTE["muted"], linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(df["label"].tolist())
        ax.set_xlabel(ylabel)
        ax.set_xlim(ymin, ymax)
        ax.invert_yaxis()
        ax.tick_params(axis="both", labelsize=7.4)
        ax.xaxis.label.set_size(8.0)
        clean_axis(ax, grid_axis="x")
        panel_label(ax, "A" if idx == 0 else "B", x=-0.12, y=1.02)
    fig.tight_layout(pad=0.5, h_pad=1.0)
    _save_to_all(
        fig,
        "ablation_bar.png",
        ARTIFACTS / "step3b" / "figures" / "ablation_bar.png",
    )


def _group_epoch_history(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("epoch")
        .agg(
            train_loss_mean=("train_loss", "mean"),
            train_loss_std=("train_loss", "std"),
            val_loss_mean=("val_loss", "mean"),
            val_loss_std=("val_loss", "std"),
        )
        .reset_index()
        .fillna(0.0)
    )
    return grouped


def _plot_training_curves(df: pd.DataFrame, output_name: str, artifact_target: Path, title: str) -> None:
    grouped = _group_epoch_history(df)
    fig, ax = plt.subplots(figsize=figure_size(MID_COL_MM, 54))
    epochs = grouped["epoch"].to_numpy()
    train_mean = grouped["train_loss_mean"].to_numpy()
    train_std = grouped["train_loss_std"].to_numpy()
    val_mean = grouped["val_loss_mean"].to_numpy()
    val_std = grouped["val_loss_std"].to_numpy()
    ax.plot(epochs, train_mean, color=BASE_PALETTE["blue"], label="Train")
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, color=BASE_PALETTE["blue_light"], alpha=0.4)
    ax.plot(epochs, val_mean, color=BASE_PALETTE["warm"], label="Validation")
    ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, color=BASE_PALETTE["warm_light"], alpha=0.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax, grid_axis="y")
    ax.set_title(title, pad=4)
    fig.tight_layout(pad=0.4)
    _save_to_all(fig, output_name, artifact_target)


def render_step4_figures() -> None:
    step3_cv = _load_csv(ARTIFACTS / "step3" / "tables" / "cv_results.csv")
    step4_cv = _load_csv(ARTIFACTS / "step4" / "tables" / "cv_results.csv")
    step4_epoch = _load_csv(ARTIFACTS / "step4" / "tables" / "epoch_history.csv")

    best_classical = step3_cv.sort_values("macro_roc_auc", ascending=False).iloc[0]
    cnn_row = step4_cv.iloc[0]
    compare_df = pd.DataFrame(
        [
            {
                "label": format_model_label(str(best_classical["model"])),
                "macro_roc_auc": float(best_classical["macro_roc_auc"]),
                "macro_roc_auc_std": float(best_classical["macro_roc_auc_std"]),
                "macro_f1": float(best_classical["macro_f1"]),
                "macro_f1_std": float(best_classical["macro_f1_std"]),
                "color": color_for_model(str(best_classical["model"])),
            },
            {
                "label": "CNN",
                "macro_roc_auc": float(cnn_row["macro_roc_auc"]),
                "macro_roc_auc_std": float(cnn_row["macro_roc_auc_std"]),
                "macro_f1": float(cnn_row["macro_f1"]),
                "macro_f1_std": float(cnn_row["macro_f1_std"]),
                "color": color_for_model("cnn_logmel"),
            },
        ]
    )
    x = np.arange(len(compare_df))
    colors = compare_df["color"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=figure_size(MID_COL_MM, 52))
    metrics = [
        ("macro_roc_auc", "macro_roc_auc_std", "Macro ROC-AUC", 0.90, 0.99),
        ("macro_f1", "macro_f1_std", "Macro F1", 0.20, 0.62),
    ]
    for idx, (metric, metric_std, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        ax.bar(
            x,
            compare_df[metric].to_numpy(),
            yerr=compare_df[metric_std].to_numpy(),
            color=colors,
            edgecolor=BASE_PALETTE["axis"],
            linewidth=0.45,
            capsize=2.4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(compare_df["label"].tolist())
        ax.set_ylabel(ylabel)
        ax.set_ylim(ymin, ymax)
        clean_axis(ax, grid_axis="y")
        panel_label(ax, "A" if idx == 0 else "B")
    fig.tight_layout(pad=0.45, w_pad=1.0)
    _save_to_all(
        fig,
        "model_vs_classical.png",
        ARTIFACTS / "step4" / "figures" / "model_vs_classical.png",
    )

    _plot_training_curves(
        step4_epoch,
        "dl_training_curves.png",
        ARTIFACTS / "step4" / "figures" / "dl_training_curves.png",
        "CNN training loss across folds",
    )


def render_step4b_figures() -> None:
    step4_cv = _load_csv(ARTIFACTS / "step4" / "tables" / "cv_results.csv")
    step4b_cv = _load_csv(ARTIFACTS / "step4b" / "tables" / "cv_results.csv")
    step4b_epoch = _load_csv(ARTIFACTS / "step4b" / "tables" / "epoch_history.csv")

    base_cnn = step4_cv.iloc[0]
    crnn = step4b_cv.iloc[0]
    df = pd.DataFrame(
        [
            {
                "label": "CNN",
                "macro_roc_auc": float(base_cnn["macro_roc_auc"]),
                "macro_roc_auc_std": float(base_cnn["macro_roc_auc_std"]),
                "mAP": float(base_cnn["mAP"]),
                "mAP_std": float(base_cnn["mAP_std"]),
                "color": color_for_model("cnn_logmel"),
            },
            {
                "label": "CRNN",
                "macro_roc_auc": float(crnn["macro_roc_auc"]),
                "macro_roc_auc_std": float(crnn["macro_roc_auc_std"]),
                "mAP": float(crnn["mAP"]),
                "mAP_std": float(crnn["mAP_std"]),
                "color": color_for_model("crnn_logmel"),
            },
        ]
    )
    x = np.arange(len(df))
    colors = df["color"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=figure_size(MID_COL_MM, 52))
    metrics = [
        ("macro_roc_auc", "macro_roc_auc_std", "Macro ROC-AUC", 0.88, 0.95),
        ("mAP", "mAP_std", "mAP", 0.40, 0.58),
    ]
    for idx, (metric, metric_std, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        ax.bar(
            x,
            df[metric].to_numpy(),
            yerr=df[metric_std].to_numpy(),
            color=colors,
            edgecolor=BASE_PALETTE["axis"],
            linewidth=0.45,
            capsize=2.4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df["label"].tolist())
        ax.set_ylabel(ylabel)
        ax.set_ylim(ymin, ymax)
        clean_axis(ax, grid_axis="y")
        panel_label(ax, "A" if idx == 0 else "B")
    fig.tight_layout(pad=0.45, w_pad=1.0)
    _save_to_all(
        fig,
        "cnn_vs_crnn.png",
        ARTIFACTS / "step4b" / "figures" / "cnn_vs_crnn.png",
    )

    _plot_training_curves(
        step4b_epoch,
        "crnn_training_curves.png",
        ARTIFACTS / "step4b" / "figures" / "crnn_training_curves.png",
        "CRNN training loss across folds",
    )


def render_step4c_figures() -> None:
    step4b_cv = _load_csv(ARTIFACTS / "step4b" / "tables" / "cv_results.csv")
    step4c_cv = _load_csv(ARTIFACTS / "step4c" / "tables" / "cv_results.csv")
    step4c_epoch = _load_csv(ARTIFACTS / "step4c" / "tables" / "epoch_history.csv")

    base = step4b_cv.iloc[0]
    aug = step4c_cv.iloc[0]
    df = pd.DataFrame(
        [
            {
                "label": "CRNN",
                "macro_roc_auc": float(base["macro_roc_auc"]),
                "macro_roc_auc_std": float(base["macro_roc_auc_std"]),
                "mAP": float(base["mAP"]),
                "mAP_std": float(base["mAP_std"]),
                "macro_f1": float(base["macro_f1"]),
                "macro_f1_std": float(base["macro_f1_std"]),
                "color": color_for_model("crnn_logmel"),
            },
            {
                "label": "CRNN +\nSpecAugment",
                "macro_roc_auc": float(aug["macro_roc_auc"]),
                "macro_roc_auc_std": float(aug["macro_roc_auc_std"]),
                "mAP": float(aug["mAP"]),
                "mAP_std": float(aug["mAP_std"]),
                "macro_f1": float(aug["macro_f1"]),
                "macro_f1_std": float(aug["macro_f1_std"]),
                "color": color_for_model("crnn_logmel_specaug"),
            },
        ]
    )
    x = np.arange(len(df))
    colors = df["color"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=figure_size(DOUBLE_COL_MM, 48))
    metrics = [
        ("macro_roc_auc", "macro_roc_auc_std", "Macro ROC-AUC", 0.84, 0.95),
        ("mAP", "mAP_std", "mAP", 0.38, 0.56),
        ("macro_f1", "macro_f1_std", "Macro F1", 0.18, 0.30),
    ]
    labels = ["A", "B", "C"]
    for idx, (metric, metric_std, ylabel, ymin, ymax) in enumerate(metrics):
        ax = axes[idx]
        ax.bar(
            x,
            df[metric].to_numpy(),
            yerr=df[metric_std].to_numpy(),
            color=colors,
            edgecolor=BASE_PALETTE["axis"],
            linewidth=0.45,
            capsize=2.4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df["label"].tolist())
        ax.set_ylabel(ylabel)
        ax.set_ylim(ymin, ymax)
        clean_axis(ax, grid_axis="y")
        panel_label(ax, labels[idx])
    fig.tight_layout(pad=0.45, w_pad=1.0)
    _save_to_all(
        fig,
        "crnn_vs_specaug.png",
        ARTIFACTS / "step4c" / "figures" / "crnn_vs_specaug.png",
    )

    _plot_training_curves(
        step4c_epoch,
        "specaug_training_curves.png",
        ARTIFACTS / "step4c" / "figures" / "specaug_training_curves.png",
        "CRNN + SpecAugment training loss across folds",
    )


def main() -> int:
    apply_style()
    render_step1_figures()
    render_step3_figures()
    render_step3b_figure()
    render_step4_figures()
    render_step4b_figures()
    render_step4c_figures()
    print("Rendered publication-style figures to report/jcip_course_report/figures and artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
