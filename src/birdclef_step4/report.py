from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .config import Step4Config


def _write_json(path: Path, payload: dict[str, object] | list[object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _plot_model_vs_classical(step3_cv_df: pd.DataFrame, step4_cv_df: pd.DataFrame, output_path: Path) -> None:
    best_classical = step3_cv_df.sort_values("macro_roc_auc", ascending=False).iloc[0]
    comparison_df = pd.DataFrame(
        [
            {
                "model": str(best_classical["model"]),
                "family": "Classical ML",
                "macro_roc_auc": float(best_classical["macro_roc_auc"]),
                "macro_f1": float(best_classical["macro_f1"]),
            },
            {
                "model": str(step4_cv_df.iloc[0]["model"]),
                "family": "CNN",
                "macro_roc_auc": float(step4_cv_df.iloc[0]["macro_roc_auc"]),
                "macro_f1": float(step4_cv_df.iloc[0]["macro_f1"]),
            },
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].bar(comparison_df["family"], comparison_df["macro_roc_auc"], color=["#2a6f97", "#f4a261"])
    axes[0].set_title("Macro ROC-AUC")
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1].bar(comparison_df["family"], comparison_df["macro_f1"], color=["#2a6f97", "#f4a261"])
    axes[1].set_title("Macro F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Classical ML vs CNN on 5-second Soundscape Windows")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(epoch_history_df: pd.DataFrame, output_path: Path) -> None:
    grouped = epoch_history_df.groupby("epoch", as_index=False)[["train_loss", "val_loss"]].mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(grouped["epoch"], grouped["train_loss"], label="Train loss", color="#264653")
    ax.plot(grouped["epoch"], grouped["val_loss"], label="Validation loss", color="#e76f51")
    ax.set_title("CNN Training Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_per_label_top_bottom(
    per_label_df: pd.DataFrame,
    active_labels_df: pd.DataFrame,
    output_path: Path,
    count: int,
) -> None:
    model_df = per_label_df[per_label_df["roc_auc"].notna()].copy()
    merged_df = model_df.merge(active_labels_df, on="label", how="left")
    merged_df["label_display"] = merged_df["common_name"].fillna("").astype(str)
    merged_df["label_display"] = merged_df.apply(
        lambda row: f"{row['label_display']} ({row['label']})" if row["label_display"] else str(row["label"]),
        axis=1,
    )

    bottom_df = merged_df.nsmallest(count, "roc_auc")
    top_df = merged_df.nlargest(count, "roc_auc")
    plot_df = pd.concat([bottom_df, top_df], ignore_index=True)
    colors = ["#e76f51"] * len(bottom_df) + ["#2a9d8f"] * len(top_df)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(plot_df["label_display"], plot_df["roc_auc"], color=colors)
    ax.set_title(f"Per-label ROC-AUC: Bottom and Top {count} for cnn_logmel")
    ax.set_xlabel("ROC-AUC")
    ax.set_ylabel("Label")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_step4_artifacts(
    config: Step4Config,
    *,
    cv_results: list[dict[str, object]],
    fold_results: list[dict[str, object]],
    per_label_results: list[dict[str, object]],
    oof_predictions: pd.DataFrame,
    epoch_history: pd.DataFrame,
    active_labels_df: pd.DataFrame,
    training_manifest: dict[str, object],
    training_qc: dict[str, object],
    runtime_environment: dict[str, object],
    saved_model_paths: list[str],
) -> dict[str, object]:
    cv_df = pd.DataFrame(cv_results)
    fold_df = pd.DataFrame(fold_results)
    per_label_df = pd.DataFrame(per_label_results)
    step3_cv_df = pd.read_csv(config.step3_tables_dir / "cv_results.csv")

    cv_df.to_csv(config.tables_dir / "cv_results.csv", index=False)
    fold_df.to_csv(config.tables_dir / "fold_results.csv", index=False)
    per_label_df.to_csv(config.tables_dir / "per_label_results.csv", index=False)
    oof_predictions.to_csv(config.tables_dir / "oof_predictions.csv", index=False)
    epoch_history.to_csv(config.tables_dir / "epoch_history.csv", index=False)
    _write_json(config.training_manifest_path, training_manifest)
    _write_json(config.training_qc_path, training_qc)
    _write_json(config.runtime_environment_path, runtime_environment)
    _write_json(config.label_columns_path, training_manifest["label_columns"])
    _write_json(config.model_config_path, training_manifest["model_config"])

    _plot_model_vs_classical(step3_cv_df, cv_df, config.figures_dir / "model_vs_classical.png")
    _plot_training_curves(epoch_history, config.figures_dir / "dl_training_curves.png")
    _plot_per_label_top_bottom(
        per_label_df,
        active_labels_df=active_labels_df,
        output_path=config.figures_dir / "per_label_auc_top_bottom.png",
        count=config.top_bottom_plot_count,
    )

    artifact_manifest = {
        "tables": [
            "cv_results.csv",
            "fold_results.csv",
            "per_label_results.csv",
            "oof_predictions.csv",
            "epoch_history.csv",
            "spectrogram_metadata.csv",
            "precompute_qc.json",
            "runtime_environment.json",
            "training_manifest.json",
            "training_qc.json",
        ],
        "figures": [
            "model_vs_classical.png",
            "dl_training_curves.png",
            "per_label_auc_top_bottom.png",
        ],
        "files": saved_model_paths
        + [
            str(config.label_columns_path.relative_to(config.artifacts_dir)),
            str(config.model_config_path.relative_to(config.artifacts_dir)),
            str(config.mel_specs_path.relative_to(config.artifacts_dir)),
            str(config.label_array_path.relative_to(config.artifacts_dir)),
        ],
    }
    _write_json(config.artifacts_dir / "artifact_manifest.json", artifact_manifest)
    return artifact_manifest
