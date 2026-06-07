from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .config import Step3Config


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _plot_model_comparison(cv_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(cv_df["model"], cv_df["macro_roc_auc"], color="#2a6f97")
    ax.errorbar(
        cv_df["model"],
        cv_df["macro_roc_auc"],
        yerr=cv_df["macro_roc_auc_std"],
        fmt="none",
        ecolor="#111111",
        capsize=4,
    )
    ax.set_title("Classical ML Model Comparison")
    ax.set_ylabel("Macro ROC-AUC")
    ax.set_xlabel("Model")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_ylim(0.0, min(1.0, max(cv_df["macro_roc_auc"]) + 0.1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_per_label_top_bottom(
    per_label_df: pd.DataFrame,
    *,
    model_name: str,
    active_labels_df: pd.DataFrame,
    output_path: Path,
    count: int,
) -> None:
    model_df = per_label_df[(per_label_df["model"] == model_name) & per_label_df["roc_auc"].notna()].copy()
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
    ax.set_title(f"Per-label ROC-AUC: Bottom and Top {count} for {model_name}")
    ax.set_xlabel("ROC-AUC")
    ax.set_ylabel("Label")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def export_step3_artifacts(
    config: Step3Config,
    *,
    cv_results: list[dict[str, object]],
    fold_results: list[dict[str, object]],
    per_label_results: list[dict[str, object]],
    oof_predictions: pd.DataFrame,
    active_labels_df: pd.DataFrame,
    training_manifest: dict[str, object],
    training_qc: dict[str, object],
) -> dict[str, object]:
    cv_df = pd.DataFrame(cv_results)
    fold_df = pd.DataFrame(fold_results)
    per_label_df = pd.DataFrame(per_label_results)

    cv_df.to_csv(config.tables_dir / "cv_results.csv", index=False)
    fold_df.to_csv(config.tables_dir / "fold_results.csv", index=False)
    per_label_df.to_csv(config.tables_dir / "per_label_results.csv", index=False)
    oof_predictions.to_csv(config.tables_dir / "oof_predictions.csv", index=False)
    _write_json(config.tables_dir / "training_manifest.json", training_manifest)
    _write_json(config.tables_dir / "training_qc.json", training_qc)

    _plot_model_comparison(cv_df, config.figures_dir / "model_comparison.png")
    best_model = cv_df.sort_values("macro_roc_auc", ascending=False).iloc[0]["model"]
    _plot_per_label_top_bottom(
        per_label_df,
        model_name=str(best_model),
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
            "training_manifest.json",
            "training_qc.json",
        ],
        "figures": [
            "model_comparison.png",
            "per_label_auc_top_bottom.png",
        ],
    }
    _write_json(config.artifacts_dir / "artifact_manifest.json", artifact_manifest)
    return artifact_manifest
