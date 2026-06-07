from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_step3.config import Step3Config  # noqa: E402
from birdclef_step3.data import load_step3_dataset  # noqa: E402
from birdclef_step3.metrics import compute_fold_metrics  # noqa: E402


ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "step3b"
TABLES_DIR = ARTIFACTS_DIR / "tables"
FIGURES_DIR = ARTIFACTS_DIR / "figures"


# Family identification by column-name prefix.
MFCC_PREFIXES = ("mfcc_", "delta_mfcc_", "delta2_mfcc_")
PITCH_PREFIXES = ("f0_", "voiced_ratio")
VOLUME_PREFIXES = ("rms_", "dynamic_range")
RHYTHM_PREFIXES = ("onset_", "peak_")
TIMBRE_PREFIXES = (
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    "spectral_contrast",
    "zero_crossing_rate",
)


def _columns_matching(columns: list[str], prefixes: tuple[str, ...]) -> list[str]:
    return [c for c in columns if any(c.startswith(p) for p in prefixes)]


def _build_rf(config: Step3Config) -> OneVsRestClassifier:
    return OneVsRestClassifier(
        RandomForestClassifier(
            n_estimators=config.rf_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=config.random_seed,
            n_jobs=-1,
        )
    )


def _run_one_subset(
    name: str,
    *,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    config: Step3Config,
) -> dict[str, object]:
    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
    base_model = _build_rf(config)
    fold_metric_rows: list[dict[str, object]] = []
    Y_array = Y.to_numpy(dtype=np.int64)
    n_samples, n_labels = Y_array.shape
    oof_scores = np.zeros((n_samples, n_labels), dtype=np.float64)
    start = time.perf_counter()

    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
        model = clone(base_model)
        model.fit(X.iloc[train_idx], Y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[valid_idx])
        proba = np.asarray(proba, dtype=np.float64)
        oof_scores[valid_idx, :] = proba
        y_pred = (proba >= 0.5).astype(int)
        metrics = compute_fold_metrics(Y_array[valid_idx], proba, y_pred)
        metrics_row = {"subset": name, "fold": fold_index, **metrics}
        fold_metric_rows.append(metrics_row)
        print(
            f"[{name} fold {fold_index}] AUC={metrics['macro_roc_auc']:.4f} "
            f"F1={metrics['macro_f1']:.4f} mAP={metrics['mAP']:.4f}"
        )

    elapsed = time.perf_counter() - start
    cv_row: dict[str, object] = {
        "subset": name,
        "feature_count": int(X.shape[1]),
        "fit_seconds": round(elapsed, 3),
    }
    for metric_name in ["macro_roc_auc", "macro_f1", "macro_precision", "macro_recall", "mAP"]:
        values = [float(r[metric_name]) for r in fold_metric_rows]
        cv_row[metric_name] = float(np.mean(values))
        cv_row[f"{metric_name}_std"] = float(np.std(values))
    return {"cv_row": cv_row, "fold_rows": fold_metric_rows}


def _build_subsets(feature_columns: list[str]) -> dict[str, list[str]]:
    mfcc_cols = _columns_matching(feature_columns, MFCC_PREFIXES)
    pitch_cols = _columns_matching(feature_columns, PITCH_PREFIXES)
    volume_cols = _columns_matching(feature_columns, VOLUME_PREFIXES)
    rhythm_cols = _columns_matching(feature_columns, RHYTHM_PREFIXES)
    timbre_cols = _columns_matching(feature_columns, TIMBRE_PREFIXES)
    mfcc_timbre_cols = sorted(set(mfcc_cols + timbre_cols), key=feature_columns.index)

    subsets = {
        "A0_full": list(feature_columns),
        "A1_no_pitch": [c for c in feature_columns if c not in set(pitch_cols)],
        "A2_no_rhythm": [c for c in feature_columns if c not in set(rhythm_cols)],
        "A3_no_timbre": [c for c in feature_columns if c not in set(timbre_cols)],
        "A4_no_mfcc": [c for c in feature_columns if c not in set(mfcc_cols)],
        "A5_no_volume": [c for c in feature_columns if c not in set(volume_cols)],
        "A6_only_mfcc": mfcc_cols,
        "A7_only_mfcc_timbre": mfcc_timbre_cols,
    }
    print("Feature family sizes:")
    print(f"  mfcc   removed: {len(mfcc_cols)} (showing first 6) → {mfcc_cols[:6]}...")
    print(f"  pitch  removed: {len(pitch_cols)} → {pitch_cols}")
    print(f"  volume removed: {len(volume_cols)} → {volume_cols}")
    print(f"  rhythm removed: {len(rhythm_cols)} → {rhythm_cols}")
    print(f"  timbre removed: {len(timbre_cols)} (showing first 6) → {timbre_cols[:6]}...")
    return subsets


def _plot_ablation(cv_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    metrics = ["macro_roc_auc", "mAP"]
    titles = ["Macro ROC-AUC", "mAP"]
    colors = ["#264653", "#e76f51", "#2a9d8f", "#f4a261", "#8ab17d", "#b56576", "#6d597a", "#577590"]
    for ax, metric, title in zip(axes, metrics, titles):
        ax.bar(cv_df["subset"], cv_df[metric], color=colors[: len(cv_df)])
        ax.set_title(title)
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        for tick in ax.get_xticklabels():
            tick.set_rotation(25)
            tick.set_ha("right")
    fig.suptitle("Feature-family ablation on Random Forest (5-fold CV)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    for d in (ARTIFACTS_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    config = Step3Config.from_project_root(PROJECT_ROOT)
    X, Y, feature_columns, _, _, _, dataset_info = load_step3_dataset(config)

    print(f"Loaded {len(X)} samples, {len(feature_columns)} features, {Y.shape[1]} labels.")
    subsets = _build_subsets(feature_columns)

    cv_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for name, columns in subsets.items():
        if not columns:
            print(f"[{name}] empty subset, skipping.")
            continue
        print(f"\n>>> Subset {name}: {len(columns)} features")
        result = _run_one_subset(name, X=X[columns], Y=Y, config=config)
        cv_rows.append(result["cv_row"])
        fold_rows.extend(result["fold_rows"])

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(TABLES_DIR / "ablation_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TABLES_DIR / "ablation_fold_results.csv", index=False)

    summary = {
        "subsets": [
            {
                "name": row["subset"],
                "feature_count": int(row["feature_count"]),
                "macro_roc_auc": float(row["macro_roc_auc"]),
                "macro_roc_auc_std": float(row["macro_roc_auc_std"]),
                "macro_f1": float(row["macro_f1"]),
                "mAP": float(row["mAP"]),
                "fit_seconds": float(row["fit_seconds"]),
            }
            for row in cv_rows
        ],
        "model": "random_forest",
        "n_splits": config.n_splits,
        "random_seed": config.random_seed,
        "sample_count": int(dataset_info["merged_sample_count"]),
    }
    with (TABLES_DIR / "ablation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    _plot_ablation(cv_df, FIGURES_DIR / "ablation_bar.png")

    artifact_manifest = {
        "tables": [
            "ablation_results.csv",
            "ablation_fold_results.csv",
            "ablation_summary.json",
        ],
        "figures": ["ablation_bar.png"],
    }
    with (ARTIFACTS_DIR / "artifact_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact_manifest, handle, indent=2, ensure_ascii=False)

    print("\n=== Ablation summary (Random Forest, 5-fold CV) ===")
    print(cv_df[["subset", "feature_count", "macro_roc_auc", "macro_roc_auc_std", "macro_f1", "mAP"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
