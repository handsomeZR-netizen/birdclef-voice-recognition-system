from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_step3.config import Step3Config  # noqa: E402
from birdclef_step3.data import load_step3_dataset  # noqa: E402
from birdclef_step3.metrics import compute_fold_metrics  # noqa: E402


ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "step3c"
TABLES_DIR = ARTIFACTS_DIR / "tables"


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


def _load_groups(config: Step3Config, window_ids: list[str]) -> np.ndarray:
    window_index_df = pd.read_csv(config.step2_tables_dir / "window_index.csv")
    window_index_df = window_index_df.drop_duplicates(subset=["window_id"], keep="first")
    lookup = dict(zip(window_index_df["window_id"].astype(str), window_index_df["filename"].astype(str)))
    groups = np.array([lookup[wid] for wid in window_ids])
    return groups


def main() -> int:
    for d in (ARTIFACTS_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    config = Step3Config.from_project_root(PROJECT_ROOT)
    X, Y, _, label_columns, window_ids, _, dataset_info = load_step3_dataset(config)
    groups = _load_groups(config, window_ids)
    unique_groups = sorted(set(groups.tolist()))
    print(f"Loaded {len(X)} samples, {len(unique_groups)} unique soundscape files (groups), {Y.shape[1]} labels.")

    # Random KFold rerun (matches step3 baseline) for a like-for-like comparison.
    from sklearn.model_selection import KFold

    Y_array = Y.to_numpy(dtype=np.int64)
    n_samples, n_labels = Y_array.shape

    def _run_one(splitter, splits, name: str) -> dict[str, object]:
        base = _build_rf(config)
        oof = np.zeros((n_samples, n_labels), dtype=np.float64)
        fold_rows: list[dict[str, object]] = []
        start = time.perf_counter()
        for fold_index, (train_idx, valid_idx) in enumerate(splits, start=1):
            model = clone(base)
            model.fit(X.iloc[train_idx], Y.iloc[train_idx])
            proba = np.asarray(model.predict_proba(X.iloc[valid_idx]), dtype=np.float64)
            oof[valid_idx, :] = proba
            y_pred = (proba >= 0.5).astype(int)
            metrics = compute_fold_metrics(Y_array[valid_idx], proba, y_pred)
            fold_rows.append({"cv": name, "fold": fold_index, **metrics})
            print(f"[{name} fold {fold_index}] AUC={metrics['macro_roc_auc']:.4f} F1={metrics['macro_f1']:.4f} mAP={metrics['mAP']:.4f}")
        elapsed = time.perf_counter() - start
        cv_row: dict[str, object] = {"cv": name, "fit_seconds": round(elapsed, 3)}
        for metric_name in ["macro_roc_auc", "macro_f1", "macro_precision", "macro_recall", "mAP"]:
            values = [float(r[metric_name]) for r in fold_rows]
            cv_row[metric_name] = float(np.mean(values))
            cv_row[f"{metric_name}_std"] = float(np.std(values))
        return {"cv_row": cv_row, "fold_rows": fold_rows}

    kfold = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
    print("\n>>> KFold (random) rerun for parity with Step 3 ...")
    kfold_result = _run_one(kfold, kfold.split(X), name="kfold_random")

    group_kfold = GroupKFold(n_splits=config.n_splits)
    print("\n>>> GroupKFold (group=soundscape filename) ...")
    groupcv_result = _run_one(group_kfold, group_kfold.split(X, Y, groups), name="groupkfold_filename")

    cv_df = pd.DataFrame([kfold_result["cv_row"], groupcv_result["cv_row"]])
    cv_df.to_csv(TABLES_DIR / "groupcv_results.csv", index=False)
    pd.DataFrame(kfold_result["fold_rows"] + groupcv_result["fold_rows"]).to_csv(
        TABLES_DIR / "groupcv_fold_results.csv", index=False
    )

    delta_auc = float(kfold_result["cv_row"]["macro_roc_auc"] - groupcv_result["cv_row"]["macro_roc_auc"])
    delta_map = float(kfold_result["cv_row"]["mAP"] - groupcv_result["cv_row"]["mAP"])

    summary = {
        "model": "random_forest",
        "n_splits": config.n_splits,
        "random_seed": config.random_seed,
        "sample_count": int(dataset_info["merged_sample_count"]),
        "unique_group_count": int(len(unique_groups)),
        "kfold_random": kfold_result["cv_row"],
        "groupkfold_filename": groupcv_result["cv_row"],
        "delta_macro_roc_auc": delta_auc,
        "delta_mAP": delta_map,
        "interpretation": (
            "GroupKFold by soundscape filename keeps all 5-second windows of one recording "
            "in the same fold, eliminating same-source leakage. The drop from KFold-random to "
            "GroupKFold quantifies the optimistic bias in the original Step 3 result."
        ),
    }
    with (TABLES_DIR / "groupcv_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    artifact_manifest = {
        "tables": [
            "groupcv_results.csv",
            "groupcv_fold_results.csv",
            "groupcv_summary.json",
        ],
    }
    with (ARTIFACTS_DIR / "artifact_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact_manifest, handle, indent=2, ensure_ascii=False)

    print("\n=== KFold vs GroupKFold (Random Forest) ===")
    print(cv_df[["cv", "macro_roc_auc", "macro_roc_auc_std", "macro_f1", "mAP"]].to_string(index=False))
    print(f"\nΔ macro_roc_auc = {delta_auc:+.4f}")
    print(f"Δ mAP           = {delta_map:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
