from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning

from .config import Step3Config
from .metrics import compute_fold_metrics, compute_per_label_metrics


def _ensure_2d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _score_and_pred(model: object, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_proba"):
        y_score = _ensure_2d(model.predict_proba(X))
        y_pred = (y_score >= 0.5).astype(int)
        return y_score, y_pred
    if hasattr(model, "decision_function"):
        y_score = _ensure_2d(model.decision_function(X))
        y_pred = (y_score > 0.0).astype(int)
        return y_score, y_pred
    y_pred = _ensure_2d(model.predict(X)).astype(int)
    return y_pred.astype(np.float64), y_pred


def run_cv_training(
    config: Step3Config,
    *,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    models: dict[str, object],
    window_ids: list[str],
) -> dict[str, object]:
    splitter = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
    label_columns = [str(column) for column in Y.columns.tolist()]
    oof_frames: list[pd.DataFrame] = [pd.DataFrame({"window_id": window_ids})]
    fold_rows: list[dict[str, object]] = []
    cv_rows: list[dict[str, object]] = []
    per_label_rows: list[dict[str, object]] = []
    model_timings: dict[str, float] = {}

    X_values = X.reset_index(drop=True)
    Y_values = Y.reset_index(drop=True)

    for model_name, base_model in models.items():
        model_start = time.perf_counter()
        oof_scores = np.zeros((len(X_values), len(label_columns)), dtype=np.float64)
        fold_metric_rows: list[dict[str, object]] = []

        for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(X_values), start=1):
            model = clone(base_model)
            X_train = X_values.iloc[train_idx]
            X_valid = X_values.iloc[valid_idx]
            y_train = Y_values.iloc[train_idx]
            y_valid = Y_values.iloc[valid_idx]

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Label .* is present in all training examples.")
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                model.fit(X_train, y_train)
            y_score, y_pred = _score_and_pred(model, X_valid)
            y_true = y_valid.to_numpy(dtype=np.int64)

            oof_scores[valid_idx, :] = y_score
            metrics = compute_fold_metrics(y_true, y_score, y_pred)
            fold_row = {"model": model_name, "fold": fold_index, **metrics}
            fold_rows.append(fold_row)
            fold_metric_rows.append(fold_row)

        model_elapsed = time.perf_counter() - model_start
        model_timings[model_name] = round(model_elapsed, 3)
        model_oof_df = pd.DataFrame(
            oof_scores,
            columns=[f"{model_name}__{label}" for label in label_columns],
        )
        oof_frames.append(model_oof_df)

        metric_names = ["macro_roc_auc", "macro_f1", "macro_precision", "macro_recall", "mAP"]
        cv_row: dict[str, object] = {"model": model_name, "fit_seconds": round(model_elapsed, 3)}
        for metric_name in metric_names:
            metric_values = [float(row[metric_name]) for row in fold_metric_rows]
            cv_row[metric_name] = float(np.mean(metric_values)) if metric_values else 0.0
            cv_row[f"{metric_name}_std"] = float(np.std(metric_values)) if metric_values else 0.0
        cv_rows.append(cv_row)

        per_label_metrics = compute_per_label_metrics(Y_values.to_numpy(dtype=np.int64), oof_scores, label_columns)
        for row in per_label_metrics:
            row["model"] = model_name
            per_label_rows.append(row)

    return {
        "cv_results": cv_rows,
        "fold_results": fold_rows,
        "per_label_results": per_label_rows,
        "oof_predictions": pd.concat(oof_frames, axis=1),
        "model_timings": model_timings,
        "label_columns": label_columns,
    }
