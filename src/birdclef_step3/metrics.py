from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def _safe_macro_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc_values: list[float] = []
    for column_index in range(y_true.shape[1]):
        column_true = y_true[:, column_index]
        if np.unique(column_true).size < 2:
            continue
        auc_values.append(float(roc_auc_score(column_true, y_score[:, column_index])))
    return float(np.mean(auc_values)) if auc_values else 0.0


def _safe_macro_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    ap_values: list[float] = []
    for column_index in range(y_true.shape[1]):
        column_true = y_true[:, column_index]
        if np.sum(column_true) == 0:
            continue
        ap_values.append(float(average_precision_score(column_true, y_score[:, column_index])))
    return float(np.mean(ap_values)) if ap_values else 0.0


def compute_fold_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "macro_roc_auc": _safe_macro_auc(y_true, y_score),
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "mAP": _safe_macro_ap(y_true, y_score),
    }


def compute_per_label_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_columns: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for column_index, label in enumerate(label_columns):
        column_true = y_true[:, column_index]
        positive_count = int(np.sum(column_true))
        negative_count = int(column_true.shape[0] - positive_count)
        row: dict[str, object] = {
            "label": label,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "roc_auc": None,
            "average_precision": None,
        }
        if np.unique(column_true).size >= 2:
            row["roc_auc"] = float(roc_auc_score(column_true, y_score[:, column_index]))
        if positive_count > 0:
            row["average_precision"] = float(average_precision_score(column_true, y_score[:, column_index]))
        rows.append(row)
    return rows
