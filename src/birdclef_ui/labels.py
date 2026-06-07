from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(slots=True)
class LabelLookup:
    label_columns: list[str]
    active_labels_df: pd.DataFrame


def load_label_lookup(label_columns_path: Path, active_labels_path: Path) -> LabelLookup:
    with label_columns_path.open("r", encoding="utf-8") as handle:
        label_columns = [str(label) for label in json.load(handle)]
    active_labels_df = pd.read_csv(active_labels_path)
    active_labels_df["label"] = active_labels_df["label"].astype(str)
    return LabelLookup(label_columns=label_columns, active_labels_df=active_labels_df)


def top_k_table(
    probabilities: list[float],
    label_columns: list[str],
    active_labels_df: pd.DataFrame,
    k: int = 3,
) -> pd.DataFrame:
    ranking = sorted(
        zip(label_columns, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )[:k]
    rows: list[dict[str, object]] = []
    for label, probability in ranking:
        match = active_labels_df.loc[active_labels_df["label"] == str(label)]
        common_name = match["common_name"].iloc[0] if not match.empty else ""
        scientific_name = match["scientific_name"].iloc[0] if not match.empty else ""
        class_name = match["class_name"].iloc[0] if not match.empty else ""
        rows.append(
            {
                "label": str(label),
                "common_name": str(common_name),
                "scientific_name": str(scientific_name),
                "class_name": str(class_name),
                "probability": round(float(probability), 6),
            }
        )
    return pd.DataFrame(rows)
