from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Step3Config


def load_step3_dataset(
    config: Step3Config,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[str], pd.DataFrame, dict[str, int]]:
    features_path = config.step2_tables_dir / "ml_features.csv"
    labels_path = config.step2_tables_dir / "label_matrix.csv"
    active_labels_path = config.step2_tables_dir / "active_labels.csv"
    window_index_path = config.step2_tables_dir / "window_index.csv"

    features_df = pd.read_csv(features_path)
    labels_df = pd.read_csv(labels_path)
    active_labels_df = pd.read_csv(active_labels_path)
    window_index_df = pd.read_csv(window_index_path)

    dataset_info = {
        "features_raw_rows": int(len(features_df)),
        "labels_raw_rows": int(len(labels_df)),
        "window_index_raw_rows": int(len(window_index_df)),
    }

    features_df = features_df.drop_duplicates(subset=["window_id"], keep="first").copy()
    labels_df = labels_df.drop_duplicates(subset=["window_id"], keep="first").copy()
    window_index_df = window_index_df.drop_duplicates(subset=["window_id"], keep="first").copy()

    dataset_info.update(
        {
            "features_dedup_rows": int(len(features_df)),
            "labels_dedup_rows": int(len(labels_df)),
            "window_index_dedup_rows": int(len(window_index_df)),
            "features_duplicates_removed": int(dataset_info["features_raw_rows"] - len(features_df)),
            "labels_duplicates_removed": int(dataset_info["labels_raw_rows"] - len(labels_df)),
            "window_index_duplicates_removed": int(dataset_info["window_index_raw_rows"] - len(window_index_df)),
        }
    )

    merged_df = features_df.merge(labels_df, on="window_id", how="inner", validate="one_to_one")
    merged_df = merged_df.merge(
        window_index_df[["window_id", "filename", "start_sec", "end_sec", "labels_raw", "class_names"]],
        on="window_id",
        how="inner",
        validate="one_to_one",
    )

    feature_columns = [column for column in features_df.columns if column != "window_id"]
    label_columns = [str(label) for label in active_labels_df["label"].tolist()]

    X = merged_df[feature_columns].copy()
    Y = merged_df[label_columns].copy()
    window_ids = merged_df["window_id"].astype(str).tolist()

    dataset_info["merged_sample_count"] = int(len(merged_df))

    return X, Y, feature_columns, label_columns, window_ids, active_labels_df, dataset_info
