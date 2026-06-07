from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import Step2Config


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def build_label_matrix(
    window_records: list[dict[str, object]],
    taxonomy_by_label: dict[str, dict[str, str]],
) -> tuple[list[str], list[dict[str, object]], list[dict[str, object]]]:
    window_counts: dict[str, int] = {}
    for window_record in window_records:
        labels = [label for label in str(window_record["labels_raw"]).split(";") if label]
        for label in sorted(set(labels)):
            window_counts[label] = window_counts.get(label, 0) + 1

    active_labels = sorted(window_counts)
    active_label_rows: list[dict[str, object]] = []
    for index, label in enumerate(active_labels):
        meta = taxonomy_by_label.get(label, {})
        active_label_rows.append(
            {
                "column_index": index,
                "label": label,
                "window_count": window_counts[label],
                "class_name": meta.get("class_name", "Unknown"),
                "common_name": meta.get("common_name", ""),
                "scientific_name": meta.get("scientific_name", ""),
            }
        )

    label_rows: list[dict[str, object]] = []
    for window_record in window_records:
        labels = {label for label in str(window_record["labels_raw"]).split(";") if label}
        row: dict[str, object] = {"window_id": window_record["window_id"]}
        for label in active_labels:
            row[label] = 1 if label in labels else 0
        label_rows.append(row)

    return active_labels, active_label_rows, label_rows


def write_feature_outputs(
    config: Step2Config,
    *,
    window_records: list[dict[str, object]],
    feature_rows: list[dict[str, object]],
    label_rows: list[dict[str, object]],
    active_label_rows: list[dict[str, object]],
    window_qc_rows: list[dict[str, object]],
    failure_rows: list[dict[str, object]],
    manifest: dict[str, object],
    feature_qc: dict[str, object],
    runtime_environment: dict[str, object],
) -> dict[str, object]:
    _write_csv(
        config.tables_dir / "window_index.csv",
        [
            "window_id",
            "filename",
            "audio_relpath",
            "start",
            "end",
            "start_sec",
            "end_sec",
            "duration_sec",
            "labels_raw",
            "label_count",
            "class_names",
        ],
        window_records,
    )
    if feature_rows:
        _write_csv(config.tables_dir / "ml_features.csv", list(feature_rows[0].keys()), feature_rows)
    if label_rows:
        _write_csv(config.tables_dir / "label_matrix.csv", list(label_rows[0].keys()), label_rows)
    _write_csv(
        config.tables_dir / "active_labels.csv",
        ["column_index", "label", "window_count", "class_name", "common_name", "scientific_name"],
        active_label_rows,
    )
    if window_qc_rows:
        _write_csv(config.tables_dir / "window_qc.csv", list(window_qc_rows[0].keys()), window_qc_rows)
    _write_csv(config.tables_dir / "feature_failures.csv", ["window_id", "filename", "error_message"], failure_rows)
    _write_json(config.tables_dir / "feature_manifest.json", manifest)
    _write_json(config.tables_dir / "feature_qc.json", feature_qc)
    _write_json(config.tables_dir / "runtime_environment.json", runtime_environment)

    artifact_manifest = {
        "tables": [
            "window_index.csv",
            "ml_features.csv",
            "label_matrix.csv",
            "active_labels.csv",
            "window_qc.csv",
            "feature_failures.csv",
            "feature_manifest.json",
            "feature_qc.json",
            "runtime_environment.json",
        ]
    }
    write_artifact_manifest(config, artifact_manifest)
    return artifact_manifest


def write_artifact_manifest(config: Step2Config, artifact_manifest: dict[str, object]) -> None:
    _write_json(config.artifacts_dir / "artifact_manifest.json", artifact_manifest)
