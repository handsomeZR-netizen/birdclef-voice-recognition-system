from __future__ import annotations

import ast
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import Step1Config

TRAIN_REQUIRED_COLUMNS = {"primary_label", "secondary_labels", "filename"}
TAXONOMY_REQUIRED_COLUMNS = {"primary_label", "scientific_name", "common_name", "class_name"}
SOUNDSCAPE_REQUIRED_COLUMNS = {"filename", "start", "end", "primary_label"}


@dataclass(slots=True)
class BirdCLEFMetadata:
    train_records: list[dict[str, str]]
    taxonomy_records: list[dict[str, str]]
    soundscape_records: list[dict[str, str]]
    taxonomy_by_label: dict[str, dict[str, str]]


@dataclass(slots=True)
class ValidationReport:
    total_train_records: int
    total_taxonomy_records: int
    total_soundscape_windows: int
    unique_train_labels: int
    unique_taxonomy_labels: int
    unique_soundscape_files: int
    train_audio_dir_file_count: int
    train_soundscape_dir_file_count: int
    missing_train_audio_count: int
    missing_soundscape_file_count: int
    unlabeled_soundscape_file_count: int
    missing_train_label_count: int
    missing_soundscape_label_count: int
    windows_with_multiple_labels: int
    average_labels_per_window: float
    max_labels_per_window: int
    train_records_with_secondary_labels: int
    sample_missing_train_audio: list[str]
    sample_missing_soundscapes: list[str]


def load_csv_records(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        records = [dict(row) for row in reader]
        if reader.fieldnames is None:
            raise ValueError(f"{path.name} does not contain a header row.")
        return records


def validate_columns(records: list[dict[str, str]], required: set[str], file_name: str) -> None:
    if not records:
        raise ValueError(f"{file_name} is empty.")
    missing = sorted(required - set(records[0].keys()))
    if missing:
        raise ValueError(f"{file_name} is missing required columns: {', '.join(missing)}")


def parse_secondary_labels(raw_value: str) -> list[str]:
    value = (raw_value or "").strip()
    if not value or value == "[]":
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def parse_soundscape_labels(raw_value: str) -> list[str]:
    value = (raw_value or "").strip()
    if not value:
        return []
    return [part.strip() for part in value.split(";") if part.strip()]


def taxonomy_lookup(records: Iterable[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {record["primary_label"]: record for record in records if record.get("primary_label")}


def resolve_train_audio_path(data_dir: Path, filename: str) -> Path:
    return data_dir / "train_audio" / Path(filename)


def resolve_soundscape_path(data_dir: Path, filename: str) -> Path:
    return data_dir / "train_soundscapes" / Path(filename)


def load_metadata(config: Step1Config) -> BirdCLEFMetadata:
    train_records = load_csv_records(config.data_dir / "train.csv")
    taxonomy_records = load_csv_records(config.data_dir / "taxonomy.csv")
    soundscape_records = load_csv_records(config.data_dir / "train_soundscapes_labels.csv")

    validate_columns(train_records, TRAIN_REQUIRED_COLUMNS, "train.csv")
    validate_columns(taxonomy_records, TAXONOMY_REQUIRED_COLUMNS, "taxonomy.csv")
    validate_columns(soundscape_records, SOUNDSCAPE_REQUIRED_COLUMNS, "train_soundscapes_labels.csv")

    return BirdCLEFMetadata(
        train_records=train_records,
        taxonomy_records=taxonomy_records,
        soundscape_records=soundscape_records,
        taxonomy_by_label=taxonomy_lookup(taxonomy_records),
    )


def validate_dataset(config: Step1Config, metadata: BirdCLEFMetadata) -> ValidationReport:
    train_dir = config.data_dir / "train_audio"
    soundscape_dir = config.data_dir / "train_soundscapes"

    missing_train_audio: list[str] = []
    missing_soundscapes: list[str] = []

    train_labels = Counter(record["primary_label"] for record in metadata.train_records if record["primary_label"])
    taxonomy_labels = set(metadata.taxonomy_by_label.keys())
    train_records_with_secondary_labels = 0

    for record in metadata.train_records:
        if parse_secondary_labels(record.get("secondary_labels", "")):
            train_records_with_secondary_labels += 1
        file_path = resolve_train_audio_path(config.data_dir, record["filename"])
        if not file_path.exists():
            missing_train_audio.append(record["filename"])

    unique_soundscape_files = sorted({record["filename"] for record in metadata.soundscape_records if record["filename"]})
    soundscape_labels_flat: list[str] = []
    labels_per_window: list[int] = []
    windows_with_multiple_labels = 0
    for record in metadata.soundscape_records:
        labels = parse_soundscape_labels(record.get("primary_label", ""))
        soundscape_labels_flat.extend(labels)
        labels_per_window.append(len(labels))
        if len(labels) > 1:
            windows_with_multiple_labels += 1

    for filename in unique_soundscape_files:
        file_path = resolve_soundscape_path(config.data_dir, filename)
        if not file_path.exists():
            missing_soundscapes.append(filename)

    train_audio_dir_file_count = sum(1 for _ in train_dir.rglob("*.ogg"))
    train_soundscape_dir_file_count = sum(1 for _ in soundscape_dir.glob("*.ogg"))
    unlabeled_soundscape_file_count = max(train_soundscape_dir_file_count - len(unique_soundscape_files), 0)

    missing_train_label_count = sum(1 for label in train_labels if label not in taxonomy_labels)
    missing_soundscape_label_count = sum(1 for label in set(soundscape_labels_flat) if label not in taxonomy_labels)
    average_labels_per_window = sum(labels_per_window) / len(labels_per_window) if labels_per_window else 0.0
    max_labels_per_window = max(labels_per_window) if labels_per_window else 0

    return ValidationReport(
        total_train_records=len(metadata.train_records),
        total_taxonomy_records=len(metadata.taxonomy_records),
        total_soundscape_windows=len(metadata.soundscape_records),
        unique_train_labels=len(train_labels),
        unique_taxonomy_labels=len(taxonomy_labels),
        unique_soundscape_files=len(unique_soundscape_files),
        train_audio_dir_file_count=train_audio_dir_file_count,
        train_soundscape_dir_file_count=train_soundscape_dir_file_count,
        missing_train_audio_count=len(missing_train_audio),
        missing_soundscape_file_count=len(missing_soundscapes),
        unlabeled_soundscape_file_count=unlabeled_soundscape_file_count,
        missing_train_label_count=missing_train_label_count,
        missing_soundscape_label_count=missing_soundscape_label_count,
        windows_with_multiple_labels=windows_with_multiple_labels,
        average_labels_per_window=average_labels_per_window,
        max_labels_per_window=max_labels_per_window,
        train_records_with_secondary_labels=train_records_with_secondary_labels,
        sample_missing_train_audio=missing_train_audio[:10],
        sample_missing_soundscapes=missing_soundscapes[:10],
    )
