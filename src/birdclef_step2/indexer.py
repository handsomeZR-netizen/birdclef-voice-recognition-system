from __future__ import annotations

from pathlib import Path

from birdclef_step1.metadata import load_csv_records, parse_soundscape_labels, taxonomy_lookup

from .config import Step2Config


def time_text_to_seconds(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid time value: {value}")
    hours, minutes, seconds = parts
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def build_window_id(filename: str, start_sec: float, end_sec: float) -> str:
    stem = Path(filename).stem
    return f"{stem}__start_{int(round(start_sec)):03d}__end_{int(round(end_sec)):03d}"


def build_window_index(config: Step2Config) -> tuple[list[dict[str, object]], dict[str, dict[str, str]]]:
    soundscape_records = load_csv_records(config.data_dir / "train_soundscapes_labels.csv")
    taxonomy_records = load_csv_records(config.data_dir / "taxonomy.csv")
    taxonomy_by_label = taxonomy_lookup(taxonomy_records)

    window_records: list[dict[str, object]] = []
    for record in soundscape_records:
        filename = record["filename"]
        labels = parse_soundscape_labels(record.get("primary_label", ""))
        unique_labels = sorted(set(labels))
        class_names = sorted(
            {
                taxonomy_by_label.get(label, {}).get("class_name", "Unknown")
                for label in unique_labels
                if label
            }
        )
        start_sec = time_text_to_seconds(record["start"])
        end_sec = time_text_to_seconds(record["end"])
        duration_sec = end_sec - start_sec
        window_records.append(
            {
                "window_id": build_window_id(filename, start_sec, end_sec),
                "filename": filename,
                "audio_relpath": f"{config.data_dir.name}/train_soundscapes/{filename}",
                "start": record["start"],
                "end": record["end"],
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "duration_sec": round(duration_sec, 3),
                "labels_raw": ";".join(unique_labels),
                "label_count": len(unique_labels),
                "class_names": ";".join(class_names),
            }
        )

    return window_records, taxonomy_by_label
