from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .config import Step1Config
from .metadata import (
    BirdCLEFMetadata,
    ValidationReport,
    parse_secondary_labels,
    parse_soundscape_labels,
    resolve_soundscape_path,
    resolve_train_audio_path,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _display_label(label: str, taxonomy_by_label: dict[str, dict[str, str]]) -> str:
    meta = taxonomy_by_label.get(label)
    if not meta:
        return label
    common_name = (meta.get("common_name") or "").strip()
    scientific_name = (meta.get("scientific_name") or "").strip()
    if common_name and scientific_name and common_name != scientific_name:
        return f"{common_name} ({label})"
    if common_name:
        return f"{common_name} ({label})"
    return label


def _counter_to_rows(
    counter: Counter[str],
    taxonomy_by_label: dict[str, dict[str, str]],
    limit: int | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, count in counter.most_common(limit):
        meta = taxonomy_by_label.get(label, {})
        rows.append(
            {
                "label": label,
                "count": count,
                "class_name": meta.get("class_name", "Unknown"),
                "common_name": meta.get("common_name", ""),
                "scientific_name": meta.get("scientific_name", ""),
            }
        )
    return rows


def _simple_bar_plot(
    labels: list[str],
    values: list[int],
    title: str,
    xlabel: str,
    output_path: Path,
    height: float = 7.5,
) -> None:
    fig, ax = plt.subplots(figsize=(12, height))
    positions = np.arange(len(labels))
    ax.bar(positions, values, color="#2a6f97")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _labels_per_window_plot(labels_per_window: list[int], output_path: Path) -> list[dict[str, object]]:
    counter = Counter(labels_per_window)
    x_values = sorted(counter.keys())
    y_values = [counter[value] for value in x_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x_values, y_values, color="#f4a261")
    ax.set_title("Labels Per 5s Soundscape Window")
    ax.set_xlabel("Labels in window")
    ax.set_ylabel("Window count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return [{"labels_per_window": value, "window_count": counter[value]} for value in x_values]


def _sample_audio_rows(
    metadata: BirdCLEFMetadata,
    config: Step1Config,
) -> list[dict[str, str]]:
    rng = random.Random(config.random_seed)
    train_candidates = [
        record
        for record in metadata.train_records
        if resolve_train_audio_path(config.data_dir, record["filename"]).exists()
    ]
    soundscape_candidates = sorted(
        {
            record["filename"]
            for record in metadata.soundscape_records
            if resolve_soundscape_path(config.data_dir, record["filename"]).exists()
        }
    )

    chosen_rows: list[dict[str, str]] = []
    train_sample_count = min(max(config.sample_plot_count - 1, 1), len(train_candidates))
    soundscape_sample_count = min(max(config.sample_plot_count - train_sample_count, 1), len(soundscape_candidates))

    for record in rng.sample(train_candidates, k=train_sample_count):
        chosen_rows.append(
            {
                "source": "train_audio",
                "filename": record["filename"],
                "label_summary": record["primary_label"],
            }
        )

    for filename in rng.sample(soundscape_candidates, k=soundscape_sample_count):
        matching_windows = [row for row in metadata.soundscape_records if row["filename"] == filename][:2]
        label_summary = " | ".join(f"{row['start']}-{row['end']}: {row['primary_label']}" for row in matching_windows)
        chosen_rows.append(
            {
                "source": "train_soundscapes",
                "filename": filename,
                "label_summary": label_summary,
            }
        )

    return chosen_rows[: config.sample_plot_count]


def _plot_sample_audio_overview(
    rows: list[dict[str, str]],
    config: Step1Config,
    output_path: Path,
) -> list[dict[str, object]]:
    sample_rows: list[dict[str, object]] = []
    if not rows:
        return sample_rows

    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 4.8 * len(rows)))
    if len(rows) == 1:
        axes = np.array([axes])

    for index, row in enumerate(rows):
        if row["source"] == "train_audio":
            audio_path = resolve_train_audio_path(config.data_dir, row["filename"])
        else:
            audio_path = resolve_soundscape_path(config.data_dir, row["filename"])

        audio, sample_rate = librosa.load(
            audio_path,
            sr=config.audio_sample_rate,
            mono=True,
            duration=config.sample_duration_seconds,
        )
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=config.mel_bins,
            hop_length=config.mel_hop_length,
            n_fft=config.mel_n_fft,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        duration_seconds = len(audio) / sample_rate if sample_rate else 0.0
        time_axis = np.linspace(0.0, duration_seconds, num=len(audio))

        waveform_ax = axes[index, 0]
        waveform_ax.plot(time_axis, audio, linewidth=0.8, color="#264653")
        waveform_ax.set_title(f"Waveform: {row['source']} | {Path(row['filename']).name}")
        waveform_ax.set_xlabel("Time (s)")
        waveform_ax.set_ylabel("Amplitude")

        mel_ax = axes[index, 1]
        image = mel_ax.imshow(
            mel_db,
            aspect="auto",
            origin="lower",
            cmap="magma",
            extent=[0.0, duration_seconds, 0, config.mel_bins],
        )
        mel_ax.set_title(f"Log-Mel: {row['label_summary'][:90]}")
        mel_ax.set_xlabel("Time (s)")
        mel_ax.set_ylabel("Mel bin")
        fig.colorbar(image, ax=mel_ax, format="%+2.0f dB")

        sample_rows.append(
            {
                "source": row["source"],
                "filename": row["filename"],
                "label_summary": row["label_summary"],
                "sample_rate": sample_rate,
                "duration_seconds_loaded": round(duration_seconds, 3),
            }
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return sample_rows


def run_basic_eda(
    config: Step1Config,
    metadata: BirdCLEFMetadata,
    validation: ValidationReport,
) -> dict[str, object]:
    train_label_counts = Counter(record["primary_label"] for record in metadata.train_records if record["primary_label"])
    soundscape_label_counts = Counter()
    labels_per_window: list[int] = []
    sample_windows: list[dict[str, object]] = []
    class_counts = Counter()
    secondary_label_lengths: list[int] = []

    for record in metadata.train_records:
        label = record["primary_label"]
        class_name = metadata.taxonomy_by_label.get(label, {}).get("class_name", "Unknown")
        class_counts[class_name] += 1
        secondary_labels = parse_secondary_labels(record.get("secondary_labels", ""))
        secondary_label_lengths.append(len(secondary_labels))

    for record in metadata.soundscape_records:
        labels = parse_soundscape_labels(record.get("primary_label", ""))
        for label in labels:
            soundscape_label_counts[label] += 1
        labels_per_window.append(len(labels))
        if len(sample_windows) < 12:
            sample_windows.append(
                {
                    "filename": record["filename"],
                    "start": record["start"],
                    "end": record["end"],
                    "label_count": len(labels),
                    "labels": ";".join(labels),
                }
            )

    class_distribution_rows = [{"class_name": key, "count": value} for key, value in class_counts.most_common()]
    top_train_rows = _counter_to_rows(train_label_counts, metadata.taxonomy_by_label, config.top_n_labels)
    top_soundscape_rows = _counter_to_rows(soundscape_label_counts, metadata.taxonomy_by_label, config.top_n_labels)
    labels_per_window_rows = _labels_per_window_plot(labels_per_window, config.figures_dir / "labels_per_window.png")

    summary_metrics = {
        "train_record_count": validation.total_train_records,
        "taxonomy_label_count": validation.total_taxonomy_records,
        "soundscape_window_count": validation.total_soundscape_windows,
        "unique_train_labels": validation.unique_train_labels,
        "unique_soundscape_files": validation.unique_soundscape_files,
        "train_audio_dir_file_count": validation.train_audio_dir_file_count,
        "train_soundscape_dir_file_count": validation.train_soundscape_dir_file_count,
        "missing_train_audio_count": validation.missing_train_audio_count,
        "missing_soundscape_file_count": validation.missing_soundscape_file_count,
        "unlabeled_soundscape_file_count": validation.unlabeled_soundscape_file_count,
        "missing_train_labels_in_taxonomy": validation.missing_train_label_count,
        "missing_soundscape_labels_in_taxonomy": validation.missing_soundscape_label_count,
        "windows_with_multiple_labels": validation.windows_with_multiple_labels,
        "average_labels_per_window": round(validation.average_labels_per_window, 3),
        "max_labels_per_window": validation.max_labels_per_window,
        "train_records_with_secondary_labels": validation.train_records_with_secondary_labels,
        "train_records_with_secondary_labels_ratio": round(
            validation.train_records_with_secondary_labels / validation.total_train_records,
            4,
        ),
        "mean_secondary_labels_per_record": round(sum(secondary_label_lengths) / len(secondary_label_lengths), 3),
    }

    _write_json(config.tables_dir / "validation_report.json", asdict(validation))
    _write_csv(
        config.tables_dir / "summary_metrics.csv",
        ["metric", "value"],
        [{"metric": key, "value": value} for key, value in summary_metrics.items()],
    )
    _write_json(config.tables_dir / "summary_metrics.json", summary_metrics)
    _write_csv(config.tables_dir / "train_class_distribution.csv", ["class_name", "count"], class_distribution_rows)
    _write_csv(
        config.tables_dir / "top_train_labels.csv",
        ["label", "count", "class_name", "common_name", "scientific_name"],
        top_train_rows,
    )
    _write_csv(
        config.tables_dir / "top_soundscape_labels.csv",
        ["label", "count", "class_name", "common_name", "scientific_name"],
        top_soundscape_rows,
    )
    _write_csv(
        config.tables_dir / "labels_per_window_distribution.csv",
        ["labels_per_window", "window_count"],
        labels_per_window_rows,
    )
    _write_csv(
        config.tables_dir / "sample_soundscape_windows.csv",
        ["filename", "start", "end", "label_count", "labels"],
        sample_windows,
    )

    class_labels = [row["class_name"] for row in class_distribution_rows]
    class_values = [int(row["count"]) for row in class_distribution_rows]
    _simple_bar_plot(
        class_labels,
        class_values,
        "Train Record Distribution by Class",
        "Class",
        config.figures_dir / "train_class_distribution.png",
        height=6.5,
    )

    train_plot_labels = [_display_label(row["label"], metadata.taxonomy_by_label) for row in top_train_rows]
    train_plot_values = [int(row["count"]) for row in top_train_rows]
    _simple_bar_plot(
        train_plot_labels,
        train_plot_values,
        f"Top {len(top_train_rows)} Train Labels",
        "Primary label",
        config.figures_dir / "top_train_labels.png",
        height=8.0,
    )

    soundscape_plot_labels = [_display_label(row["label"], metadata.taxonomy_by_label) for row in top_soundscape_rows]
    soundscape_plot_values = [int(row["count"]) for row in top_soundscape_rows]
    _simple_bar_plot(
        soundscape_plot_labels,
        soundscape_plot_values,
        f"Top {len(top_soundscape_rows)} Soundscape Labels",
        "Window label",
        config.figures_dir / "top_soundscape_labels.png",
        height=8.0,
    )

    sampled_audio_rows = _sample_audio_rows(metadata, config)
    sample_audio_table = _plot_sample_audio_overview(
        sampled_audio_rows,
        config,
        config.figures_dir / "sample_audio_overview.png",
    )
    _write_csv(
        config.tables_dir / "sample_audio_records.csv",
        ["source", "filename", "label_summary", "sample_rate", "duration_seconds_loaded"],
        sample_audio_table,
    )

    artifact_manifest = {
        "tables": [
            "validation_report.json",
            "summary_metrics.csv",
            "summary_metrics.json",
            "train_class_distribution.csv",
            "top_train_labels.csv",
            "top_soundscape_labels.csv",
            "labels_per_window_distribution.csv",
            "sample_soundscape_windows.csv",
            "sample_audio_records.csv",
        ],
        "figures": [
            "train_class_distribution.png",
            "top_train_labels.png",
            "top_soundscape_labels.png",
            "labels_per_window.png",
            "sample_audio_overview.png",
        ],
    }
    _write_json(config.artifacts_dir / "artifact_manifest.json", artifact_manifest)

    return {
        "summary_metrics": summary_metrics,
        "artifact_manifest": artifact_manifest,
        "top_train_rows": top_train_rows,
        "top_soundscape_rows": top_soundscape_rows,
    }
