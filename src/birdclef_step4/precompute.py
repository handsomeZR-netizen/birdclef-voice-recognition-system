from __future__ import annotations

import csv
import json
from pathlib import Path

import librosa
import numpy as np


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _deduplicate_by_window_id(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        window_id = str(row["window_id"])
        if window_id in seen:
            continue
        seen.add(window_id)
        deduped.append(row)
    return deduped


def _normalise_audio(audio: np.ndarray, expected_length: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size > expected_length:
        audio = audio[:expected_length]
    if audio.size < expected_length:
        audio = np.pad(audio, (0, expected_length - audio.size))
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio / peak
    return audio.astype(np.float32, copy=False)


def _compute_log_mel(
    audio: np.ndarray,
    *,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    f_min: int,
    f_max: int,
    top_db: int,
) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        power=2.0,
        center=True,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=top_db)
    return log_mel.astype(np.float32, copy=False)


def run_precompute(
    *,
    project_root: Path,
    step2_tables_dir: Path,
    metadata_csv_path: Path,
    mel_specs_path: Path,
    label_array_path: Path,
    precompute_qc_path: Path,
    sample_rate: int,
    duration_seconds: float,
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_mels: int,
    f_min: int,
    f_max: int,
    top_db: int,
) -> dict[str, object]:
    project_root = project_root.resolve()
    expected_length = int(round(sample_rate * duration_seconds))

    window_rows = _read_csv_rows(step2_tables_dir / "window_index.csv")
    label_rows = _read_csv_rows(step2_tables_dir / "label_matrix.csv")
    dedup_window_rows = _deduplicate_by_window_id(window_rows)
    dedup_label_rows = _deduplicate_by_window_id(label_rows)

    if not dedup_label_rows:
        raise RuntimeError("Step 2 label_matrix.csv is empty.")

    label_rows_by_window_id = {str(row["window_id"]): row for row in dedup_label_rows}
    label_columns = [column for column in dedup_label_rows[0].keys() if column != "window_id"]

    metadata_rows: list[dict[str, object]] = []
    labels: list[np.ndarray] = []
    spectrograms: list[np.ndarray] = []
    skipped_rows: list[dict[str, object]] = []

    for row in dedup_window_rows:
        window_id = str(row["window_id"])
        if window_id not in label_rows_by_window_id:
            skipped_rows.append({"window_id": window_id, "reason": "missing_label_row"})
            continue

        audio_path = project_root / str(row["audio_relpath"])
        if not audio_path.exists():
            skipped_rows.append({"window_id": window_id, "reason": "audio_missing"})
            continue

        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])
        duration_sec = max(0.0, end_sec - start_sec)

        audio, _ = librosa.load(
            audio_path,
            sr=sample_rate,
            mono=True,
            offset=start_sec,
            duration=duration_sec,
        )
        audio = _normalise_audio(audio, expected_length)
        log_mel = _compute_log_mel(
            audio,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            top_db=top_db,
        )

        spectrograms.append(log_mel)
        label_row = label_rows_by_window_id[window_id]
        labels.append(np.asarray([float(label_row[label]) for label in label_columns], dtype=np.float32))
        metadata_rows.append(
            {
                "window_id": window_id,
                "filename": row["filename"],
                "audio_relpath": row["audio_relpath"],
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": float(row["duration_sec"]),
                "labels_raw": row["labels_raw"],
                "label_count": int(float(row["label_count"])),
                "class_names": row["class_names"],
            }
        )

    if not spectrograms:
        raise RuntimeError("No spectrograms were generated from the Step 2 window index.")

    spectrogram_array = np.stack(spectrograms).astype(np.float32, copy=False)
    label_array = np.stack(labels).astype(np.float32, copy=False)

    metadata_csv_path.parent.mkdir(parents=True, exist_ok=True)
    mel_specs_path.parent.mkdir(parents=True, exist_ok=True)
    label_array_path.parent.mkdir(parents=True, exist_ok=True)
    precompute_qc_path.parent.mkdir(parents=True, exist_ok=True)

    with metadata_csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(metadata_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    np.save(mel_specs_path, spectrogram_array)
    np.save(label_array_path, label_array)

    qc_payload = {
        "sample_count": int(spectrogram_array.shape[0]),
        "label_column_count": int(label_array.shape[1]),
        "log_mel_shape": list(map(int, spectrogram_array.shape[1:])),
        "window_rows_raw": int(len(window_rows)),
        "window_rows_dedup": int(len(dedup_window_rows)),
        "label_rows_raw": int(len(label_rows)),
        "label_rows_dedup": int(len(dedup_label_rows)),
        "skipped_row_count": int(len(skipped_rows)),
        "skipped_rows": skipped_rows[:20],
        "sample_rate": sample_rate,
        "duration_seconds": duration_seconds,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "win_length": win_length,
        "n_mels": n_mels,
        "f_min": f_min,
        "f_max": f_max,
        "top_db": top_db,
        "label_columns": label_columns,
    }
    with precompute_qc_path.open("w", encoding="utf-8") as handle:
        json.dump(qc_payload, handle, indent=2, ensure_ascii=False)

    return qc_payload
