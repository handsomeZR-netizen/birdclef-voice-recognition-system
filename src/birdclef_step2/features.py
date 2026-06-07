from __future__ import annotations

import warnings

import librosa
import numpy as np
from scipy.signal import find_peaks

from .config import Step2Config


def feature_column_schema(config: Step2Config) -> list[str]:
    columns = ["duration_sec", "sample_rate"]
    for index in range(1, config.n_mfcc + 1):
        columns.extend(
            [
                f"mfcc_{index:02d}_mean",
                f"mfcc_{index:02d}_std",
                f"delta_mfcc_{index:02d}_mean",
                f"delta_mfcc_{index:02d}_std",
                f"delta2_mfcc_{index:02d}_mean",
                f"delta2_mfcc_{index:02d}_std",
            ]
        )
    columns.extend(["f0_mean", "f0_std", "f0_min", "f0_max", "voiced_ratio"])
    columns.extend(["rms_mean", "rms_std", "rms_max", "dynamic_range"])
    columns.extend(
        [
            "spectral_centroid_mean",
            "spectral_centroid_std",
            "spectral_bandwidth_mean",
            "spectral_bandwidth_std",
            "spectral_rolloff_mean",
            "spectral_rolloff_std",
            "spectral_flatness_mean",
            "spectral_flatness_std",
        ]
    )
    for index in range(1, config.spectral_contrast_bands + 1):
        columns.extend([f"spectral_contrast_{index:02d}_mean", f"spectral_contrast_{index:02d}_std"])
    columns.extend(["zero_crossing_rate_mean", "zero_crossing_rate_std"])
    columns.extend(
        [
            "onset_count",
            "onset_rate",
            "onset_strength_mean",
            "onset_strength_std",
            "peak_count",
            "peak_rate",
        ]
    )
    return columns


def _finite_1d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    finite = _finite_1d(values)
    if finite.size == 0:
        return 0.0, 0.0
    return float(np.mean(finite)), float(np.std(finite))


def _min_max(values: np.ndarray) -> tuple[float, float]:
    finite = _finite_1d(values)
    if finite.size == 0:
        return 0.0, 0.0
    return float(np.min(finite)), float(np.max(finite))


def _sequence_features(prefix: str, values: np.ndarray) -> dict[str, float]:
    mean_value, std_value = _mean_std(values)
    return {f"{prefix}_mean": mean_value, f"{prefix}_std": std_value}


def _matrix_features(prefix: str, values: np.ndarray) -> dict[str, float]:
    features: dict[str, float] = {}
    for index, row in enumerate(np.asarray(values), start=1):
        mean_value, std_value = _mean_std(row)
        features[f"{prefix}_{index:02d}_mean"] = mean_value
        features[f"{prefix}_{index:02d}_std"] = std_value
    return features


def _extract_pitch(
    audio: np.ndarray,
    config: Step2Config,
    sample_rate: int,
    frame_rms: np.ndarray,
) -> dict[str, float]:
    fmax = min(config.pitch_fmax, sample_rate / 2 - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0 = librosa.yin(
            audio,
            fmin=config.pitch_fmin,
            fmax=fmax,
            sr=sample_rate,
            frame_length=config.n_fft,
            hop_length=config.hop_length,
        )
    finite_f0 = _finite_1d(f0)
    f0_mean, f0_std = _mean_std(finite_f0)
    f0_min, f0_max = _min_max(finite_f0)
    finite_rms = np.asarray(frame_rms, dtype=np.float64).reshape(-1)
    if finite_rms.size and np.max(finite_rms) > 0:
        voiced_threshold = max(np.max(finite_rms) * 0.1, 1e-6)
        voiced_ratio = float(np.mean(finite_rms > voiced_threshold))
    else:
        voiced_ratio = 0.0
    return {
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_min": f0_min,
        "f0_max": f0_max,
        "voiced_ratio": voiced_ratio,
    }


def extract_window_features(
    audio: np.ndarray,
    sample_rate: int,
    label_count: int,
    config: Step2Config,
) -> dict[str, float]:
    features: dict[str, float] = {
        "duration_sec": float(len(audio) / sample_rate) if sample_rate else 0.0,
        "sample_rate": float(sample_rate),
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=config.n_mfcc,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
        )
        delta_mfcc = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        rms = librosa.feature.rms(y=audio, frame_length=config.n_fft, hop_length=config.hop_length)[0]
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate, n_fft=config.n_fft, hop_length=config.hop_length)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate, n_fft=config.n_fft, hop_length=config.hop_length)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, n_fft=config.n_fft, hop_length=config.hop_length)[0]
        spectral_flatness = librosa.feature.spectral_flatness(y=audio, n_fft=config.n_fft, hop_length=config.hop_length)[0]
        spectral_contrast = librosa.feature.spectral_contrast(
            y=audio,
            sr=sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            n_bands=config.spectral_contrast_bands - 1,
        )
        zero_crossing_rate = librosa.feature.zero_crossing_rate(audio, frame_length=config.n_fft, hop_length=config.hop_length)[0]
        onset_strength = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=config.hop_length)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_strength,
            sr=sample_rate,
            hop_length=config.hop_length,
            units="frames",
        )

    rms_mean, rms_std = _mean_std(rms)
    rms_max = float(np.max(_finite_1d(rms))) if _finite_1d(rms).size else 0.0
    rms_db = librosa.amplitude_to_db(np.maximum(np.asarray(rms, dtype=np.float64), np.finfo(np.float32).eps), ref=1.0)
    dynamic_range = float(np.max(rms_db) - np.min(rms_db)) if rms_db.size else 0.0
    features.update(_matrix_features("mfcc", mfcc))
    features.update(_matrix_features("delta_mfcc", delta_mfcc))
    features.update(_matrix_features("delta2_mfcc", delta2_mfcc))
    features.update(_extract_pitch(audio, config, sample_rate, rms))
    features.update(
        {
            "rms_mean": rms_mean,
            "rms_std": rms_std,
            "rms_max": rms_max,
            "dynamic_range": dynamic_range,
        }
    )

    features.update(_sequence_features("spectral_centroid", spectral_centroid))
    features.update(_sequence_features("spectral_bandwidth", spectral_bandwidth))
    features.update(_sequence_features("spectral_rolloff", spectral_rolloff))
    features.update(_sequence_features("spectral_flatness", spectral_flatness))
    features.update(_matrix_features("spectral_contrast", spectral_contrast))
    features.update(_sequence_features("zero_crossing_rate", zero_crossing_rate))

    onset_count = int(np.asarray(onset_frames).size)
    duration_sec = max(features["duration_sec"], 1e-6)
    onset_rate = onset_count / duration_sec
    onset_strength_mean, onset_strength_std = _mean_std(onset_strength)
    normalized_onset = np.asarray(onset_strength, dtype=np.float64)
    if normalized_onset.size and np.max(normalized_onset) > 0:
        normalized_onset = normalized_onset / np.max(normalized_onset)
        peaks, _ = find_peaks(normalized_onset, prominence=config.peak_prominence)
    else:
        peaks = np.array([], dtype=int)
    peak_count = int(peaks.size)
    peak_rate = peak_count / duration_sec
    features.update(
        {
            "onset_count": float(onset_count),
            "onset_rate": float(onset_rate),
            "onset_strength_mean": onset_strength_mean,
            "onset_strength_std": onset_strength_std,
            "peak_count": float(peak_count),
            "peak_rate": float(peak_rate),
        }
    )

    return features


def sanitize_feature_row(
    feature_row: dict[str, float],
    schema: list[str],
) -> tuple[dict[str, float], bool]:
    sanitized: dict[str, float] = {}
    had_non_finite = False
    for column in schema:
        value = float(feature_row.get(column, 0.0))
        if not np.isfinite(value):
            value = 0.0
            had_non_finite = True
        sanitized[column] = value
    return sanitized, had_non_finite


def zero_feature_row(schema: list[str]) -> dict[str, float]:
    return {column: 0.0 for column in schema}


def feature_manifest(
    config: Step2Config,
    feature_columns: list[str],
    active_label_count: int,
) -> dict[str, object]:
    return {
        "window_duration_seconds": config.window_duration_seconds,
        "audio_sample_rate": config.audio_sample_rate,
        "n_fft": config.n_fft,
        "hop_length": config.hop_length,
        "n_mfcc": config.n_mfcc,
        "pitch_fmin": config.pitch_fmin,
        "pitch_fmax": config.pitch_fmax,
        "feature_column_count": len(feature_columns),
        "feature_columns": feature_columns,
        "feature_families": {
            "base": 2,
            "mfcc_family": config.n_mfcc * 6,
            "pitch_family": 5,
            "volume_family": 4,
            "timbre_family": 8 + config.spectral_contrast_bands * 2 + 2,
            "rate_family": 6,
        },
        "active_label_count": active_label_count,
        "notes": [
            "Stage 2 keeps the project centered on speech-style acoustic features.",
            "Standardization is intentionally deferred to the training stage to avoid leakage.",
            "No label-derived feature is included in ml_features.csv; label_count remains only in window_index.csv for dataset analysis.",
            "Soundscape 5-second windows are the default supervised unit.",
            "GPU has been confirmed locally but is intentionally reserved for downstream deep learning stages rather than handcrafted feature extraction.",
        ],
    }
