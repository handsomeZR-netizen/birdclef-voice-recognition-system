from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import soundfile as sf


@dataclass(slots=True)
class AudioBatch:
    waveform: np.ndarray
    sample_rate: int
    segments: np.ndarray


def _to_mono(waveform: np.ndarray) -> np.ndarray:
    waveform = np.asarray(waveform)
    if waveform.ndim == 1:
        return waveform.astype(np.float32, copy=False)
    if waveform.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {waveform.shape}.")
    if waveform.shape[1] <= 4:
        return waveform.mean(axis=1).astype(np.float32, copy=False)
    if waveform.shape[0] <= 4:
        return waveform.mean(axis=0).astype(np.float32, copy=False)
    return waveform.mean(axis=1).astype(np.float32, copy=False)


def _normalize_dtype(waveform: np.ndarray) -> np.ndarray:
    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        return (waveform.astype(np.float32) / scale).clip(-1.0, 1.0)
    return waveform.astype(np.float32, copy=False)


def _read_wave_file(path: str | Path) -> tuple[int, np.ndarray]:
    try:
        waveform, sample_rate = sf.read(str(path), always_2d=False)
        return int(sample_rate), np.asarray(waveform)
    except Exception:
        sample_rate, waveform = wavfile.read(str(path))
        return int(sample_rate), np.asarray(waveform)


def load_audio_for_ui(audio_input: tuple[int, np.ndarray] | str | Path, target_sr: int = 32000) -> tuple[np.ndarray, int]:
    if isinstance(audio_input, (str, Path)):
        sample_rate, waveform = _read_wave_file(audio_input)
    else:
        sample_rate, waveform = audio_input
    waveform = _normalize_dtype(_to_mono(np.asarray(waveform)))
    if sample_rate <= 0:
        raise ValueError("Invalid sample rate from UI input.")
    if sample_rate != target_sr:
        gcd = math.gcd(int(sample_rate), int(target_sr))
        waveform = resample_poly(waveform, target_sr // gcd, sample_rate // gcd).astype(np.float32, copy=False)
        sample_rate = target_sr
    waveform = waveform - float(np.mean(waveform))
    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak > 0.0:
        waveform = waveform / peak
    return waveform.astype(np.float32, copy=False), int(sample_rate)


def segment_audio(
    waveform: np.ndarray,
    sample_rate: int,
    window_seconds: float = 5.0,
) -> np.ndarray:
    expected_length = int(round(sample_rate * window_seconds))
    if expected_length <= 0:
        raise ValueError("Window duration must be positive.")
    if waveform.size == 0:
        waveform = np.zeros(expected_length, dtype=np.float32)
    segment_count = max(1, int(math.ceil(waveform.size / expected_length)))
    padded_length = segment_count * expected_length
    if waveform.size < padded_length:
        waveform = np.pad(waveform, (0, padded_length - waveform.size))
    segments = waveform.reshape(segment_count, expected_length)
    return segments.astype(np.float32, copy=False)


def prepare_audio_batch(
    audio_input: tuple[int, np.ndarray],
    *,
    target_sr: int = 32000,
    window_seconds: float = 5.0,
) -> AudioBatch:
    waveform, sample_rate = load_audio_for_ui(audio_input, target_sr=target_sr)
    segments = segment_audio(waveform, sample_rate, window_seconds=window_seconds)
    return AudioBatch(waveform=waveform, sample_rate=sample_rate, segments=segments)
