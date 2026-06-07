from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from .config import Step2Config


@dataclass(slots=True)
class WindowAudioRecord:
    audio: np.ndarray
    sample_rate: int
    raw_duration_loaded: float
    raw_peak: float
    raw_rms: float
    is_short_audio: bool
    is_near_silent: bool


def load_window_audio(window_record: dict[str, object], config: Step2Config) -> WindowAudioRecord:
    audio_path = config.project_root / str(window_record["audio_relpath"])
    audio, sample_rate = librosa.load(
        Path(audio_path),
        sr=config.audio_sample_rate,
        mono=True,
        offset=float(window_record["start_sec"]),
        duration=config.window_duration_seconds,
    )
    audio = np.asarray(audio, dtype=np.float32)
    raw_duration_loaded = float(audio.shape[0] / sample_rate) if sample_rate else 0.0
    raw_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    raw_rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    is_short_audio = raw_duration_loaded + 1e-6 < config.window_duration_seconds
    is_near_silent = raw_peak < 1e-4 or raw_rms < config.near_silent_rms_threshold

    if audio.size:
        audio = audio - float(np.mean(audio))
        peak_after_center = float(np.max(np.abs(audio)))
        if peak_after_center > 0.0:
            audio = audio / peak_after_center

    target_length = int(round(config.window_duration_seconds * config.audio_sample_rate))
    if audio.shape[0] < target_length:
        audio = np.pad(audio, (0, target_length - audio.shape[0]), mode="constant")
    elif audio.shape[0] > target_length:
        audio = audio[:target_length]

    return WindowAudioRecord(
        audio=np.asarray(audio, dtype=np.float32),
        sample_rate=sample_rate,
        raw_duration_loaded=round(raw_duration_loaded, 6),
        raw_peak=raw_peak,
        raw_rms=raw_rms,
        is_short_audio=is_short_audio,
        is_near_silent=is_near_silent,
    )
