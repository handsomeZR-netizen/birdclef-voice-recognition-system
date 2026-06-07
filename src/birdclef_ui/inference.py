from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchaudio

from birdclef_step4.model import BirdCLEFCNN

from .audio import prepare_audio_batch
from .feature_visuals import (
    compute_feature_arrays,
    feature_summary_table,
    plot_mfcc_delta_stack,
    plot_mfcc_heatmap,
    plot_onset_overlay,
    plot_pitch_curve,
    plot_preemphasis_comparison,
    plot_rms_curve,
    plot_stft_mel_pipeline,
    plot_timbre_rhythm_features,
    speech_pipeline_table,
)
from .labels import load_label_lookup, top_k_table
from .plots import plot_mel_spectrogram, plot_top3_bars, plot_waveform


@dataclass(slots=True)
class ModelBundle:
    model: BirdCLEFCNN
    device: torch.device
    mel_transform: torchaudio.transforms.MelSpectrogram
    db_transform: torchaudio.transforms.AmplitudeToDB
    sample_rate: int
    window_seconds: float
    label_columns: list[str]
    active_labels_df: pd.DataFrame
    checkpoint_path: Path


def load_ui_model(model_path: Path, config_path: Path, label_columns_path: Path, active_labels_path: Path) -> ModelBundle:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    label_lookup = load_label_lookup(label_columns_path, active_labels_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config = {**config, **checkpoint.get("config", {})}
    sample_rate = int(config.get("sample_rate", 32000))
    window_seconds = float(config.get("duration_seconds", 5.0))
    model = BirdCLEFCNN(num_labels=len(label_lookup.label_columns), dropout=float(config.get("dropout", 0.3)))
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=int(config.get("n_fft", 2048)),
        win_length=int(config.get("win_length", 2048)),
        hop_length=int(config.get("hop_length", 512)),
        f_min=float(config.get("f_min", 50)),
        f_max=float(config.get("f_max", 14000)),
        n_mels=int(config.get("n_mels", 128)),
        power=2.0,
        center=True,
    )
    db_transform = torchaudio.transforms.AmplitudeToDB(top_db=float(config.get("top_db", 80)))
    return ModelBundle(
        model=model,
        device=device,
        mel_transform=mel_transform,
        db_transform=db_transform,
        sample_rate=sample_rate,
        window_seconds=window_seconds,
        label_columns=label_lookup.label_columns,
        active_labels_df=label_lookup.active_labels_df,
        checkpoint_path=model_path,
    )


def _segments_to_log_mel(batch: np.ndarray, bundle: ModelBundle) -> np.ndarray:
    waveform_tensor = torch.from_numpy(batch).to(dtype=torch.float32)
    mel = bundle.mel_transform(waveform_tensor)
    log_mel = bundle.db_transform(mel)
    return log_mel.cpu().numpy().astype(np.float32, copy=False)


def predict_audio_input(audio_input: tuple[int, np.ndarray] | str | Path, model_bundle: ModelBundle) -> dict[str, object]:
    plt.close("all")
    audio_batch = prepare_audio_batch(
        audio_input,
        target_sr=model_bundle.sample_rate,
        window_seconds=model_bundle.window_seconds,
    )
    log_mel = _segments_to_log_mel(audio_batch.segments, model_bundle)
    normalized = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0).astype(np.float32, copy=False)
    input_tensor = torch.from_numpy(normalized[:, None, :, :]).to(model_bundle.device)

    with torch.no_grad():
        logits = model_bundle.model(input_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    aggregated = probabilities.max(axis=0)
    top3_df = top_k_table(
        aggregated.tolist(),
        model_bundle.label_columns,
        model_bundle.active_labels_df,
        k=3,
    )

    feature_arrays = compute_feature_arrays(audio_batch.waveform, audio_batch.sample_rate)
    return {
        "audio": (audio_batch.sample_rate, audio_batch.waveform),
        "top3_df": top3_df,
        "waveform_fig": plot_waveform(audio_batch.waveform, audio_batch.sample_rate),
        "mel_fig": plot_mel_spectrogram(log_mel[0]),
        "bar_fig": plot_top3_bars(top3_df),
        "mfcc_fig": plot_mfcc_heatmap(feature_arrays),
        "pitch_fig": plot_pitch_curve(feature_arrays),
        "rms_fig": plot_rms_curve(feature_arrays),
        "onset_fig": plot_onset_overlay(feature_arrays),
        "feature_summary": feature_summary_table(feature_arrays),
        "preemphasis_fig": plot_preemphasis_comparison(feature_arrays),
        "stft_mel_pipeline_fig": plot_stft_mel_pipeline(feature_arrays),
        "mfcc_delta_fig": plot_mfcc_delta_stack(feature_arrays),
        "timbre_rhythm_fig": plot_timbre_rhythm_features(feature_arrays),
        "speech_pipeline_summary": speech_pipeline_table(feature_arrays),
        "feature_arrays": feature_arrays,
        "window_count": int(log_mel.shape[0]),
        "sample_rate": int(audio_batch.sample_rate),
        "duration_seconds": round(float(audio_batch.waveform.shape[0]) / float(audio_batch.sample_rate), 3),
        "model_path": str(model_bundle.checkpoint_path),
    }
