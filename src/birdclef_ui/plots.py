from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_waveform(waveform: np.ndarray, sample_rate: int):
    times = np.arange(waveform.shape[0], dtype=np.float32) / float(sample_rate)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(times, waveform, color="#264653", linewidth=0.8)
    ax.set_title("音频波形")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("振幅")
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(log_mel: np.ndarray):
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(log_mel, origin="lower", aspect="auto", cmap="magma")
    ax.set_title("对数梅尔频谱图")
    ax.set_xlabel("时间帧")
    ax.set_ylabel("梅尔频带")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="dB")
    fig.tight_layout()
    return fig


def plot_top3_bars(top3_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = top3_df["common_name"].where(top3_df["common_name"] != "", top3_df["label"])
    ax.bar(labels, top3_df["probability"], color="#f4a261")
    ax.set_title("识别结果 Top-3")
    ax.set_ylabel("模型分数")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig
