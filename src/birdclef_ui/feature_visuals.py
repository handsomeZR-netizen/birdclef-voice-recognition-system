from __future__ import annotations

import warnings

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


SPEECH_FEATURE_PARAMS = {
    "n_fft": 2048,
    "hop_length": 512,
    "n_mfcc": 20,
    "n_mels": 128,
    "pitch_fmin": 65.0,
    "pitch_fmax": 4000.0,
    "pre_emphasis": 0.97,
    "analysis_max_seconds": 15.0,
}


def _analysis_slice(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    max_samples = int(round(sample_rate * SPEECH_FEATURE_PARAMS["analysis_max_seconds"]))
    if max_samples > 0 and audio.size > max_samples:
        return audio[:max_samples]
    return audio


def _pre_emphasize(audio: np.ndarray) -> np.ndarray:
    if audio.size <= 1:
        return audio.copy()
    coeff = float(SPEECH_FEATURE_PARAMS["pre_emphasis"])
    emphasized = np.empty_like(audio, dtype=np.float32)
    emphasized[0] = audio[0]
    emphasized[1:] = audio[1:] - coeff * audio[:-1]
    return emphasized


def _normalize_curve(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    min_value = float(np.min(finite))
    max_value = float(np.max(finite))
    if max_value <= min_value:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - min_value) / (max_value - min_value)).astype(np.float32, copy=False)


def compute_feature_arrays(audio: np.ndarray, sample_rate: int) -> dict[str, object]:
    """Compute the five speech-feature families on a 1-D mono waveform."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        audio = np.zeros(int(sample_rate), dtype=np.float32)
    audio = _analysis_slice(audio, sample_rate)
    emphasized = _pre_emphasize(audio)
    n_fft = SPEECH_FEATURE_PARAMS["n_fft"]
    hop_length = SPEECH_FEATURE_PARAMS["hop_length"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stft = librosa.stft(
            emphasized,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window="hann",
            center=True,
        )
        stft_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        mel_power = librosa.feature.melspectrogram(
            y=emphasized,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=SPEECH_FEATURE_PARAMS["n_mels"],
            power=2.0,
        )
        log_mel_db = librosa.power_to_db(mel_power, ref=np.max)
        mfcc = librosa.feature.mfcc(
            S=log_mel_db,
            sr=sample_rate,
            n_mfcc=SPEECH_FEATURE_PARAMS["n_mfcc"],
        )
        mfcc_delta = librosa.feature.delta(mfcc, order=1)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        f0 = librosa.yin(
            audio,
            fmin=SPEECH_FEATURE_PARAMS["pitch_fmin"],
            fmax=min(SPEECH_FEATURE_PARAMS["pitch_fmax"], sample_rate / 2 - 1),
            sr=sample_rate,
            frame_length=n_fft,
            hop_length=hop_length,
        )
        rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
        onset_strength = librosa.onset.onset_strength(y=audio, sr=sample_rate, hop_length=hop_length)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_strength,
            sr=sample_rate,
            hop_length=hop_length,
            units="frames",
        )
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop_length)[0]
        mel_basis = librosa.filters.mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=SPEECH_FEATURE_PARAMS["n_mels"],
            fmin=0.0,
            fmax=sample_rate / 2,
        )

    rms_times = librosa.frames_to_time(np.arange(rms.size), sr=sample_rate, hop_length=hop_length)
    f0_times = librosa.frames_to_time(np.arange(f0.size), sr=sample_rate, hop_length=hop_length)
    onset_times = librosa.frames_to_time(np.asarray(onset_frames), sr=sample_rate, hop_length=hop_length)
    onset_strength_times = librosa.frames_to_time(
        np.arange(onset_strength.size), sr=sample_rate, hop_length=hop_length
    )
    spectral_times = librosa.frames_to_time(np.arange(spectral_centroid.size), sr=sample_rate, hop_length=hop_length)

    return {
        "audio": audio.astype(np.float32, copy=False),
        "pre_emphasized": emphasized.astype(np.float32, copy=False),
        "analysis_duration": float(audio.size) / float(sample_rate),
        "stft_db": stft_db.astype(np.float32, copy=False),
        "log_mel_db": log_mel_db.astype(np.float32, copy=False),
        "mel_basis": mel_basis.astype(np.float32, copy=False),
        "mfcc": mfcc.astype(np.float32, copy=False),
        "mfcc_delta": mfcc_delta.astype(np.float32, copy=False),
        "mfcc_delta2": mfcc_delta2.astype(np.float32, copy=False),
        "f0": np.asarray(f0, dtype=np.float32),
        "rms": np.asarray(rms, dtype=np.float32),
        "onset_strength": np.asarray(onset_strength, dtype=np.float32),
        "onset_frames": np.asarray(onset_frames, dtype=np.int64),
        "spectral_centroid": np.asarray(spectral_centroid, dtype=np.float32),
        "spectral_bandwidth": np.asarray(spectral_bandwidth, dtype=np.float32),
        "spectral_rolloff": np.asarray(spectral_rolloff, dtype=np.float32),
        "zero_crossing_rate": np.asarray(zcr, dtype=np.float32),
        "rms_times": rms_times.astype(np.float32, copy=False),
        "f0_times": f0_times.astype(np.float32, copy=False),
        "onset_times": onset_times.astype(np.float32, copy=False),
        "onset_strength_times": onset_strength_times.astype(np.float32, copy=False),
        "spectral_times": spectral_times.astype(np.float32, copy=False),
        "sample_rate": int(sample_rate),
    }


def plot_preemphasis_comparison(arrays: dict[str, object]):
    audio = np.asarray(arrays["audio"])
    emphasized = np.asarray(arrays["pre_emphasized"])
    sample_rate = int(arrays["sample_rate"])
    display_samples = min(audio.size, int(round(sample_rate * 1.5)))
    times = np.arange(display_samples, dtype=np.float32) / float(sample_rate)

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(times, audio[:display_samples], color="#264653", linewidth=0.8)
    axes[0].set_title("原始波形")
    axes[0].set_ylabel("振幅")
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[1].plot(times, emphasized[:display_samples], color="#e76f51", linewidth=0.8)
    axes[1].set_title("预加重：y[n] - 0.97 y[n-1]")
    axes[1].set_xlabel("时间（秒）")
    axes[1].set_ylabel("振幅")
    axes[1].grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


def plot_stft_mel_pipeline(arrays: dict[str, object]):
    stft_db = np.asarray(arrays["stft_db"])
    mel_basis = np.asarray(arrays["mel_basis"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    image = axes[0].imshow(stft_db, origin="lower", aspect="auto", cmap="magma")
    axes[0].set_title("短时傅里叶变换幅度谱（dB）")
    axes[0].set_xlabel("时间帧")
    axes[0].set_ylabel("频率 bin")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    mel_image = axes[1].imshow(mel_basis, origin="lower", aspect="auto", cmap="viridis")
    axes[1].set_title("梅尔滤波器组")
    axes[1].set_xlabel("FFT 频率 bin")
    axes[1].set_ylabel("梅尔频带")
    fig.colorbar(mel_image, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_mfcc_delta_stack(arrays: dict[str, object]):
    matrices = [
        ("MFCC 倒谱系数", np.asarray(arrays["mfcc"])),
        ("一阶差分 Delta MFCC", np.asarray(arrays["mfcc_delta"])),
        ("二阶差分 Delta-Delta MFCC", np.asarray(arrays["mfcc_delta2"])),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (title, matrix) in zip(axes, matrices):
        image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="coolwarm")
        ax.set_title(title)
        ax.set_ylabel("系数")
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    axes[-1].set_xlabel("时间帧")
    fig.tight_layout()
    return fig


def plot_timbre_rhythm_features(arrays: dict[str, object]):
    times = np.asarray(arrays["spectral_times"])
    onset_times = np.asarray(arrays["onset_strength_times"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)

    axes[0].plot(times, _normalize_curve(np.asarray(arrays["spectral_centroid"])), label="谱质心", color="#264653")
    axes[0].plot(times, _normalize_curve(np.asarray(arrays["spectral_bandwidth"])), label="谱带宽", color="#2a9d8f")
    axes[0].plot(times, _normalize_curve(np.asarray(arrays["spectral_rolloff"])), label="谱滚降", color="#e76f51")
    axes[0].set_title("音色相关特征（归一化）")
    axes[0].set_ylabel("0-1")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].plot(times, _normalize_curve(np.asarray(arrays["zero_crossing_rate"])), label="过零率", color="#6a4c93")
    axes[1].plot(onset_times, _normalize_curve(np.asarray(arrays["onset_strength"])), label="起音强度", color="#f4a261")
    axes[1].set_title("节奏 / 瞬态相关特征（归一化）")
    axes[1].set_xlabel("时间（秒）")
    axes[1].set_ylabel("0-1")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    return fig


def plot_mfcc_heatmap(arrays: dict[str, object]):
    mfcc = np.asarray(arrays["mfcc"])
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(mfcc, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title("MFCC 倒谱系数热力图（20 × T 帧）")
    ax.set_xlabel("时间帧")
    ax.set_ylabel("MFCC 维度")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="数值")
    fig.tight_layout()
    return fig


def plot_pitch_curve(arrays: dict[str, object]):
    f0 = np.asarray(arrays["f0"])
    times = np.asarray(arrays["f0_times"])
    finite = np.isfinite(f0)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(times[finite], f0[finite], color="#2a9d8f", linewidth=1.2)
    ax.set_title("基音 f0 曲线（librosa.yin 估计）")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("频率（Hz）")
    if finite.any():
        finite_values = f0[finite]
        ax.set_ylim(max(0.0, float(np.percentile(finite_values, 1)) - 50.0), float(np.percentile(finite_values, 99)) + 50.0)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


def plot_rms_curve(arrays: dict[str, object]):
    rms = np.asarray(arrays["rms"])
    times = np.asarray(arrays["rms_times"])
    finite_rms = np.where(rms > 0, rms, np.finfo(np.float32).eps)
    rms_db = 20.0 * np.log10(finite_rms / np.max(finite_rms) + 1e-12)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(times, rms_db, color="#e76f51", linewidth=1.0)
    ax.set_title("RMS 能量曲线（dB，峰值归一化）")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("dB")
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


def plot_onset_overlay(arrays: dict[str, object]):
    strength = np.asarray(arrays["onset_strength"])
    strength_times = np.asarray(arrays["onset_strength_times"])
    onset_times = np.asarray(arrays["onset_times"])
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(strength_times, strength, color="#264653", linewidth=1.0, label="起音强度")
    if onset_times.size > 0:
        ax.vlines(
            onset_times,
            ymin=0,
            ymax=float(np.max(strength)) if strength.size else 1.0,
            color="#f4a261",
            linewidth=1.4,
            linestyle="--",
            label=f"检测到的起音事件（{onset_times.size} 个）",
        )
    ax.set_title("起音强度与起音事件")
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("强度")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25, linestyle="--")
    fig.tight_layout()
    return fig


def feature_summary_table(arrays: dict[str, object]) -> list[list[str]]:
    """Compact, presentation-friendly numeric summary."""
    f0 = np.asarray(arrays["f0"])
    f0_finite = f0[np.isfinite(f0)]
    rms = np.asarray(arrays["rms"])
    rms_finite = rms[np.isfinite(rms)]
    rms_db_max = float(20.0 * np.log10(rms_finite.max() + 1e-12)) if rms_finite.size else float("nan")
    rms_db_min = float(20.0 * np.log10(rms_finite[rms_finite > 0].min() + 1e-12)) if (rms_finite > 0).any() else float("nan")
    dynamic_range = rms_db_max - rms_db_min if np.isfinite(rms_db_max) and np.isfinite(rms_db_min) else float("nan")
    onset_count = int(np.asarray(arrays["onset_frames"]).size)
    duration = float(arrays["rms_times"][-1]) if np.asarray(arrays["rms_times"]).size else 0.0
    onset_rate = onset_count / max(duration, 1e-6)
    return [
        ["MFCC 形状", f"{arrays['mfcc'].shape[0]} × {arrays['mfcc'].shape[1]} 帧"],
        ["f0 均值（Hz）", f"{float(f0_finite.mean()):.1f}" if f0_finite.size else "无"],
        ["f0 标准差（Hz）", f"{float(f0_finite.std()):.1f}" if f0_finite.size else "无"],
        ["有声帧比例", f"{float((rms_finite > rms_finite.max() * 0.1).mean()):.3f}" if rms_finite.size else "无"],
        ["动态范围（dB）", f"{dynamic_range:.1f}"],
        ["起音事件数", str(onset_count)],
        ["起音密度（每秒）", f"{onset_rate:.2f}"],
    ]


def speech_pipeline_table(arrays: dict[str, object]) -> list[list[str]]:
    sample_rate = int(arrays["sample_rate"])
    n_fft = int(SPEECH_FEATURE_PARAMS["n_fft"])
    hop_length = int(SPEECH_FEATURE_PARAMS["hop_length"])
    return [
        ["分析时长", f"{float(arrays['analysis_duration']):.2f} 秒"],
        ["采样率", f"{sample_rate} Hz"],
        ["预加重系数", f"{float(SPEECH_FEATURE_PARAMS['pre_emphasis']):.2f}"],
        ["帧长", f"{n_fft} 采样点 / {1000.0 * n_fft / sample_rate:.1f} ms"],
        ["帧移", f"{hop_length} 采样点 / {1000.0 * hop_length / sample_rate:.1f} ms"],
        ["STFT 频率 bin 数", str(np.asarray(arrays["stft_db"]).shape[0])],
        ["Mel 滤波器数量", str(np.asarray(arrays["mel_basis"]).shape[0])],
        ["MFCC 系数数量", str(np.asarray(arrays["mfcc"]).shape[0])],
        ["特征家族", "MFCC / 基音 / 音量 / 音色 / 节奏"],
    ]
