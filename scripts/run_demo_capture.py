from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_ui.inference import load_ui_model, predict_audio_input  # noqa: E402


MODEL_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "best_model_fold1.pt"
MODEL_CONFIG_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "model_config.json"
LABEL_COLUMNS_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "label_columns.json"
ACTIVE_LABELS_PATH = PROJECT_ROOT / "artifacts" / "step2" / "tables" / "active_labels.csv"

SOUNDSCAPE_DIR = PROJECT_ROOT / "birdclef-2026" / "train_soundscapes"
DEMO_AUDIO = SOUNDSCAPE_DIR / "BC2026_Train_0001_S08_20250606_030007.ogg"

OUT_DIR = PROJECT_ROOT / "report" / "figures" / "ui"


def _load_audio(path: Path, max_seconds: float = 15.0) -> tuple[int, np.ndarray]:
    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    max_samples = int(round(sample_rate * max_seconds))
    if waveform.shape[0] > max_samples:
        waveform = waveform[:max_samples]
    return int(sample_rate), waveform.astype(np.float32, copy=False)


def _plot_top3_table(top3_df, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.axis("off")
    table = ax.table(
        cellText=[
            [
                row["label"],
                row["common_name"],
                row["scientific_name"],
                row["class_name"],
                f"{row['probability']:.4f}",
            ]
            for _, row in top3_df.iterrows()
        ],
        colLabels=["标签", "英文俗名", "拉丁学名", "类别", "模型分数"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)
    fig.suptitle("Top-3 模型分数表", y=0.93)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_inspector_mockup(
    mfcc_fig,
    pitch_fig,
    rms_fig,
    onset_fig,
    feature_summary: list[list[str]],
    output_path: Path,
) -> None:
    """Compose a single image that mimics the Speech Feature Inspection tab."""
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.6, 1.2, 1.2, 1.0], hspace=0.55, wspace=0.25)

    header_ax = fig.add_subplot(gs[0, :])
    header_ax.axis("off")
    header_ax.text(
        0.5,
        0.7,
        "Speech Feature Inspection (Gradio Tab)",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
    )
    header_ax.text(
        0.5,
        0.25,
        "Same upload, five speech-feature families: MFCC / pitch (f0) / volume (RMS dB) / rate (onsets) — feeding the classical ML models.",
        ha="center",
        va="center",
        fontsize=11,
        color="#555",
    )

    def _copy_imshow(src_fig, dst_ax, title: str):
        src_ax = src_fig.axes[0]
        src_image = src_ax.images[0]
        new_image = dst_ax.imshow(src_image.get_array(), origin="lower", aspect="auto", cmap=src_image.get_cmap())
        dst_ax.set_title(title)
        dst_ax.set_xlabel(src_ax.get_xlabel())
        dst_ax.set_ylabel(src_ax.get_ylabel())
        fig.colorbar(new_image, ax=dst_ax, fraction=0.046, pad=0.04)

    def _copy_lines(src_fig, dst_ax, title: str):
        src_ax = src_fig.axes[0]
        for line in src_ax.get_lines():
            dst_ax.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), linewidth=line.get_linewidth(), label=line.get_label())
        for collection in src_ax.collections:
            try:
                segs = collection.get_segments()
                for seg in segs:
                    if seg.size:
                        dst_ax.axvline(seg[0, 0], color="#f4a261", linestyle="--", linewidth=1.2)
            except Exception:
                continue
        dst_ax.set_title(title)
        dst_ax.set_xlabel(src_ax.get_xlabel())
        dst_ax.set_ylabel(src_ax.get_ylabel())
        dst_ax.grid(alpha=0.25, linestyle="--")
        if any(l.get_label() and not l.get_label().startswith("_") for l in src_ax.get_lines()):
            dst_ax.legend(fontsize=8, loc="upper right")

    mfcc_ax = fig.add_subplot(gs[1, 0])
    _copy_imshow(mfcc_fig, mfcc_ax, "MFCC heatmap (20 × T)")
    pitch_ax = fig.add_subplot(gs[1, 1])
    _copy_lines(pitch_fig, pitch_ax, "Pitch f0 (Hz)")
    rms_ax = fig.add_subplot(gs[2, 0])
    _copy_lines(rms_fig, rms_ax, "RMS energy (dB)")
    onset_ax = fig.add_subplot(gs[2, 1])
    _copy_lines(onset_fig, onset_ax, "Onset strength + detected onsets")

    summary_ax = fig.add_subplot(gs[3, :])
    summary_ax.axis("off")
    table = summary_ax.table(
        cellText=feature_summary,
        colLabels=["metric", "value"],
        loc="center",
        cellLoc="center",
        colWidths=[0.3, 0.3],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.5)
    summary_ax.set_title("Feature summary table", fontsize=11)

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_ui_mockup(waveform_fig, mel_fig, bar_fig, top3_df, output_path: Path) -> None:
    """Compose a single image that mimics the Gradio UI two-column layout."""
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.2, 1.2], hspace=0.45, wspace=0.25)

    header_ax = fig.add_subplot(gs[0, :])
    header_ax.axis("off")
    header_ax.text(
        0.5,
        0.6,
        "基于声音的鸟类识别系统（Gradio 界面）",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
    )
    header_ax.text(
        0.5,
        0.15,
        "上传音频 → 5 秒窗口推理 → Top-3 模型分数 + 波形 + log-Mel",
        ha="center",
        va="center",
        fontsize=11,
        color="#555",
    )

    wave_ax = fig.add_subplot(gs[1, 0])
    src_wave_ax = waveform_fig.axes[0]
    for line in src_wave_ax.get_lines():
        wave_ax.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), linewidth=line.get_linewidth())
    wave_ax.set_title("音频波形")
    wave_ax.set_xlabel("时间（秒）")
    wave_ax.set_ylabel("振幅")
    wave_ax.grid(alpha=0.25, linestyle="--")

    mel_ax = fig.add_subplot(gs[1, 1])
    src_mel_ax = mel_fig.axes[0]
    src_image = src_mel_ax.images[0]
    mel_image = mel_ax.imshow(src_image.get_array(), origin="lower", aspect="auto", cmap="magma")
    mel_ax.set_title("对数梅尔频谱")
    mel_ax.set_xlabel("时间帧")
    mel_ax.set_ylabel("梅尔频带")
    fig.colorbar(mel_image, ax=mel_ax, fraction=0.046, pad=0.04, label="dB")

    bar_ax = fig.add_subplot(gs[2, 0])
    src_bar_ax = bar_fig.axes[0]
    bars = src_bar_ax.patches
    labels = [tick.get_text() for tick in src_bar_ax.get_xticklabels()]
    heights = [bar.get_height() for bar in bars]
    bar_ax.bar(labels, heights, color="#f4a261")
    bar_ax.set_title("Top-3 模型分数柱状图")
    bar_ax.set_ylabel("模型分数")
    bar_ax.set_ylim(0.0, 1.0)
    bar_ax.grid(axis="y", alpha=0.25, linestyle="--")
    for tick in bar_ax.get_xticklabels():
        tick.set_rotation(0)

    table_ax = fig.add_subplot(gs[2, 1])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[
                [row["label"], row["common_name"][:18], f"{row['probability']:.4f}"]
            for _, row in top3_df.iterrows()
        ],
        colLabels=["标签", "英文俗名", "分数"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.6)
    table_ax.set_title("Top-3 表格")

    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DEMO_AUDIO.exists():
        # fall back to first available soundscape
        candidates = sorted(SOUNDSCAPE_DIR.glob("*.ogg"))
        if not candidates:
            raise RuntimeError(f"No soundscape audio found under {SOUNDSCAPE_DIR}")
        demo_audio = candidates[0]
    else:
        demo_audio = DEMO_AUDIO
    print(f"Demo audio: {demo_audio.name}")

    bundle = load_ui_model(MODEL_PATH, MODEL_CONFIG_PATH, LABEL_COLUMNS_PATH, ACTIVE_LABELS_PATH)
    sr, waveform = _load_audio(demo_audio, max_seconds=15.0)
    audio_input = (sr, waveform)
    payload = predict_audio_input(audio_input, bundle)

    waveform_fig = payload["waveform_fig"]
    mel_fig = payload["mel_fig"]
    bar_fig = payload["bar_fig"]
    mfcc_fig = payload["mfcc_fig"]
    pitch_fig = payload["pitch_fig"]
    rms_fig = payload["rms_fig"]
    onset_fig = payload["onset_fig"]
    top3_df = payload["top3_df"]

    waveform_fig.savefig(OUT_DIR / "waveform.png", dpi=180, bbox_inches="tight")
    mel_fig.savefig(OUT_DIR / "log_mel.png", dpi=180, bbox_inches="tight")
    bar_fig.savefig(OUT_DIR / "top3_bars.png", dpi=180, bbox_inches="tight")
    mfcc_fig.savefig(OUT_DIR / "mfcc_heatmap.png", dpi=180, bbox_inches="tight")
    pitch_fig.savefig(OUT_DIR / "pitch_curve.png", dpi=180, bbox_inches="tight")
    rms_fig.savefig(OUT_DIR / "rms_curve.png", dpi=180, bbox_inches="tight")
    onset_fig.savefig(OUT_DIR / "onset_overlay.png", dpi=180, bbox_inches="tight")
    plt.close(waveform_fig)
    plt.close(mel_fig)
    plt.close(bar_fig)
    plt.close(mfcc_fig)
    plt.close(pitch_fig)
    plt.close(rms_fig)
    plt.close(onset_fig)

    # Re-render figures because we closed them above; re-run inference on the same payload
    payload2 = predict_audio_input(audio_input, bundle)
    _plot_top3_table(top3_df, OUT_DIR / "top3_table.png")
    _plot_ui_mockup(
        payload2["waveform_fig"],
        payload2["mel_fig"],
        payload2["bar_fig"],
        top3_df,
        OUT_DIR / "ui_mockup.png",
    )
    plt.close(payload2["waveform_fig"])
    plt.close(payload2["mel_fig"])
    plt.close(payload2["bar_fig"])
    plt.close(payload2["mfcc_fig"])
    plt.close(payload2["pitch_fig"])
    plt.close(payload2["rms_fig"])
    plt.close(payload2["onset_fig"])

    # Render an additional composite that mimics the Speech Feature Inspection tab.
    payload3 = predict_audio_input(audio_input, bundle)
    _plot_feature_inspector_mockup(
        payload3["mfcc_fig"],
        payload3["pitch_fig"],
        payload3["rms_fig"],
        payload3["onset_fig"],
        payload3["feature_summary"],
        OUT_DIR / "feature_inspector.png",
    )
    plt.close(payload3["waveform_fig"])
    plt.close(payload3["mel_fig"])
    plt.close(payload3["bar_fig"])
    plt.close(payload3["mfcc_fig"])
    plt.close(payload3["pitch_fig"])
    plt.close(payload3["rms_fig"])
    plt.close(payload3["onset_fig"])

    top3_df.to_csv(OUT_DIR / "top3_table.csv", index=False)

    print(f"Demo figures saved to {OUT_DIR}")
    print("Top-3 predictions:")
    print(top3_df.to_string(index=False))
    print(
        f"Window count: {payload['window_count']}, "
        f"Sample rate: {payload['sample_rate']}, "
        f"Duration: {payload['duration_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
