from __future__ import annotations

import sys
from pathlib import Path

import librosa


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_ui.inference import load_ui_model, predict_audio_input  # noqa: E402


def main() -> int:
    bundle = load_ui_model(
        PROJECT_ROOT / "artifacts" / "step4" / "models" / "best_model_fold1.pt",
        PROJECT_ROOT / "artifacts" / "step4" / "models" / "model_config.json",
        PROJECT_ROOT / "artifacts" / "step4" / "models" / "label_columns.json",
        PROJECT_ROOT / "artifacts" / "step2" / "tables" / "active_labels.csv",
    )
    audio_path = (
        PROJECT_ROOT
        / "birdclef-2026"
        / "train_soundscapes"
        / "BC2026_Train_0001_S08_20250606_030007.ogg"
    )
    waveform, sample_rate = librosa.load(audio_path, sr=None, mono=False, duration=15.0)
    if getattr(waveform, "ndim", 1) == 2:
        waveform = waveform.T

    payload = predict_audio_input((sample_rate, waveform), bundle)
    required_keys = [
        "top3_df",
        "waveform_fig",
        "mel_fig",
        "mfcc_fig",
        "preemphasis_fig",
        "stft_mel_pipeline_fig",
        "mfcc_delta_fig",
        "timbre_rhythm_fig",
        "speech_pipeline_summary",
    ]
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise RuntimeError(f"Missing UI payload keys: {missing}")
    if len(payload["top3_df"]) != 3:
        raise RuntimeError("Top-3 prediction table did not contain exactly 3 rows.")

    print(f"sample_rate={payload['sample_rate']}")
    print(f"window_count={payload['window_count']}")
    print(payload["top3_df"].to_string(index=False))
    print("UI smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
