from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_shared.progress import render_progress_board, update_progress_state  # noqa: E402
from birdclef_shared.runtime import collect_runtime_environment, write_runtime_environment  # noqa: E402
from birdclef_ui.inference import load_ui_model, predict_audio_input  # noqa: E402


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _detect_environment_name() -> str:
    conda_name = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_name:
        return conda_name
    executable = Path(sys.executable).resolve()
    try:
        envs_index = executable.parts.index("envs")
    except ValueError:
        return executable.parent.name
    if envs_index + 1 < len(executable.parts):
        return executable.parts[envs_index + 1]
    return executable.parent.name


MODEL_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "best_model_fold1.pt"
MODEL_CONFIG_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "model_config.json"
LABEL_COLUMNS_PATH = PROJECT_ROOT / "artifacts" / "step4" / "models" / "label_columns.json"
ACTIVE_LABELS_PATH = PROJECT_ROOT / "artifacts" / "step2" / "tables" / "active_labels.csv"
STEP5_ARTIFACTS = PROJECT_ROOT / "artifacts" / "step5"
STEP5_TABLES = STEP5_ARTIFACTS / "tables"
RUNTIME_ENV_PATH = STEP5_TABLES / "runtime_environment.json"
UI_MANIFEST_PATH = STEP5_TABLES / "ui_manifest.json"
PROGRESS_PATH = PROJECT_ROOT / "progress.md"
TEST_AUDIO_DIR = PROJECT_ROOT / "web_test_audio"

MODEL_BUNDLE = load_ui_model(
    MODEL_PATH,
    MODEL_CONFIG_PATH,
    LABEL_COLUMNS_PATH,
    ACTIVE_LABELS_PATH,
)


def _task_row(task_id: str, task: str, status: str, output: str, started_at: str, finished_at: str) -> dict[str, str]:
    return {
        "id": task_id,
        "task": task,
        "status": status,
        "output": output,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def register_step5_progress() -> dict[str, object]:
    STEP5_TABLES.mkdir(parents=True, exist_ok=True)
    runtime_environment = collect_runtime_environment()
    write_runtime_environment(RUNTIME_ENV_PATH, runtime_environment)
    started_at = _now_iso()
    finished_at = _now_iso()
    environment_name = _detect_environment_name()

    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)

    ui_manifest = {
        "entrypoint": "app.py",
        "model_path": str(MODEL_PATH),
        "active_labels_path": str(ACTIVE_LABELS_PATH),
        "ui_framework": "gradio",
        "prediction_model": "cnn_logmel",
        "presentation_tabs": [
            "Prediction",
            "Speech Feature Inspection",
            "Speech Recognition Pipeline",
        ],
        "model_config": model_config,
        "audio_policy": {
            "sample_rate": MODEL_BUNDLE.sample_rate,
            "window_seconds": MODEL_BUNDLE.window_seconds,
            "aggregation": "max over windows",
        },
    }
    write_runtime_environment(UI_MANIFEST_PATH, ui_manifest)

    tasks = [
        _task_row(
            "S5-01",
            "Load Step 4 CNN checkpoint and label metadata for UI inference",
            "Completed",
            "Fold-1 checkpoint and label lookup ready for inference",
            started_at,
            finished_at,
        ),
        _task_row(
            "S5-02",
            "Build Gradio interface with audio upload and visualizations",
            "Completed",
            "Prediction, speech-feature inspection, and signal-processing pipeline tabs",
            started_at,
            finished_at,
        ),
        _task_row(
            "S5-03",
            "Refresh dynamic progress board",
            "Completed",
            "progress.md and shared project progress state",
            started_at,
            finished_at,
        ),
    ]
    logs = [
        {
            "time": _now_iso(),
            "module": "Step 5",
            "action": "Register UI runtime",
            "result": f"environment={environment_name}, model=best_model_fold1.pt",
        },
        {
            "time": _now_iso(),
            "module": "Step 5",
            "action": "Prepare UI artifacts",
            "result": "runtime_environment.json and ui_manifest.json written",
        },
    ]
    metrics = {
        "ui_framework": "gradio",
        "prediction_model": "cnn_logmel",
        "sample_rate": MODEL_BUNDLE.sample_rate,
        "window_seconds": MODEL_BUNDLE.window_seconds,
        "label_count": len(MODEL_BUNDLE.label_columns),
        "gpu_count": int(runtime_environment.get("gpu", {}).get("gpu_count", 0)),
        "torch_cuda_available": bool(runtime_environment.get("torch", {}).get("torch_cuda_available", False)),
        "progress_board": "progress.md",
    }
    artifact_manifest = {
        "tables": [
            "runtime_environment.json",
            "ui_manifest.json",
        ],
    }
    state = update_progress_state(
        PROJECT_ROOT,
        module_id="step5",
        module_name="Step 5 UI",
        artifact_root="artifacts/step5",
        notes="Gradio UI for CNN inference plus speech-recognition feature visualization",
        run_status="completed",
        started_at=started_at,
        finished_at=finished_at,
        environment_name=environment_name,
        tasks=tasks,
        logs=logs,
        metrics=metrics,
        artifact_manifest=artifact_manifest,
    )
    render_progress_board(PROJECT_ROOT, PROGRESS_PATH, state)
    return state


def _predict(audio_input):
    if audio_input is None:
        raise gr.Error("请先上传一段音频。")
    payload = predict_audio_input(audio_input, MODEL_BUNDLE)
    top3_display = payload["top3_df"].rename(
        columns={
            "label": "标签",
            "common_name": "英文俗名",
            "scientific_name": "拉丁学名",
            "class_name": "类别",
            "probability": "模型分数",
        }
    )
    summary_md = (
        f"模型：`cnn_logmel`\n\n"
        f"模型文件：`{Path(payload['model_path']).name}`\n\n"
        f"音频时长：`{payload['duration_seconds']}` 秒\n\n"
        f"5 秒分析窗数量：`{payload['window_count']}`\n\n"
        f"采样率：`{payload['sample_rate']}` Hz\n\n"
        f"说明：Top-3 数值是多标签模型分数，不是三类相加为 1 的互斥概率。"
    )
    return (
        payload["audio"],
        top3_display,
        payload["waveform_fig"],
        payload["mel_fig"],
        payload["bar_fig"],
        summary_md,
        payload["mfcc_fig"],
        payload["pitch_fig"],
        payload["rms_fig"],
        payload["onset_fig"],
        payload["feature_summary"],
        payload["preemphasis_fig"],
        payload["stft_mel_pipeline_fig"],
        payload["mfcc_delta_fig"],
        payload["timbre_rhythm_fig"],
        payload["speech_pipeline_summary"],
    )


def _example_audio_files() -> list[str]:
    if not TEST_AUDIO_DIR.exists():
        return []
    return [str(path) for path in sorted(TEST_AUDIO_DIR.glob("*.wav"))]


def build_app() -> gr.Blocks:
    css = """
    footer {display: none !important;}
    """
    head = """
    <script>document.documentElement.lang = "zh-CN";</script>
    """
    with gr.Blocks(title="基于声音的鸟类识别系统", css=css, head=head) as demo:
        gr.Markdown(
            """
            # 基于声音的鸟类识别系统
            本系统用于“智慧语音识别技术”课程展示。上传一段音频后，系统会完成鸟鸣识别，并展示语音识别课程中常见的信号处理流程：
            波形、对数梅尔频谱、MFCC、基音、能量、音色、节奏、预加重、STFT 和 Mel 滤波器组。
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    sources=["upload"],
                    type="filepath",
                    label="上传音频",
                )
                run_button = gr.Button("开始识别", variant="primary")
                examples = _example_audio_files()
                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=audio_input,
                        label="验证音频样本（点击即可载入）",
                    )
                info_markdown = gr.Markdown(
                    "请上传 WAV 音频，或直接点击上方验证样本，然后点击“开始识别”。Top-3 中的数值是多标签模型分数，不是三类相加为 1 的互斥概率。"
                )
            with gr.Column(scale=1):
                audio_output = gr.Audio(label="音频回放", interactive=False)
                top3_table = gr.Dataframe(
                    headers=["标签", "英文俗名", "拉丁学名", "类别", "模型分数"],
                    datatype=["str", "str", "str", "str", "number"],
                    label="识别结果 Top-3",
                    interactive=False,
                    wrap=True,
                )

        with gr.Tabs():
            with gr.Tab("识别结果"):
                with gr.Row():
                    waveform_plot = gr.Plot(label="音频波形")
                    mel_plot = gr.Plot(label="对数梅尔频谱")
                top3_bar_plot = gr.Plot(label="Top-3 模型分数柱状图")
            with gr.Tab("语音特征分析"):
                gr.Markdown(
                    "这里展示传统语音识别和声音分类常用的可解释特征：MFCC、基音 f0、RMS 能量和起音事件。"
                )
                with gr.Row():
                    mfcc_plot = gr.Plot(label="MFCC 热力图（20 × T）")
                    pitch_plot = gr.Plot(label="基音 f0 曲线（Hz）")
                with gr.Row():
                    rms_plot = gr.Plot(label="RMS 能量曲线（dB）")
                    onset_plot = gr.Plot(label="起音强度与起音事件")
                feature_summary_table_ui = gr.Dataframe(
                    headers=["指标", "数值"],
                    datatype=["str", "str"],
                    label="特征摘要",
                    interactive=False,
                )
            with gr.Tab("语音识别流程"):
                gr.Markdown(
                    "这里按课程里的典型流程展示：原始波形经过预加重、分帧、短时傅里叶变换、Mel 滤波，再得到 MFCC 及其差分特征。"
                )
                with gr.Row():
                    preemphasis_plot = gr.Plot(label="预加重")
                    stft_mel_pipeline_plot = gr.Plot(label="STFT 与 Mel 滤波器组")
                with gr.Row():
                    mfcc_delta_plot = gr.Plot(label="MFCC、一阶差分、二阶差分")
                    timbre_rhythm_plot = gr.Plot(label="音色与节奏特征")
                speech_pipeline_summary_table = gr.Dataframe(
                    headers=["流程环节", "参数 / 数值"],
                    datatype=["str", "str"],
                    label="语音识别流程参数",
                    interactive=False,
                )

        run_button.click(
            fn=_predict,
            inputs=audio_input,
            outputs=[
                audio_output,
                top3_table,
                waveform_plot,
                mel_plot,
                top3_bar_plot,
                info_markdown,
                mfcc_plot,
                pitch_plot,
                rms_plot,
                onset_plot,
                feature_summary_table_ui,
                preemphasis_plot,
                stft_mel_pipeline_plot,
                mfcc_delta_plot,
                timbre_rhythm_plot,
                speech_pipeline_summary_table,
            ],
        )
    return demo


def main() -> int:
    if os.environ.get("BIRDCLEF_REGISTER_PROGRESS", "0") == "1":
        register_step5_progress()
    demo = build_app()
    server_port = int(os.environ.get("BIRDCLEF_UI_PORT", "7860"))
    demo.launch(server_name="127.0.0.1", server_port=server_port, show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
