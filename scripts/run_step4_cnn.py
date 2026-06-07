from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_shared.progress import render_progress_board, update_progress_state  # noqa: E402
from birdclef_shared.runtime import collect_runtime_environment, write_runtime_environment  # noqa: E402
from birdclef_step4.config import Step4Config  # noqa: E402
from birdclef_step4.data import load_step4_dataset  # noqa: E402
from birdclef_step4.report import export_step4_artifacts  # noqa: E402
from birdclef_step4.train import run_cv_training  # noqa: E402


def task_row(task_id: str, task: str, status: str, output: str, started_at: str, finished_at: str) -> dict[str, str]:
    return {
        "id": task_id,
        "task": task,
        "status": status,
        "output": output,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def _run_precompute_stage(config: Step4Config) -> tuple[int, str]:
    command = [str(config.precompute_python), str(PROJECT_ROOT / "scripts" / "run_step4_mel_cache.py")]
    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    return result.returncode, output.strip()


def main() -> int:
    config = Step4Config.from_project_root(PROJECT_ROOT)
    config.ensure_directories()

    started_at = _now_iso()
    environment_name = _detect_environment_name()
    logs: list[dict[str, str]] = []
    tasks: list[dict[str, str]] = []

    def add_log(action: str, result: str, module: str = "Step 4") -> None:
        logs.append(
            {
                "time": _now_iso(),
                "module": module,
                "action": action,
                "result": result,
            }
        )

    try:
        add_log("Initialize pipeline", f"Using environment {environment_name}")
        runtime_environment = collect_runtime_environment()
        runtime_environment["cross_env_pipeline"] = {
            "precompute_python": str(config.precompute_python),
            "training_python": str(Path(sys.executable).resolve()),
        }
        write_runtime_environment(config.runtime_environment_path, runtime_environment)
        gpu_count = int(runtime_environment.get("gpu", {}).get("gpu_count", 0))
        torch_cuda_available = bool(runtime_environment.get("torch", {}).get("torch_cuda_available", False))
        add_log("Check runtime environment", f"gpu_count={gpu_count}, torch_cuda_available={torch_cuda_available}")

        t0 = _now_iso()
        return_code, precompute_output = _run_precompute_stage(config)
        t1 = _now_iso()
        if return_code != 0:
            raise RuntimeError(f"Step 4 precompute stage failed: {precompute_output}")
        tasks.append(
            task_row(
                "S4-01",
                "Precompute log-Mel cache with the audio feature environment",
                "Completed",
                "Mel spectrogram cache and spectrogram metadata",
                t0,
                t1,
            )
        )
        add_log("Run precompute stage", precompute_output.splitlines()[-1] if precompute_output else "completed")

        t2 = _now_iso()
        spectrograms, labels, metadata_df, label_columns, active_labels_df, dataset_info = load_step4_dataset(config)
        t3 = _now_iso()
        tasks.append(
            task_row(
                "S4-02",
                "Load deduplicated Step 2 windows and cached log-Mel tensors",
                "Completed",
                "Step 4 dataset aligned by unique window_id",
                t2,
                t3,
            )
        )
        add_log(
            "Load dataset",
            (
                f"samples={dataset_info['sample_count']}, "
                f"label_columns={dataset_info['label_column_count']}, "
                f"spectrogram_shape={dataset_info['spectrogram_shape']}"
            ),
        )

        t4 = _now_iso()
        results = run_cv_training(
            config,
            spectrograms=spectrograms,
            labels=labels,
            metadata_df=metadata_df,
            label_columns=label_columns,
        )
        t5 = _now_iso()
        tasks.append(
            task_row(
                "S4-03",
                "Train 5-fold CNN baseline on log-Mel spectrograms",
                "Completed",
                "OOF probabilities and fold checkpoints",
                t4,
                t5,
            )
        )
        add_log(
            "Run cross-validation",
            f"folds={config.n_splits}, device={results['device']}, oof_rows={len(results['oof_predictions'])}",
        )

        t6 = _now_iso()
        training_manifest = {
            "environment_name": environment_name,
            "runtime_environment": runtime_environment,
            "cross_env_pipeline": {
                "audio_precompute_env_python": str(config.precompute_python),
                "cnn_training_env_python": str(Path(sys.executable).resolve()),
            },
            "n_splits": config.n_splits,
            "random_seed": config.random_seed,
            "label_columns": label_columns,
            "label_column_count": len(label_columns),
            "input_cache_paths": {
                "mel_spectrograms": str(config.mel_specs_path),
                "label_matrix": str(config.label_array_path),
                "metadata_csv": str(config.metadata_csv_path),
            },
            "step2_input_dir": str(config.step2_tables_dir),
            "step3_reference_dir": str(config.step3_tables_dir),
            "model_config": {
                "architecture": "Conv2d-BN-ReLU-MaxPool x2 + Conv2d-BN-ReLU + GlobalAvgPool + Dropout + Linear",
                "sample_rate": config.sample_rate,
                "duration_seconds": config.duration_seconds,
                "n_fft": config.n_fft,
                "hop_length": config.hop_length,
                "win_length": config.win_length,
                "n_mels": config.n_mels,
                "f_min": config.f_min,
                "f_max": config.f_max,
                "top_db": config.top_db,
                "batch_size": config.batch_size,
                "max_epochs": config.max_epochs,
                "early_stopping_patience": config.early_stopping_patience,
                "scheduler_patience": config.scheduler_patience,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "dropout": config.dropout,
                "threshold": config.threshold,
            },
            "dataset_info": dataset_info,
        }
        training_qc = {
            "sample_count": dataset_info["sample_count"],
            "label_column_count": dataset_info["label_column_count"],
            "spectrogram_shape": dataset_info["spectrogram_shape"],
            "model_count": 1,
            "failure_model_count": 0,
            "model_timings_seconds": results["model_timings"],
            "device": results["device"],
            "gpu_count": gpu_count,
            "torch_cuda_available": torch_cuda_available,
            "saved_model_count": len(results["saved_model_paths"]),
            "skipped_sample_count": results["skipped_sample_count"],
            "step2_duplicate_rows_removed": dataset_info["step2_duplicate_rows_removed"],
        }
        artifact_manifest = export_step4_artifacts(
            config,
            cv_results=results["cv_results"],
            fold_results=results["fold_results"],
            per_label_results=results["per_label_results"],
            oof_predictions=results["oof_predictions"],
            epoch_history=results["epoch_history"],
            active_labels_df=active_labels_df,
            training_manifest=training_manifest,
            training_qc=training_qc,
            runtime_environment=runtime_environment,
            saved_model_paths=results["saved_model_paths"],
        )
        t7 = _now_iso()
        tasks.append(
            task_row(
                "S4-04",
                "Export CNN metrics, comparison plots, and manifests",
                "Completed",
                "Step 4 tables, figures, and model checkpoints under artifacts/step4",
                t6,
                t7,
            )
        )
        add_log(
            "Write artifacts",
            (
                f"tables={len(artifact_manifest['tables'])}, "
                f"figures={len(artifact_manifest['figures'])}, "
                f"saved_models={len(results['saved_model_paths'])}"
            ),
        )

        finished_at = _now_iso()
        tasks.append(
            task_row(
                "S4-05",
                "Refresh dynamic progress board",
                "Completed",
                "progress.md and shared project progress state",
                started_at,
                finished_at,
            )
        )
        metrics = {
            "sample_count": dataset_info["sample_count"],
            "label_column_count": dataset_info["label_column_count"],
            "cnn_macro_roc_auc": float(results["cv_results"][0]["macro_roc_auc"]),
            "cnn_macro_f1": float(results["cv_results"][0]["macro_f1"]),
            "gpu_count": gpu_count,
            "torch_cuda_available": torch_cuda_available,
            "progress_board": "progress.md",
        }
        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step4",
            module_name="Step 4 CNN Baseline",
            artifact_root="artifacts/step4",
            notes="Lightweight CNN on log-Mel spectrograms with GPU training and Step 3 comparison",
            run_status="completed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=tasks,
            logs=logs,
            metrics=metrics,
            artifact_manifest=artifact_manifest,
        )
        render_progress_board(PROJECT_ROOT, config.progress_path, state)

        print("Step 4 completed successfully.")
        print(f"Progress board: {config.progress_path}")
        print(f"Artifacts directory: {config.artifacts_dir}")
        return 0
    except Exception as exc:
        finished_at = _now_iso()
        add_log("Pipeline failed", f"{exc.__class__.__name__}: {exc}")
        failure_tasks = tasks or [
            task_row(
                "S4-01",
                "Precompute log-Mel cache with the audio feature environment",
                "Failed",
                "Mel spectrogram cache and spectrogram metadata",
                started_at,
                finished_at,
            )
        ]
        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step4",
            module_name="Step 4 CNN Baseline",
            artifact_root="artifacts/step4",
            notes="Lightweight CNN on log-Mel spectrograms with GPU training and Step 3 comparison",
            run_status="failed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=failure_tasks,
            logs=logs,
            metrics={"error": f"{exc.__class__.__name__}: {exc}"},
            artifact_manifest={"tables": [], "figures": [], "files": []},
        )
        render_progress_board(PROJECT_ROOT, config.progress_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
