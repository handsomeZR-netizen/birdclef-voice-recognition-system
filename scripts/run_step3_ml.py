from __future__ import annotations

import os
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
from birdclef_shared.runtime import collect_runtime_environment  # noqa: E402
from birdclef_step3 import Step3Config, build_ml_models, export_step3_artifacts, load_step3_dataset, run_cv_training  # noqa: E402


def task_row(task_id: str, task: str, status: str, output: str, started_at: str, finished_at: str) -> dict[str, str]:
    return {
        "id": task_id,
        "task": task,
        "status": status,
        "output": output,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def main() -> int:
    config = Step3Config.from_project_root(PROJECT_ROOT)
    config.ensure_directories()

    started_at = _now_iso()
    environment_name = _detect_environment_name()
    logs: list[dict[str, str]] = []
    tasks: list[dict[str, str]] = []

    def add_log(action: str, result: str, module: str = "Step 3") -> None:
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
        gpu_count = int(runtime_environment.get("gpu", {}).get("gpu_count", 0))
        torch_cuda_available = bool(runtime_environment.get("torch", {}).get("torch_cuda_available", False))
        add_log("Check runtime environment", f"gpu_count={gpu_count}, torch_cuda_available={torch_cuda_available}")

        t0 = _now_iso()
        X, Y, feature_columns, label_columns, window_ids, active_labels_df, dataset_info = load_step3_dataset(config)
        t1 = _now_iso()
        tasks.append(
            task_row(
                "S3-01",
                "Load and align Step 2 features with label matrix",
                "Completed",
                "Aligned X/Y matrices keyed by window_id",
                t0,
                t1,
            )
        )
        add_log(
            "Load dataset",
            (
                f"samples={len(window_ids)}, "
                f"feature_columns={len(feature_columns)}, "
                f"label_columns={len(label_columns)}, "
                f"duplicates_removed={dataset_info['features_duplicates_removed']}"
            ),
        )

        t2 = _now_iso()
        models = build_ml_models(config)
        results = run_cv_training(config, X=X, Y=Y, models=models, window_ids=window_ids)
        t3 = _now_iso()
        tasks.append(
            task_row(
                "S3-02",
                "Train 5-fold classical ML baselines",
                "Completed",
                "Logistic regression, linear SVM, random forest, KNN",
                t2,
                t3,
            )
        )
        add_log(
            "Run cross-validation",
            f"models={len(models)}, folds={config.n_splits}, oof_rows={len(results['oof_predictions'])}",
        )

        t4 = _now_iso()
        training_manifest = {
            "environment_name": environment_name,
            "runtime_environment": runtime_environment,
            "stage_policy": {
                "step3_gpu_usage": "not_required",
                "reason": "Step 3 uses classical machine learning on handcrafted speech/audio features and keeps GPU reserved for the CNN stage.",
                "recommended_step4_env": "vision_lab",
            },
            "n_splits": config.n_splits,
            "random_seed": config.random_seed,
            "feature_column_count": len(feature_columns),
            "label_column_count": len(label_columns),
            "feature_columns": feature_columns,
            "label_columns": label_columns,
            "models": list(models.keys()),
            "step2_input_dir": str(config.step2_tables_dir),
            "dataset_info": dataset_info,
        }
        training_qc = {
            "sample_count": len(window_ids),
            "feature_column_count": len(feature_columns),
            "label_column_count": len(label_columns),
            "model_count": len(models),
            "failure_model_count": 0,
            "model_timings_seconds": results["model_timings"],
            "dataset_info": dataset_info,
        }
        artifact_manifest = export_step3_artifacts(
            config,
            cv_results=results["cv_results"],
            fold_results=results["fold_results"],
            per_label_results=results["per_label_results"],
            oof_predictions=results["oof_predictions"],
            active_labels_df=active_labels_df,
            training_manifest=training_manifest,
            training_qc=training_qc,
        )
        t5 = _now_iso()
        tasks.append(
            task_row(
                "S3-03",
                "Export CV tables, OOF predictions, manifests, and plots",
                "Completed",
                "CSV/JSON summaries and report-ready figures under artifacts/step3",
                t4,
                t5,
            )
        )
        add_log(
            "Write artifacts",
            f"tables={len(artifact_manifest['tables'])}, figures={len(artifact_manifest['figures'])}",
        )

        finished_at = _now_iso()
        tasks.append(
            task_row(
                "S3-04",
                "Refresh dynamic progress board",
                "Completed",
                "progress.md and shared project progress state",
                started_at,
                finished_at,
            )
        )
        metrics = {
            "sample_count": len(window_ids),
            "feature_column_count": len(feature_columns),
            "label_column_count": len(label_columns),
            "model_count": len(models),
            "best_macro_roc_auc": max(float(row["macro_roc_auc"]) for row in results["cv_results"]),
            "gpu_count": gpu_count,
            "torch_cuda_available": torch_cuda_available,
            "progress_board": "progress.md",
        }
        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step3",
            module_name="Step 3 Classical ML",
            artifact_root="artifacts/step3",
            notes="Classical ML baselines on speech-style acoustic features",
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

        print("Step 3 completed successfully.")
        print(f"Progress board: {config.progress_path}")
        print(f"Artifacts directory: {config.artifacts_dir}")
        return 0
    except Exception as exc:
        finished_at = _now_iso()
        add_log("Pipeline failed", f"{exc.__class__.__name__}: {exc}")
        failure_tasks = tasks or [
            task_row(
                "S3-01",
                "Load and align Step 2 features with label matrix",
                "Failed",
                "Aligned X/Y matrices keyed by window_id",
                started_at,
                finished_at,
            )
        ]
        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step3",
            module_name="Step 3 Classical ML",
            artifact_root="artifacts/step3",
            notes="Classical ML baselines on speech-style acoustic features",
            run_status="failed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=failure_tasks,
            logs=logs,
            metrics={"error": f"{exc.__class__.__name__}: {exc}"},
            artifact_manifest={"tables": [], "figures": []},
        )
        render_progress_board(PROJECT_ROOT, config.progress_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
