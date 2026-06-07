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

from birdclef_step1 import (  # noqa: E402
    Step1Config,
    load_metadata,
    render_progress_board,
    run_basic_eda,
    update_progress_state,
    validate_dataset,
)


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
    config = Step1Config.from_project_root(PROJECT_ROOT)
    config.ensure_directories()

    started_at = _now_iso()
    environment_name = _detect_environment_name()
    logs: list[dict[str, str]] = []
    tasks: list[dict[str, str]] = []

    def add_log(action: str, result: str, module: str = "Step 1") -> None:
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

        t0 = _now_iso()
        metadata = load_metadata(config)
        validation = validate_dataset(config, metadata)
        t1 = _now_iso()
        tasks.append(
            task_row(
                "S1-01",
                "Validate CSV schema and directory structure",
                "Completed",
                "Validation report and missing-file scan",
                t0,
                t1,
            )
        )
        add_log(
            "Validate dataset",
            (
                f"train={validation.total_train_records}, "
                f"taxonomy={validation.total_taxonomy_records}, "
                f"soundscape_windows={validation.total_soundscape_windows}, "
                f"missing_train_audio={validation.missing_train_audio_count}, "
                f"missing_soundscapes={validation.missing_soundscape_file_count}"
            ),
        )

        t2 = _now_iso()
        artifacts = run_basic_eda(config, metadata, validation)
        t3 = _now_iso()
        tasks.append(
            task_row(
                "S1-02",
                "Build reusable metadata intake and validation layer",
                "Completed",
                "Python package under src/birdclef_step1",
                t0,
                t1,
            )
        )
        tasks.append(
            task_row(
                "S1-03",
                "Export summary metrics and tabular EDA outputs",
                "Completed",
                "CSV and JSON tables under artifacts/step1/tables",
                t2,
                t3,
            )
        )
        tasks.append(
            task_row(
                "S1-04",
                "Generate baseline EDA figures",
                "Completed",
                "PNG figures under artifacts/step1/figures",
                t2,
                t3,
            )
        )
        tasks.append(
            task_row(
                "S1-05",
                "Publish dynamic progress board",
                "Completed",
                "progress.md plus progress_state.json",
                started_at,
                t3,
            )
        )

        summary_metrics = dict(artifacts["summary_metrics"])
        summary_metrics["progress_board"] = "progress.md"
        add_log(
            "Generate EDA artifacts",
            (
                f"tables={len(artifacts['artifact_manifest']['tables'])}, "
                f"figures={len(artifacts['artifact_manifest']['figures'])}, "
                f"avg_labels_per_window={summary_metrics['average_labels_per_window']}"
            ),
        )

        finished_at = _now_iso()
        state = update_progress_state(
            config,
            run_status="completed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=tasks,
            logs=logs,
            metrics=summary_metrics,
            artifact_manifest=artifacts["artifact_manifest"],
        )
        render_progress_board(config, state)

        print("Step 1 completed successfully.")
        print(f"Progress board: {config.progress_path}")
        print(f"Artifacts directory: {config.artifacts_dir}")
        return 0
    except Exception as exc:
        finished_at = _now_iso()
        add_log("Pipeline failed", f"{exc.__class__.__name__}: {exc}")
        failure_tasks = tasks or [
            task_row(
                "S1-01",
                "Validate CSV schema and directory structure",
                "Failed",
                "Validation report and missing-file scan",
                started_at,
                finished_at,
            )
        ]
        state = update_progress_state(
            config,
            run_status="failed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=failure_tasks,
            logs=logs,
            metrics={"error": f"{exc.__class__.__name__}: {exc}"},
            artifact_manifest={"tables": [], "figures": []},
        )
        render_progress_board(config, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
