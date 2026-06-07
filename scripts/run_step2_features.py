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
from birdclef_step2 import (  # noqa: E402
    Step2Config,
    build_label_matrix,
    build_window_index,
    extract_window_features,
    feature_column_schema,
    feature_manifest,
    load_window_audio,
    write_feature_outputs,
)
from birdclef_step2.features import sanitize_feature_row, zero_feature_row  # noqa: E402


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
    config = Step2Config.from_project_root(PROJECT_ROOT)
    config.ensure_directories()

    started_at = _now_iso()
    environment_name = _detect_environment_name()
    logs: list[dict[str, str]] = []
    tasks: list[dict[str, str]] = []

    def add_log(action: str, result: str, module: str = "Step 2") -> None:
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
        add_log(
            "Check runtime environment",
            f"gpu_count={gpu_count}, torch_cuda_available={torch_cuda_available}",
        )

        t0 = _now_iso()
        window_records, taxonomy_by_label = build_window_index(config)
        active_labels, active_label_rows, label_rows = build_label_matrix(window_records, taxonomy_by_label)
        t1 = _now_iso()
        tasks.append(
            task_row(
                "S2-01",
                "Build 5-second soundscape window index",
                "Completed",
                "window_index.csv and active_labels.csv inputs",
                t0,
                t1,
            )
        )
        add_log(
            "Build window index",
            f"windows={len(window_records)}, active_labels={len(active_labels)}",
        )

        t2 = _now_iso()
        schema = feature_column_schema(config)
        feature_rows: list[dict[str, object]] = []
        window_qc_rows: list[dict[str, object]] = []
        failure_rows: list[dict[str, object]] = []
        extracted_ok_count = 0
        short_audio_count = 0
        near_silent_count = 0
        non_finite_row_count = 0

        for index, window_record in enumerate(window_records, start=1):
            audio_record = load_window_audio(window_record, config)
            short_audio_count += int(audio_record.is_short_audio)
            near_silent_count += int(audio_record.is_near_silent)

            error_message = ""
            extract_ok = True
            try:
                raw_features = extract_window_features(
                    audio_record.audio,
                    audio_record.sample_rate,
                    int(window_record["label_count"]),
                    config,
                )
            except Exception as exc:
                extract_ok = False
                error_message = f"{exc.__class__.__name__}: {exc}"
                raw_features = zero_feature_row(schema)
                failure_rows.append(
                    {
                        "window_id": window_record["window_id"],
                        "filename": window_record["filename"],
                        "error_message": error_message,
                    }
                )

            sanitized_features, had_non_finite = sanitize_feature_row(raw_features, schema)
            non_finite_row_count += int(had_non_finite)
            extracted_ok_count += int(extract_ok)

            ordered_feature_row: dict[str, object] = {"window_id": window_record["window_id"]}
            for column in schema:
                ordered_feature_row[column] = sanitized_features[column]
            feature_rows.append(ordered_feature_row)

            window_qc_rows.append(
                {
                    "window_id": window_record["window_id"],
                    "filename": window_record["filename"],
                    "start_sec": window_record["start_sec"],
                    "end_sec": window_record["end_sec"],
                    "raw_duration_loaded": audio_record.raw_duration_loaded,
                    "raw_peak": round(audio_record.raw_peak, 8),
                    "raw_rms": round(audio_record.raw_rms, 8),
                    "is_short_audio": audio_record.is_short_audio,
                    "is_near_silent": audio_record.is_near_silent,
                    "extract_ok": extract_ok,
                    "has_non_finite_feature": had_non_finite,
                    "error_message": error_message,
                }
            )

            if index % 200 == 0:
                add_log("Feature extraction progress", f"processed={index}/{len(window_records)}")

        t3 = _now_iso()
        tasks.append(
            task_row(
                "S2-02",
                "Load and preprocess 5-second audio windows",
                "Completed",
                "Normalized mono windows at 32 kHz",
                t2,
                t3,
            )
        )
        tasks.append(
            task_row(
                "S2-03",
                "Extract speech-oriented acoustic feature families",
                "Completed",
                "MFCC, pitch, RMS, timbre, onset-rate features",
                t2,
                t3,
            )
        )
        add_log(
            "Extract window features",
            (
                f"feature_rows={len(feature_rows)}, "
                f"short_audio={short_audio_count}, "
                f"near_silent={near_silent_count}, "
                f"failures={len(failure_rows)}"
            ),
        )

        t4 = _now_iso()
        manifest = feature_manifest(config, schema, len(active_labels))
        feature_qc = {
            "total_windows": len(window_records),
            "feature_row_count": len(feature_rows),
            "label_row_count": len(label_rows),
            "active_label_count": len(active_labels),
            "feature_column_count": len(schema),
            "extracted_ok_count": extracted_ok_count,
            "failure_count": len(failure_rows),
            "short_audio_count": short_audio_count,
            "near_silent_count": near_silent_count,
            "rows_with_non_finite_features": non_finite_row_count,
        }
        artifact_manifest = write_feature_outputs(
            config,
            window_records=window_records,
            feature_rows=feature_rows,
            label_rows=label_rows,
            active_label_rows=active_label_rows,
            window_qc_rows=window_qc_rows,
            failure_rows=failure_rows,
            manifest=manifest,
            feature_qc=feature_qc,
            runtime_environment=runtime_environment,
        )
        t5 = _now_iso()
        tasks.append(
            task_row(
                "S2-04",
                "Export feature tables, label matrix, QC reports, and runtime environment",
                "Completed",
                "CSV and JSON outputs under artifacts/step2/tables",
                t4,
                t5,
            )
        )

        finished_at = _now_iso()
        metrics = {
            "window_count": len(window_records),
            "active_label_count": len(active_labels),
            "feature_column_count": len(schema),
            "failure_count": len(failure_rows),
            "near_silent_count": near_silent_count,
            "gpu_count": gpu_count,
            "torch_cuda_available": torch_cuda_available,
            "progress_board": "progress.md",
        }
        add_log(
            "Write artifacts",
            (
                f"tables={len(artifact_manifest['tables'])}, "
                f"features={len(schema)}, "
                f"active_labels={len(active_labels)}"
            ),
        )
        tasks.append(
            task_row(
                "S2-05",
                "Refresh dynamic progress board",
                "Completed",
                "progress.md and shared project progress state",
                started_at,
                finished_at,
            )
        )

        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step2",
            module_name="Step 2 Feature Engineering",
            artifact_root="artifacts/step2",
            notes="Speech-oriented 5-second window features; GPU reserved for later DL stages",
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

        print("Step 2 completed successfully.")
        print(f"Progress board: {config.progress_path}")
        print(f"Artifacts directory: {config.artifacts_dir}")
        return 0
    except Exception as exc:
        finished_at = _now_iso()
        add_log("Pipeline failed", f"{exc.__class__.__name__}: {exc}")
        failure_tasks = tasks or [
            task_row(
                "S2-01",
                "Build 5-second soundscape window index",
                "Failed",
                "window_index.csv and active_labels.csv inputs",
                started_at,
                finished_at,
            )
        ]
        state = update_progress_state(
            PROJECT_ROOT,
            module_id="step2",
            module_name="Step 2 Feature Engineering",
            artifact_root="artifacts/step2",
            notes="Speech-oriented 5-second window features; GPU reserved for later DL stages",
            run_status="failed",
            started_at=started_at,
            finished_at=finished_at,
            environment_name=environment_name,
            tasks=failure_tasks,
            logs=logs,
            metrics={"error": f"{exc.__class__.__name__}: {exc}"},
            artifact_manifest={"tables": []},
        )
        render_progress_board(PROJECT_ROOT, config.progress_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
