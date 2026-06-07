from __future__ import annotations

from pathlib import Path

from birdclef_shared.progress import (
    load_progress_state as _load_shared_progress_state,
    render_progress_board as _render_shared_progress_board,
    update_progress_state as _update_shared_progress_state,
)

from .config import Step1Config


def load_progress_state(state_path: Path) -> dict[str, object]:
    project_root = state_path.resolve().parents[2]
    return _load_shared_progress_state(project_root)


def update_progress_state(
    config: Step1Config,
    *,
    run_status: str,
    started_at: str,
    finished_at: str,
    environment_name: str,
    tasks: list[dict[str, str]],
    logs: list[dict[str, str]],
    metrics: dict[str, object],
    artifact_manifest: dict[str, object],
) -> dict[str, object]:
    return _update_shared_progress_state(
        config.project_root,
        module_id="step1",
        module_name="Step 1 Data Intake and EDA",
        artifact_root="artifacts/step1",
        notes="Local dataset used, no Kaggle CLI",
        run_status=run_status,
        started_at=started_at,
        finished_at=finished_at,
        environment_name=environment_name,
        tasks=tasks,
        logs=logs,
        metrics=metrics,
        artifact_manifest=artifact_manifest,
    )


def render_progress_board(config: Step1Config, state: dict[str, object]) -> None:
    _render_shared_progress_board(config.project_root, config.progress_path, state)
