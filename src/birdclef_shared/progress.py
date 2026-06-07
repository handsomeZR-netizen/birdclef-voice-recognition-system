from __future__ import annotations

import json
from pathlib import Path

KNOWN_MODULES = [
    {
        "id": "step1",
        "name": "Step 1 Data Intake and EDA",
        "artifact_root": "artifacts/step1",
        "notes": "Local dataset used, no Kaggle CLI",
    },
    {
        "id": "step2",
        "name": "Step 2 Feature Engineering",
        "artifact_root": "artifacts/step2",
        "notes": "Speech-oriented 5-second window features; GPU reserved for later DL stages",
    },
    {
        "id": "step3",
        "name": "Step 3 Classical ML",
        "artifact_root": "artifacts/step3",
        "notes": "Pending",
    },
    {
        "id": "step4",
        "name": "Step 4 CNN Baseline",
        "artifact_root": "artifacts/step4",
        "notes": "Pending",
    },
    {
        "id": "step5",
        "name": "Step 5 UI",
        "artifact_root": "artifacts/step5",
        "notes": "Pending",
    },
    {
        "id": "step6",
        "name": "Step 6 Report Packaging",
        "artifact_root": "artifacts/step6",
        "notes": "Pending",
    },
]


def _known_module_map() -> dict[str, dict[str, str]]:
    return {module["id"]: module for module in KNOWN_MODULES}


def _shared_state_path(project_root: Path) -> Path:
    return project_root / "artifacts" / "project_progress_state.json"


def _legacy_step1_state_path(project_root: Path) -> Path:
    return project_root / "artifacts" / "step1" / "progress_state.json"


def _empty_state() -> dict[str, object]:
    return {"modules": {}}


def _seed_from_legacy_step1(project_root: Path) -> dict[str, object]:
    legacy_path = _legacy_step1_state_path(project_root)
    if not legacy_path.exists():
        return _empty_state()

    with legacy_path.open("r", encoding="utf-8") as handle:
        legacy_state = json.load(handle)

    if "runs" not in legacy_state:
        return _empty_state()

    module = _known_module_map()["step1"]
    return {
        "modules": {
            "step1": {
                "module_id": "step1",
                "module_name": module["name"],
                "artifact_root": module["artifact_root"],
                "notes": module["notes"],
                "runs": list(legacy_state.get("runs", []))[-10:],
            }
        }
    }


def load_progress_state(project_root: Path) -> dict[str, object]:
    state_path = _shared_state_path(project_root)
    if state_path.exists():
        with state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if "modules" in state:
            return state
        if "runs" in state:
            module = _known_module_map()["step1"]
            return {
                "modules": {
                    "step1": {
                        "module_id": "step1",
                        "module_name": module["name"],
                        "artifact_root": module["artifact_root"],
                        "notes": module["notes"],
                        "runs": list(state.get("runs", []))[-10:],
                    }
                }
            }
    return _seed_from_legacy_step1(project_root)


def update_progress_state(
    project_root: Path,
    *,
    module_id: str,
    module_name: str,
    artifact_root: str,
    notes: str,
    run_status: str,
    started_at: str,
    finished_at: str,
    environment_name: str,
    tasks: list[dict[str, str]],
    logs: list[dict[str, str]],
    metrics: dict[str, object],
    artifact_manifest: dict[str, object],
) -> dict[str, object]:
    project_root = project_root.resolve()
    state = load_progress_state(project_root)
    modules = dict(state.get("modules", {}))
    module_state = dict(modules.get(module_id, {}))
    runs = list(module_state.get("runs", []))
    runs.append(
        {
            "run_status": run_status,
            "started_at": started_at,
            "finished_at": finished_at,
            "environment_name": environment_name,
            "tasks": tasks,
            "logs": logs,
            "metrics": metrics,
            "artifact_manifest": artifact_manifest,
        }
    )
    modules[module_id] = {
        "module_id": module_id,
        "module_name": module_name,
        "artifact_root": artifact_root,
        "notes": notes,
        "runs": runs[-10:],
    }
    state = {"modules": modules}

    state_path = _shared_state_path(project_root)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, ensure_ascii=False)
    return state


def _latest_run_for_module(module_state: dict[str, object]) -> dict[str, object]:
    runs = list(module_state.get("runs", []))
    return runs[-1] if runs else {}


def _latest_run_overall(state: dict[str, object]) -> tuple[str, dict[str, object], dict[str, object]]:
    best_module_id = ""
    best_module_state: dict[str, object] = {}
    best_run: dict[str, object] = {}
    for module_id, module_state in dict(state.get("modules", {})).items():
        run = _latest_run_for_module(module_state)
        if not run:
            continue
        if not best_run or str(run.get("finished_at", "")) > str(best_run.get("finished_at", "")):
            best_module_id = module_id
            best_module_state = module_state
            best_run = run
    return best_module_id, best_module_state, best_run


def _module_status(module_state: dict[str, object]) -> tuple[str, str, str]:
    latest_run = _latest_run_for_module(module_state)
    if not latest_run:
        return "Not Started", "0%", "-"
    status = str(latest_run.get("run_status", "not_started"))
    if status == "completed":
        return "Completed", "100%", str(latest_run.get("finished_at", "-"))
    return "Failed", "0%", str(latest_run.get("finished_at", "-"))


def _artifact_rows(module_state: dict[str, object], latest_run: dict[str, object]) -> list[tuple[str, str]]:
    artifact_manifest = dict(latest_run.get("artifact_manifest", {}))
    artifact_root = str(module_state.get("artifact_root", "")).rstrip("/")
    rows: list[tuple[str, str]] = []
    for key, names in artifact_manifest.items():
        if not isinstance(names, list):
            continue
        label = key[:-1].capitalize() if key.endswith("s") else key.capitalize()
        for name in names:
            if key in {"tables", "figures"}:
                path = f"{artifact_root}/{key}/{name}" if artifact_root else str(name)
            else:
                path = f"{artifact_root}/{name}" if artifact_root else str(name)
            rows.append((label, path))
    return rows


def render_progress_board(project_root: Path, progress_path: Path, state: dict[str, object]) -> None:
    modules = dict(state.get("modules", {}))
    known_map = _known_module_map()
    latest_module_id, latest_module_state, latest_run = _latest_run_overall(state)
    latest_tasks = list(latest_run.get("tasks", []))
    latest_logs = list(latest_run.get("logs", []))
    latest_metrics = dict(latest_run.get("metrics", {}))

    lines: list[str] = []
    lines.append("# BirdCLEF 2026 Progress Board")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("| Module | Status | Completion | Last Updated | Owner | Notes |")
    lines.append("|---|---|---:|---|---|---|")

    for known_module in KNOWN_MODULES:
        module_state = dict(modules.get(known_module["id"], {}))
        status, completion, last_updated = _module_status(module_state)
        notes = str(module_state.get("notes", known_module["notes"]))
        owner = "Codex" if status != "Not Started" else "-"
        lines.append(
            f"| {known_module['name']} | {status} | {completion} | {last_updated} | {owner} | {notes} |"
        )

    lines.append("")
    lines.append("## Current Tasks")
    lines.append("")
    lines.append("| ID | Task | Status | Output | Started | Finished |")
    lines.append("|---|---|---|---|---|---|")
    if latest_tasks:
        for task in latest_tasks:
            lines.append(
                f"| {task['id']} | {task['task']} | {task['status']} | {task['output']} | {task['started_at']} | {task['finished_at']} |"
            )
    else:
        lines.append("| - | No runs yet | - | - | - | - |")

    lines.append("")
    lines.append("## Latest Run")
    lines.append("")
    if latest_run:
        latest_module_name = str(latest_module_state.get("module_name", known_map.get(latest_module_id, {}).get("name", latest_module_id)))
        lines.append(f"- Module: `{latest_module_name}`")
        lines.append(f"- Status: `{latest_run.get('run_status', '-')}`")
        lines.append(f"- Environment: `{latest_run.get('environment_name', '-')}`")
        lines.append(f"- Started: `{latest_run.get('started_at', '-')}`")
        lines.append(f"- Finished: `{latest_run.get('finished_at', '-')}`")
        if latest_metrics:
            lines.append("- Key Metrics:")
            for key, value in latest_metrics.items():
                lines.append(f"  - `{key}`: `{value}`")
    else:
        lines.append("- No runs recorded.")

    lines.append("")
    lines.append("## Logs")
    lines.append("")
    lines.append("| Time | Module | Action | Result |")
    lines.append("|---|---|---|---|")
    if latest_logs:
        for log in latest_logs[-20:]:
            lines.append(f"| {log['time']} | {log['module']} | {log['action']} | {log['result']} |")
    else:
        lines.append("| - | - | - | - |")

    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append("| Type | Path |")
    lines.append("|---|---|")
    artifact_rows = _artifact_rows(latest_module_state, latest_run)
    if artifact_rows:
        for label, path in artifact_rows:
            lines.append(f"| {label} | `{path}` |")
    else:
        lines.append("| - | - |")

    lines.append("")
    lines.append("## Next Steps")
    lines.append("")
    lines.append("- Keep the project centered on speech-oriented audio preprocessing and interpretable acoustic features.")
    lines.append("- Compare classical machine learning and lightweight deep learning under the same 5-second window protocol.")
    lines.append("- Preserve `progress.md` as the single status board for all later stages.")
    lines.append("")

    progress_path.write_text("\n".join(lines), encoding="utf-8")
