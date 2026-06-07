from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run_subprocess(command: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        output = (result.stdout or result.stderr).strip()
        return result.returncode == 0, output
    except Exception as exc:
        return False, f"{exc.__class__.__name__}: {exc}"


def _collect_gpu_info() -> dict[str, object]:
    success, output = _run_subprocess(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    raw_success, raw_output = _run_subprocess(["nvidia-smi"])
    gpu_entries: list[dict[str, str]] = []
    if success and output:
        for line in output.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 3:
                gpu_entries.append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "memory_total": parts[2],
                    }
                )
    return {
        "nvidia_smi_available": success or raw_success,
        "gpu_count": len(gpu_entries),
        "gpus": gpu_entries,
        "nvidia_smi_output_excerpt": raw_output[:1200] if raw_output else "",
    }


def _collect_torch_info() -> dict[str, object]:
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
        device_names = [str(torch.cuda.get_device_name(index)) for index in range(device_count)] if cuda_available else []
        cuda_version = getattr(torch.version, "cuda", None)
        return {
            "torch_installed": True,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "torch_cuda_available": cuda_available,
            "torch_cuda_version": cuda_version,
            "torch_cuda_device_count": device_count,
            "torch_cuda_device_names": device_names,
        }
    except Exception as exc:
        return {
            "torch_installed": False,
            "torch_error": f"{exc.__class__.__name__}: {exc}",
            "torch_cuda_available": False,
            "torch_cuda_device_count": 0,
            "torch_cuda_device_names": [],
        }


def collect_runtime_environment() -> dict[str, object]:
    gpu_info = _collect_gpu_info()
    torch_info = _collect_torch_info()
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version.split()[0],
        "gpu": gpu_info,
        "torch": torch_info,
        "stage_policy": {
            "step2_gpu_usage": "disabled_by_design",
            "reason": "Step 2 keeps CPU-friendly handcrafted speech/audio features and reserves GPU for downstream deep learning stages.",
            "recommended_gpu_stage": "step4_cnn_baseline",
        },
    }


def write_runtime_environment(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
