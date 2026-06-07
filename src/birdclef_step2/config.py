from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Step2Config:
    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    tables_dir: Path
    progress_path: Path
    random_seed: int = 2026
    window_duration_seconds: float = 5.0
    audio_sample_rate: int = 32000
    n_fft: int = 2048
    hop_length: int = 512
    n_mfcc: int = 20
    n_mels: int = 128
    pitch_fmin: float = 65.0
    pitch_fmax: float = 4000.0
    near_silent_rms_threshold: float = 1e-4
    peak_prominence: float = 0.15
    spectral_contrast_bands: int = 7

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        data_dir_name: str = "birdclef-2026",
    ) -> "Step2Config":
        project_root = project_root.resolve()
        artifacts_dir = project_root / "artifacts" / "step2"
        return cls(
            project_root=project_root,
            data_dir=project_root / data_dir_name,
            artifacts_dir=artifacts_dir,
            tables_dir=artifacts_dir / "tables",
            progress_path=project_root / "progress.md",
        )

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
