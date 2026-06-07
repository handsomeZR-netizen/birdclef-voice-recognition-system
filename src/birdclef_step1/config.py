from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Step1Config:
    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    tables_dir: Path
    figures_dir: Path
    state_path: Path
    progress_path: Path
    random_seed: int = 2026
    top_n_labels: int = 15
    sample_plot_count: int = 3
    sample_duration_seconds: float = 12.0
    audio_sample_rate: int = 32000
    mel_bins: int = 128
    mel_hop_length: int = 512
    mel_n_fft: int = 2048

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        data_dir_name: str = "birdclef-2026",
    ) -> "Step1Config":
        project_root = project_root.resolve()
        artifacts_dir = project_root / "artifacts" / "step1"
        return cls(
            project_root=project_root,
            data_dir=project_root / data_dir_name,
            artifacts_dir=artifacts_dir,
            tables_dir=artifacts_dir / "tables",
            figures_dir=artifacts_dir / "figures",
            state_path=artifacts_dir / "progress_state.json",
            progress_path=project_root / "progress.md",
        )

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
