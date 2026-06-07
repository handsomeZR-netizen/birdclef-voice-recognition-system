from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Step4Config:
    project_root: Path
    artifacts_dir: Path
    tables_dir: Path
    figures_dir: Path
    models_dir: Path
    cache_dir: Path
    progress_path: Path
    step2_tables_dir: Path
    step3_tables_dir: Path
    precompute_python: Path
    random_seed: int = 2026
    n_splits: int = 5
    sample_rate: int = 32000
    duration_seconds: float = 5.0
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    n_mels: int = 128
    f_min: int = 50
    f_max: int = 14000
    top_db: int = 80
    batch_size: int = 32
    max_epochs: int = 25
    early_stopping_patience: int = 5
    scheduler_patience: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    threshold: float = 0.5
    num_workers: int = 0
    top_bottom_plot_count: int = 10

    @classmethod
    def from_project_root(cls, project_root: Path) -> "Step4Config":
        project_root = project_root.resolve()
        artifacts_dir = project_root / "artifacts" / "step4"
        precompute_python = Path(
            os.environ.get(
                "BIRDCLEF_STEP4_PRECOMPUTE_PYTHON",
                r"C:\Users\86151\miniconda3\envs\smart_audio_hw\python.exe",
            )
        )
        return cls(
            project_root=project_root,
            artifacts_dir=artifacts_dir,
            tables_dir=artifacts_dir / "tables",
            figures_dir=artifacts_dir / "figures",
            models_dir=artifacts_dir / "models",
            cache_dir=artifacts_dir / "cache",
            progress_path=project_root / "progress.md",
            step2_tables_dir=project_root / "artifacts" / "step2" / "tables",
            step3_tables_dir=project_root / "artifacts" / "step3" / "tables",
            precompute_python=precompute_python,
        )

    @property
    def expected_audio_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_seconds))

    @property
    def mel_specs_path(self) -> Path:
        return self.cache_dir / "mel_spectrograms.npy"

    @property
    def label_array_path(self) -> Path:
        return self.cache_dir / "label_matrix.npy"

    @property
    def metadata_csv_path(self) -> Path:
        return self.tables_dir / "spectrogram_metadata.csv"

    @property
    def precompute_qc_path(self) -> Path:
        return self.tables_dir / "precompute_qc.json"

    @property
    def runtime_environment_path(self) -> Path:
        return self.tables_dir / "runtime_environment.json"

    @property
    def training_manifest_path(self) -> Path:
        return self.tables_dir / "training_manifest.json"

    @property
    def training_qc_path(self) -> Path:
        return self.tables_dir / "training_qc.json"

    @property
    def label_columns_path(self) -> Path:
        return self.models_dir / "label_columns.json"

    @property
    def model_config_path(self) -> Path:
        return self.models_dir / "model_config.json"

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
