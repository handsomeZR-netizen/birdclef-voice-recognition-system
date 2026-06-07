from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Step3Config:
    project_root: Path
    artifacts_dir: Path
    tables_dir: Path
    figures_dir: Path
    progress_path: Path
    step2_tables_dir: Path
    random_seed: int = 2026
    n_splits: int = 5
    logistic_max_iter: int = 1500
    knn_neighbors: int = 7
    rf_estimators: int = 120
    rf_max_depth: int = 12
    top_bottom_plot_count: int = 10

    @classmethod
    def from_project_root(cls, project_root: Path) -> "Step3Config":
        project_root = project_root.resolve()
        artifacts_dir = project_root / "artifacts" / "step3"
        return cls(
            project_root=project_root,
            artifacts_dir=artifacts_dir,
            tables_dir=artifacts_dir / "tables",
            figures_dir=artifacts_dir / "figures",
            progress_path=project_root / "progress.md",
            step2_tables_dir=project_root / "artifacts" / "step2" / "tables",
        )

    def ensure_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
