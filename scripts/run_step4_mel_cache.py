from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from birdclef_step4.config import Step4Config  # noqa: E402
from birdclef_step4.precompute import run_precompute  # noqa: E402


def main() -> int:
    config = Step4Config.from_project_root(PROJECT_ROOT)
    config.ensure_directories()
    qc_payload = run_precompute(
        project_root=PROJECT_ROOT,
        step2_tables_dir=config.step2_tables_dir,
        metadata_csv_path=config.metadata_csv_path,
        mel_specs_path=config.mel_specs_path,
        label_array_path=config.label_array_path,
        precompute_qc_path=config.precompute_qc_path,
        sample_rate=config.sample_rate,
        duration_seconds=config.duration_seconds,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        n_mels=config.n_mels,
        f_min=config.f_min,
        f_max=config.f_max,
        top_db=config.top_db,
    )
    print("Step 4 mel cache completed.")
    print(f"Environment: {os.environ.get('CONDA_DEFAULT_ENV', Path(sys.executable).parent.name)}")
    print(f"Sample count: {qc_payload['sample_count']}")
    print(f"Metadata: {config.metadata_csv_path}")
    print(f"Mel cache: {config.mel_specs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
