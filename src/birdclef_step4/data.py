from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import Step4Config


class BirdCLEFWindowDataset(Dataset):
    def __init__(self, spectrograms: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> None:
        self.spectrograms = spectrograms
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        spectrogram = self.spectrograms[index]
        spectrogram = np.clip((spectrogram + 80.0) / 80.0, 0.0, 1.0).astype(np.float32, copy=False)
        spectrogram = spectrogram[None, :, :]
        label = self.labels[index].astype(np.float32, copy=False)
        return torch.from_numpy(spectrogram), torch.from_numpy(label)


def load_step4_dataset(
    config: Step4Config,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str], pd.DataFrame, dict[str, object]]:
    metadata_df = pd.read_csv(config.metadata_csv_path)
    spectrograms = np.load(config.mel_specs_path)
    labels = np.load(config.label_array_path)
    active_labels_df = pd.read_csv(config.step2_tables_dir / "active_labels.csv")

    with config.precompute_qc_path.open("r", encoding="utf-8") as handle:
        precompute_qc = json.load(handle)

    with config.step3_tables_dir.joinpath("training_qc.json").open("r", encoding="utf-8") as handle:
        step3_qc = json.load(handle)

    label_columns = [str(label) for label in precompute_qc["label_columns"]]

    if len(metadata_df) != int(spectrograms.shape[0]) or len(metadata_df) != int(labels.shape[0]):
        raise RuntimeError("Step 4 cached arrays and metadata are misaligned.")

    if metadata_df["window_id"].duplicated().any():
        raise RuntimeError("Step 4 metadata contains duplicate window_id values after deduplication.")

    dataset_info = {
        "sample_count": int(len(metadata_df)),
        "label_column_count": int(labels.shape[1]),
        "spectrogram_shape": [int(dim) for dim in spectrograms.shape[1:]],
        "step2_duplicate_rows_removed": int(precompute_qc["window_rows_raw"] - precompute_qc["window_rows_dedup"]),
        "step3_reference_sample_count": int(step3_qc["sample_count"]),
        "step3_reference_label_count": int(step3_qc["label_column_count"]),
    }
    return spectrograms, labels, metadata_df, label_columns, active_labels_df, dataset_info
