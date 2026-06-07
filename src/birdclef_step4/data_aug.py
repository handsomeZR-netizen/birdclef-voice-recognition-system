from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SpecAugmentedDataset(Dataset):
    """Log-Mel window dataset with SpecAugment applied on training samples only.

    Operates on the *normalized* spectrogram (range [0, 1]); masked regions
    are set to 0, which corresponds to the lowest dB bin (≈ silence).
    """

    def __init__(
        self,
        spectrograms: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        *,
        train: bool,
        freq_mask_param: int = 24,
        time_mask_param: int = 40,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        seed: int | None = None,
    ) -> None:
        self.spectrograms = spectrograms
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.train = bool(train)
        self.freq_mask_param = int(freq_mask_param)
        self.time_mask_param = int(time_mask_param)
        self.num_freq_masks = int(num_freq_masks)
        self.num_time_masks = int(num_time_masks)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def _spec_augment(self, spec: np.ndarray) -> np.ndarray:
        augmented = spec.copy()
        freq_dim, time_dim = augmented.shape
        for _ in range(self.num_freq_masks):
            f = int(self._rng.integers(0, self.freq_mask_param + 1))
            if f == 0 or f >= freq_dim:
                continue
            f0 = int(self._rng.integers(0, freq_dim - f + 1))
            augmented[f0 : f0 + f, :] = 0.0
        for _ in range(self.num_time_masks):
            t = int(self._rng.integers(0, self.time_mask_param + 1))
            if t == 0 or t >= time_dim:
                continue
            t0 = int(self._rng.integers(0, time_dim - t + 1))
            augmented[:, t0 : t0 + t] = 0.0
        return augmented

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        spec = self.spectrograms[index]
        spec = np.clip((spec + 80.0) / 80.0, 0.0, 1.0).astype(np.float32, copy=False)
        if self.train:
            spec = self._spec_augment(spec)
        spec = spec[None, :, :]
        label = self.labels[index].astype(np.float32, copy=False)
        return torch.from_numpy(spec), torch.from_numpy(label)
