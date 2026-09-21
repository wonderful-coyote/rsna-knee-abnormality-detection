"""Torch Dataset wrapping the adapter in data.py."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config, data


class KneeStudyDataset(Dataset):
    """One item per study: (volume, labels, study_id).

    `volume_loader` is injected rather than hardcoded so tests can pass a
    synthetic generator and the real pipeline can pass `data.load_study_volume`
    once it is implemented.
    """

    def __init__(
        self,
        frame,
        labels: list[str],
        volume_loader=None,
        n_slices: int = config.SLICES_PER_SERIES,
        image_size: int = config.IMAGE_SIZE,
        augment: bool = False,
    ):
        self.frame = frame.reset_index(drop=True)
        self.labels = labels
        self.volume_loader = volume_loader or data.load_study_volume
        self.n_slices = n_slices
        self.image_size = image_size
        self.augment = augment
        self.id_column = config.resolve_id_column(self.frame)

    def __len__(self) -> int:
        return len(self.frame)

    def _augment(self, volume: np.ndarray) -> np.ndarray:
        # Left/right flip only. Knee MRI is laterality-specific, so a horizontal
        # flip turns a left knee into a right one: fine when the labels do not
        # encode side, wrong the moment they do. Check before enabling.
        if np.random.rand() < 0.5:
            volume = volume[:, :, ::-1]
        # Small intensity jitter stands in for scanner-to-scanner variation.
        volume = volume * np.random.uniform(0.9, 1.1)
        return np.ascontiguousarray(volume)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        study_id = row[self.id_column]

        volume = self.volume_loader(study_id)
        volume = data.prepare_volume(volume, self.n_slices, self.image_size)
        if self.augment:
            volume = self._augment(volume)

        targets = row[self.labels].to_numpy(dtype=np.float32)

        return (
            torch.from_numpy(volume.astype(np.float32)),
            torch.from_numpy(targets),
            str(study_id),
        )


def compute_pos_weight(frame, labels: list[str]) -> torch.Tensor:
    """neg/pos ratio per label, for BCEWithLogitsLoss.

    Clamped at 50 because a label with a handful of positives otherwise produces
    a weight large enough to make the loss for that label dominate every batch
    it appears in, and the model collapses to predicting it everywhere.
    """
    positives = frame[labels].sum().to_numpy(dtype=np.float32)
    negatives = len(frame) - positives
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(positives > 0, negatives / np.maximum(positives, 1), 1.0)
    return torch.from_numpy(np.clip(weight, 1.0, 50.0).astype(np.float32))
