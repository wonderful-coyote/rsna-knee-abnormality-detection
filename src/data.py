"""Data access.

THE ADAPTER POINT
-----------------
`load_study_volume` is the one function that has to be written against the real
dataset, and it is deliberately the only one. Everything downstream of it works
on a plain float32 array of shape (slices, height, width), so the rest of the
pipeline can be built and tested before the data has finished downloading.

The exact on-disk layout (DICOM vs NIfTI, one series per study vs several,
folder naming) is not yet known in this repo: kaggle.com was unreachable from
the environment that scaffolded it. Open the Data tab, look at the tree, then
fill in the branch that matches and delete the ones that do not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# --- Tables ----------------------------------------------------------------
def load_train_table() -> pd.DataFrame:
    path = config.data_dir() / "train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the competition data first "
            f"(see docs/SETUP.md), or point config.LOCAL_INPUT at it."
        )
    return pd.read_csv(path)


def load_reports() -> pd.DataFrame | None:
    """Radiology reports, if they ship as a separate table.

    Reports are multilingual (roughly a dozen languages across 16 sites). Whether
    they are available at INFERENCE time or only for training is the single
    biggest open question for architecture: if they are train-only, the report
    branch can only be used for distillation or pseudo-labelling, never as a
    test-time input. Confirm on the Data tab before building around them.
    """
    for name in ("train_reports.csv", "reports.csv"):
        path = config.data_dir() / name
        if path.exists():
            return pd.read_csv(path)
    return None


# --- Volume loading (ADAPTER POINT) ----------------------------------------
def load_study_volume(study_id: str) -> np.ndarray:
    """Load one study as float32 (slices, height, width).

    Fill this in against the real layout. The two most likely shapes:

    DICOM series directory:
        import pydicom
        folder = config.data_dir() / "train_images" / str(study_id)
        slices = [pydicom.dcmread(p) for p in sorted(folder.glob("*.dcm"))]
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
        return np.stack([s.pixel_array for s in slices]).astype(np.float32)

    Pre-converted volume:
        return np.load(config.data_dir() / "volumes" / f"{study_id}.npy").astype(np.float32)

    Note the sort. DICOM filenames are not reliably in anatomical order, and a
    shuffled z-axis costs a 3-D model most of what it could learn.
    """
    raise NotImplementedError(
        "load_study_volume is the adapter point. See docs/COMPETITION.md and "
        "fill it in against the real data layout."
    )


# --- Volume preprocessing (pure, testable) ---------------------------------
def normalise_volume(volume: np.ndarray) -> np.ndarray:
    """Per-volume intensity normalisation to roughly zero mean, unit variance.

    MRI has no absolute intensity scale: the same tissue takes different raw
    values on different scanners, and this competition spans 16 sites. Per-volume
    normalisation is what stops the model learning the site instead of the knee.
    """
    volume = volume.astype(np.float32)
    lo, hi = np.percentile(volume, [0.5, 99.5])
    if hi <= lo:
        return np.zeros_like(volume)
    volume = np.clip(volume, lo, hi)
    volume = (volume - volume.mean()) / (volume.std() + 1e-6)
    return volume


def sample_slices(volume: np.ndarray, n_slices: int = config.SLICES_PER_SERIES) -> np.ndarray:
    """Resample the z-axis to a fixed count by evenly spaced index selection.

    Series length varies per site and per protocol, but the model needs a fixed
    shape. Even spacing keeps the anatomical span rather than the centre crop a
    naive middle-n would take, which matters because findings like a Baker's cyst
    sit at the posterior edge of the stack.
    """
    depth = volume.shape[0]
    if depth == 0:
        raise ValueError("empty volume")
    idx = np.linspace(0, depth - 1, num=n_slices).round().astype(int)
    return volume[idx]


def resize_slices(volume: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Nearest-neighbour in-plane resize, dependency-free.

    Adequate for a baseline. Swap for cv2.resize or torch.nn.functional.interpolate
    with bilinear sampling once the pipeline is real: nearest neighbour on MRI
    loses thin structures, and a meniscal tear is a thin structure.
    """
    _, height, width = volume.shape
    row_idx = np.linspace(0, height - 1, num=size).round().astype(int)
    col_idx = np.linspace(0, width - 1, num=size).round().astype(int)
    return volume[:, row_idx][:, :, col_idx]


def prepare_volume(
    volume: np.ndarray,
    n_slices: int = config.SLICES_PER_SERIES,
    size: int = config.IMAGE_SIZE,
) -> np.ndarray:
    """Full preprocessing chain, returning (n_slices, size, size) float32."""
    return resize_slices(sample_slices(normalise_volume(volume), n_slices), size)


# --- Cross-validation ------------------------------------------------------
def assign_folds(
    df: pd.DataFrame,
    labels: list[str],
    n_folds: int = config.N_FOLDS,
    seed: int = config.SEED,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Add a `fold` column using multilabel-stratified, optionally grouped splits.

    Two traps this guards against:

    1. A patient imaged twice must not appear in both train and validation, or CV
       reports a score the leaderboard will not reproduce. Pass `group_column`
       (patient id, if the data has one) to keep studies together.
    2. Plain KFold on twelve imbalanced labels can leave a rare label with zero
       positives in a fold, which makes its AUC undefined and the fold's macro
       score a different quantity from the leaderboard's.

    The implementation below stratifies on the rarest label present per study,
    which is a decent approximation without an extra dependency. If you add
    `iterative-stratification`, replace this with MultilabelStratifiedKFold.
    """
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    df = df.copy()
    prevalence = df[labels].mean()
    order = list(prevalence.sort_values().index)

    def rarest_positive(row) -> str:
        for label in order:
            if row[label] == 1:
                return label
        return "__none__"

    strata = df[labels].apply(rarest_positive, axis=1)

    df["fold"] = -1
    if group_column and group_column in df.columns:
        splitter = GroupKFold(n_splits=n_folds)
        splits = splitter.split(df, strata, groups=df[group_column])
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = splitter.split(df, strata)

    for fold, (_, valid_idx) in enumerate(splits):
        df.iloc[valid_idx, df.columns.get_loc("fold")] = fold

    if (df["fold"] == -1).any():
        raise RuntimeError("some rows were not assigned a fold")
    return df
