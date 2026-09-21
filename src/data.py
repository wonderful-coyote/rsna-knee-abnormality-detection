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


# --- Series selection ------------------------------------------------------
def load_series_table(split: str = "train") -> pd.DataFrame:
    """train_series.csv / test_series.csv.

    Columns: StudyInstanceUID, SeriesInstanceUID, Fluid_Sensitive,
    Fat_Suppression, Anatomical_Plane (Axial / Sagittal / Coronal).

    4,407 training studies hold 24,371 series, about 5.5 each, so something has
    to choose. Feeding every series of every study to the model is both
    unaffordable and unhelpful: the findings are plane-specific.
    """
    path = config.data_dir() / f"{split}_series.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return pd.read_csv(path)


# Where each finding is actually visible. Sagittal fluid-sensitive fat-
# suppressed sequences are the workhorse for meniscus, cruciate, effusion and
# contusion; coronal shows the collateral ligaments and tibiofemoral
# compartments; axial shows the patellofemoral joint and synovium.
PLANE_PREFERENCE = {
    "ACL": "Sagittal",
    "MCL": "Coronal",
    "Medial Meniscus": "Sagittal",
    "Lateral Meniscus": "Sagittal",
    "Medial OA": "Coronal",
    "Lateral OA": "Coronal",
    "PF OA": "Axial",
    "Effusion": "Axial",
    "Synovitis": "Axial",
    "Baker's": "Axial",
    "Contusion": "Coronal",
    "Fracture": "Coronal",
}


def select_series(
    series_table: pd.DataFrame,
    study_id: str,
    plane: str = "Sagittal",
    fluid_sensitive: bool | None = True,
    fat_suppression: bool | None = None,
) -> str | None:
    """Pick one SeriesInstanceUID for a study, or None if nothing matches.

    Preferences are relaxed rather than enforced: a study missing a fluid-
    sensitive sagittal series should still yield a volume. Returning None only
    when the study has no series at all keeps the dataset from developing holes
    that are invisible until the score is inexplicably low.
    """
    rows = series_table[series_table[config.ID_COLUMN] == study_id]
    if rows.empty:
        return None

    for constraint in (
        {"Anatomical_Plane": plane, "Fluid_Sensitive": fluid_sensitive,
         "Fat_Suppression": fat_suppression},
        {"Anatomical_Plane": plane, "Fluid_Sensitive": fluid_sensitive},
        {"Anatomical_Plane": plane},
        {},
    ):
        subset = rows
        for column, wanted in constraint.items():
            if wanted is None:
                continue
            value = int(wanted) if isinstance(wanted, bool) else wanted
            subset = subset[subset[column] == value]
        if not subset.empty:
            return str(subset.iloc[0][config.SERIES_COLUMN])

    return None


# --- Volume loading --------------------------------------------------------
# Real layout, confirmed 21 Sep 2026:
#   <split>_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm
def _dicom_paths(folder: Path) -> list[Path]:
    """Every DICOM directly inside a series folder.

    Tests the NAME, never `Path.suffix`. Every identifier here is a dotted UID
    like 1.2.826.0.1.3680043.8.498.1004..., so `suffix` returns the last dotted
    component of the UID rather than a file extension, and a suffix test silently
    matches nothing. The reconnaissance run showed exactly this: it reported
    series folders as having extensions like '.10543708582570884867685900269888836671'.
    """
    return sorted(p for p in folder.iterdir() if p.name.lower().endswith(".dcm"))


def _slice_position(dataset) -> float:
    """Position along the through-plane axis, for ordering slices.

    Projects ImagePositionPatient onto the slice normal, which is the cross
    product of the two direction cosines in ImageOrientationPatient.

    Sorting by ImagePositionPatient[2] (the z coordinate) is the obvious thing
    and is WRONG here: it only works for axial acquisitions. A sagittal series
    advances along x and a coronal one along y, so a z-sort leaves both in
    essentially arbitrary order. Most of this dataset is sagittal or coronal,
    and a shuffled through-plane axis fails silently: the volume still loads,
    the model still trains, it just cannot learn anything that depends on slice
    adjacency.
    """
    import numpy as _np

    try:
        orientation = [float(v) for v in dataset.ImageOrientationPatient]
        position = [float(v) for v in dataset.ImagePositionPatient]
        normal = _np.cross(orientation[:3], orientation[3:])
        return float(_np.dot(position, normal))
    except (AttributeError, IndexError, TypeError, ValueError):
        return float(getattr(dataset, "InstanceNumber", 0) or 0)


def load_series_volume(series_dir: Path) -> np.ndarray:
    """Load one series folder as float32 (slices, height, width)."""
    import pydicom

    paths = _dicom_paths(series_dir)
    if not paths:
        raise FileNotFoundError(f"no DICOM files in {series_dir}")

    slices = [pydicom.dcmread(str(p)) for p in paths]
    slices.sort(key=_slice_position)

    frames = []
    for dataset in slices:
        pixels = dataset.pixel_array.astype(np.float32)
        # Present on some scanners, absent on others. Applying it when it is
        # there keeps intensities comparable across the 16 contributing sites.
        slope = float(getattr(dataset, "RescaleSlope", 1) or 1)
        intercept = float(getattr(dataset, "RescaleIntercept", 0) or 0)
        frames.append(pixels * slope + intercept)

    shapes = {f.shape for f in frames}
    if len(shapes) > 1:
        # Mixed in-plane sizes inside one series happen. Keep the most common
        # shape rather than crashing or silently padding.
        from collections import Counter

        target = Counter(f.shape for f in frames).most_common(1)[0][0]
        frames = [f for f in frames if f.shape == target]

    return np.stack(frames)


def load_study_volume(
    study_id: str,
    split: str = "train",
    series_table: pd.DataFrame | None = None,
    plane: str = "Sagittal",
    fluid_sensitive: bool | None = True,
) -> np.ndarray:
    """Load one study as float32 (slices, height, width).

    Chooses a series via `select_series` when a series table is supplied, and
    otherwise falls back to the series folder with the most slices.
    """
    root = config.data_dir() / f"{split}_series" / str(study_id)
    if not root.exists():
        raise FileNotFoundError(f"no image folder for study {study_id} at {root}")

    series_id = None
    if series_table is not None:
        series_id = select_series(
            series_table, study_id, plane=plane, fluid_sensitive=fluid_sensitive
        )

    if series_id is not None and (root / series_id).exists():
        return load_series_volume(root / series_id)

    folders = [p for p in root.iterdir() if p.is_dir()]
    if not folders:
        raise FileNotFoundError(f"study {study_id} has no series folders")
    richest = max(folders, key=lambda p: len(_dicom_paths(p)))
    return load_series_volume(richest)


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
