"""Volume loading against the real directory layout.

    <split>_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm

Every identifier is a dotted UID, which breaks two habits at once: `Path.suffix`
stops meaning "file extension", and `ImagePositionPatient[2]` stops meaning
"slice order". Both fail silently, so both are tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from src import config  # noqa: E402
from src.data import (  # noqa: E402
    _dicom_paths,
    load_series_volume,
    select_series,
)

# Invented identifiers with the shape of the real ones: dotted, 64 characters.
STUDY = "1.2.826.0.1.3680043.8.498." + "11111222223333344444555556666677777888"
SERIES = "1.2.826.0.1.3680043.8.498." + "99999888887777766666555554444433333222"

# Sagittal: rows run anterior-posterior, columns run superior-inferior, so the
# through-plane axis is X. A z-sort is meaningless for this orientation, which
# is the point of the ordering test below.
SAGITTAL = [0, 1, 0, 0, 0, -1]


def _write_slice(path, x, value, rows=8, cols=8, orientation=SAGITTAL):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.ImageOrientationPatient = orientation
    # z is CONSTANT; only x varies. Sorting on z therefore cannot order these.
    ds.ImagePositionPatient = [float(x), 0.0, 42.0]
    ds.Rows, ds.Columns = rows, cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((rows, cols), value, dtype=np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


@pytest.fixture
def series_dir(tmp_path):
    """Five slices, written in an order that does not match their position."""
    folder = tmp_path / "train_series" / STUDY / SERIES
    folder.mkdir(parents=True)
    for written_order, (x, value) in enumerate([(4, 40), (0, 0), (3, 30), (1, 10), (2, 20)]):
        _write_slice(folder / f"{generate_uid()}.dcm", x=x, value=value)
    return folder


def test_dicom_paths_finds_files_despite_dotted_uids(series_dir):
    """`Path.suffix` on a dotted UID returns a UID fragment, not '.dcm'."""
    from pathlib import Path

    assert len(_dicom_paths(series_dir)) == 5

    sample = _dicom_paths(series_dir)[0]
    assert sample.suffix == ".dcm"
    # But the containing directory's "suffix" is nonsense, which is what breaks
    # naive extension logic applied one level up.
    assert Path(SERIES).suffix != ""
    assert not Path(SERIES).suffix == ".dcm"


def test_slices_are_ordered_by_through_plane_position_not_z(series_dir):
    """The ordering test that matters.

    Every slice shares z=42, so an ImagePositionPatient[2] sort leaves them in
    whatever order the filesystem returned. Projecting onto the slice normal
    recovers the true order, and the planted intensities make it checkable.
    """
    volume = load_series_volume(series_dir)
    assert volume.shape == (5, 8, 8)

    per_slice = [float(v[0, 0]) for v in volume]
    assert per_slice == sorted(per_slice) or per_slice == sorted(per_slice, reverse=True), (
        f"slices are not monotonically ordered: {per_slice}"
    )
    assert set(per_slice) == {0.0, 10.0, 20.0, 30.0, 40.0}


def test_mixed_in_plane_shapes_keep_the_majority(tmp_path):
    folder = tmp_path / "s" / "x"
    folder.mkdir(parents=True)
    for i in range(4):
        _write_slice(folder / f"{generate_uid()}.dcm", x=i, value=i, rows=8, cols=8)
    _write_slice(folder / f"{generate_uid()}.dcm", x=9, value=9, rows=16, cols=16)

    volume = load_series_volume(folder)
    assert volume.shape == (4, 8, 8), "odd-sized slice should be dropped, not crash"


def test_empty_series_folder_raises_clearly(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        load_series_volume(folder)


# --- Series selection ------------------------------------------------------
@pytest.fixture
def series_table():
    return pd.DataFrame(
        {
            config.ID_COLUMN: [STUDY] * 4 + ["OTHER"],
            config.SERIES_COLUMN: ["sag_fs", "sag_plain", "cor_fs", "ax_plain", "elsewhere"],
            "Fluid_Sensitive": [1, 0, 1, 0, 1],
            "Fat_Suppression": [1, 0, 1, 0, 1],
            "Anatomical_Plane": ["Sagittal", "Sagittal", "Coronal", "Axial", "Sagittal"],
        }
    )


def test_selects_the_requested_plane_and_weighting(series_table):
    assert select_series(series_table, STUDY, plane="Sagittal", fluid_sensitive=True) == "sag_fs"
    assert select_series(series_table, STUDY, plane="Coronal", fluid_sensitive=True) == "cor_fs"


def test_relaxes_rather_than_returning_nothing(series_table):
    """A study with no fluid-sensitive axial series must still yield a series.

    Returning None here would put holes in the dataset that only show up as an
    unexplained score.
    """
    assert select_series(series_table, STUDY, plane="Axial", fluid_sensitive=True) == "ax_plain"


def test_falls_back_across_planes_when_the_plane_is_absent(series_table):
    table = series_table[series_table["Anatomical_Plane"] != "Sagittal"]
    chosen = select_series(table, STUDY, plane="Sagittal", fluid_sensitive=True)
    assert chosen in {"cor_fs", "ax_plain"}


def test_unknown_study_returns_none(series_table):
    assert select_series(series_table, "NOT-A-STUDY") is None
