"""The image-model notebooks: kaggle/preprocess_images.py, train_image_model.py,
make_submission.py.

Three things are pinned here:

1. The shared blocks have not drifted. Preprocessing and submission must read
   DICOMs identically, and training and submission must build the same network.
   Each is pasted into two files, so a test compares the copies.
2. The geometry is right: slice order, in-plane flips and left-knee mirroring
   do what their comments claim, on scanners that describe the same knee in
   opposite directions.
3. The three scripts run end to end, in order, on a synthetic DICOM mount laid
   out like the competition's, and the submission has the right shape.

The DICOMs are synthetic. Rule 2.4.b forbids redistributing competition data.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom")
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("torchvision")

KAGGLE = Path(__file__).resolve().parent.parent / "kaggle"
PREPROCESS = KAGGLE / "preprocess_images.py"
TRAIN = KAGGLE / "train_image_model.py"
SUBMIT = KAGGLE / "make_submission.py"
WINDOWS = KAGGLE / "train_windows.py"

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
ID = "StudyInstanceUID"


def block(path, name):
    text = path.read_text()
    match = re.search(rf"# ==== SHARED BLOCK: {name} =+\n.*?# ==== END SHARED BLOCK: {name} =+\n",
                      text, re.S)
    assert match, f"shared block '{name}' not found in {path.name}"
    return match.group(0)


def load_block(path, name):
    namespace: dict = {}
    exec(compile(block(path, name), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.fixture(scope="module")
def vol():
    return load_block(PREPROCESS, "volume")


@pytest.fixture(scope="module")
def mdl():
    return load_block(TRAIN, "model")


# --- 1. drift ----------------------------------------------------------------
def test_volume_block_identical_in_preprocess_and_submission():
    assert block(PREPROCESS, "volume") == block(SUBMIT, "volume")


def test_model_block_identical_in_train_and_submission():
    assert block(TRAIN, "model") == block(SUBMIT, "model") == block(WINDOWS, "model")


def test_label_lists_agree_with_the_labels_script(mdl):
    source = (KAGGLE / "labels_from_reports.py").read_text()
    labels_ns: dict = {}
    exec(re.search(r"LABELS = \[.*?\]", source, re.S).group(0), labels_ns)
    assert mdl.LABELS == labels_ns["LABELS"] == LABELS


@pytest.mark.parametrize("path", [KAGGLE / "labels_from_reports.py", PREPROCESS, TRAIN, SUBMIT,
                                  KAGGLE / "04_inspect_series.py",
                                  KAGGLE / "05_check_laterality.py", KAGGLE / "06_check_crop.py", KAGGLE / "07_compare_oof.py",
                                  KAGGLE / "08_meta_and_stack.py",
                                  WINDOWS])
def test_every_script_prints_its_version(path):
    # The user once ran a stale copy from an old browser tab. The first line of
    # output now says which version ran.
    text = path.read_text()
    assert re.search(r'^SCRIPT_VERSION = "', text, re.M)
    assert "print(SCRIPT_VERSION)" in text


def test_submission_starts_its_workers_after_defining_their_function():
    # Each worker process is a copy of the program at the moment the pool
    # starts. Started before `work` existed, the workers could not find it,
    # died, and the run waited forever: on Kaggle that burns the 9-hour limit.
    source = SUBMIT.read_text()
    assert source.index("\ndef work(") < source.index("Pool(WORKERS)")
    assert source.index("SERIES_BY_STUDY = ") < source.index("Pool(WORKERS)")


# --- synthetic DICOM writer -----------------------------------------------------
def write_dicom(path, pixels, row, col, position, laterality="", description="",
                instance=1, spacing=(0.5, 0.5)):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.ImageOrientationPatient = [*map(float, row), *map(float, col)]
    ds.ImagePositionPatient = [float(v) for v in position]
    ds.InstanceNumber = instance
    if spacing is not None:
        ds.PixelSpacing = [float(spacing[0]), float(spacing[1])]
    if laterality:
        ds.Laterality = laterality
    ds.SeriesDescription = description
    ds.PixelData = pixels.astype(np.int16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


PLANE_GEOMETRY = {
    # row cosine, column cosine, stacking axis
    "Sagittal": ((0, 1, 0), (0, 0, -1), 0),
    "Coronal": ((1, 0, 0), (0, 0, -1), 1),
    "Axial": ((1, 0, 0), (0, 1, 0), 2),
}


def write_series(folder, plane, n=6, size=24, seed=0, laterality="", description="",
                 bright=False, reverse_files=False, flip_row=False, offset_x=0.0, geometry=None,
                 tilt=0.0, off_centre=False):
    # geometry: write the slices as THAT plane whatever the folder is labelled,
    # the way a series with a wrong CSV label looks. tilt: degrees the plane is
    # turned, as an oblique stack (e.g. along the ACL) is.
    row, col, axis = PLANE_GEOMETRY[geometry or plane]
    if tilt:
        a = np.radians(tilt)
        row = tuple(np.array(row, float) * np.cos(a) + np.cross(col, row) * np.sin(a))
    if flip_row:
        row = tuple(-v for v in row)
    order = range(n)[::-1] if reverse_files else range(n)
    for file_index, k in enumerate(order):
        # Pixels depend on the slice's POSITION, not on file order, so a
        # series written in reverse holds the same anatomy.
        pixels = np.random.default_rng((seed, k)).integers(-50, 400, (size, size))
        pixels[:, :3] = 2000 if bright else pixels[:, :3]
        if off_centre:                  # tissue only in the right third: its centre is not the image's
            pixels[:, : 2 * size // 3] = -50
        position = [0.0, 0.0, 0.0]
        position[axis] = 4.0 * k
        position[0] += offset_x
        write_dicom(folder / f"1.2.3.{file_index}.dcm", pixels, row, col, position,
                    laterality=laterality, description=description, instance=file_index)


# --- 2. geometry -------------------------------------------------------------------
def fake_header(row, col, position):
    return SimpleNamespace(ImageOrientationPatient=[*row, *col], ImagePositionPatient=position)


def test_stack_order_ignores_which_way_the_scanner_points_the_normal(vol):
    # Two scanners describe the same sagittal stack with opposite normals.
    # Sorting along the normal would reverse one of them; sorting on the raw
    # x coordinate gives both the same order.
    a = [fake_header((0, 1, 0), (0, 0, -1), [x, 0, 0]) for x in (8, -4, 0)]
    b = [fake_header((0, -1, 0), (0, 0, -1), [x, 0, 0]) for x in (8, -4, 0)]
    order_a = sorted(range(3), key=lambda i: vol._stack_position(a[i]))
    order_b = sorted(range(3), key=lambda i: vol._stack_position(b[i]))
    assert order_a == order_b == [1, 2, 0]


def test_slices_are_sorted_by_position_not_by_filename(vol, tmp_path):
    write_series(tmp_path / "s", "Axial", n=5, reverse_files=True)
    volume, *_ = vol.load_series(tmp_path / "s", n_slices=5, size=24)
    forward_dir = tmp_path / "f"
    write_series(forward_dir, "Axial", n=5)
    forward, *_ = vol.load_series(forward_dir, n_slices=5, size=24)
    np.testing.assert_array_equal(volume, forward)


def test_image_flipped_when_row_cosine_points_negative(vol, tmp_path):
    write_series(tmp_path / "pos", "Coronal", bright=True)
    write_series(tmp_path / "neg", "Coronal", bright=True, flip_row=True)
    positive, *_ = vol.load_series(tmp_path / "pos", 4, 24)
    negative, *_ = vol.load_series(tmp_path / "neg", 4, 24)
    assert positive[:, :, :3].mean() > 200            # bright stripe stays on the left
    assert negative[:, :, -3:].mean() > 200           # flipped onto the right
    np.testing.assert_array_equal(positive, negative[:, :, ::-1])


def test_output_is_uint8_of_the_requested_shape(vol, tmp_path):
    write_series(tmp_path / "s", "Sagittal", n=9, size=30)
    volume, *_ = vol.load_series(tmp_path / "s", n_slices=4, size=16)
    assert volume.dtype == np.uint8 and volume.shape == (4, 16, 16)


@pytest.mark.parametrize("x,expected", [(-76.0, "R"), (78.5, "L"), (5.0, "U"), (-19.9, "U"),
                                        (None, "U"), (float("nan"), "U")])
def test_side_from_position(vol, x, expected):
    # DICOM x runs towards the patient's LEFT; right knees sit at negative x.
    assert vol.side_from_position(x) == expected


def test_centre_x_is_the_image_centre_not_its_corner(vol, tmp_path):
    # An axial image whose rows run along x: the corner is at x = -100, the
    # image is 24 px of 0.5 mm, so its centre is 11.5 px * 0.5 mm further on.
    write_series(tmp_path / "s", "Axial", n=3, offset_x=-100.0)
    _, _, centre_x = vol.load_series(tmp_path / "s", 3, 24)
    assert centre_x == pytest.approx(-100.0 + 11.5 * 0.5)


def _study(root, study, laterality, offset_x):
    comp = root / "comp"
    rows = []
    for p, plane in enumerate(("Sagittal", "Coronal", "Axial")):
        series = f"{study}.{p}"
        write_series(comp / "train_series" / study / series, plane, n=3,
                     laterality=laterality, offset_x=offset_x)
        rows.append({ID: study, "SeriesInstanceUID": series, "Fluid_Sensitive": 1,
                     "Anatomical_Plane": plane})
    return comp, pd.DataFrame(rows)


def test_position_decides_when_nothing_is_written(vol, tmp_path):
    comp, table = _study(tmp_path, "9.1", "", -80.0)
    _, meta = vol.prepare_study(comp, "train", "9.1", table, 3, 24)
    assert (meta["laterality"], meta["laterality_source"]) == ("R", "position")


def test_written_side_beats_position_and_both_are_kept(vol, tmp_path):
    # When they disagree the written side wins, and the position verdict is
    # still recorded so the preprocess report can count disagreements.
    comp, table = _study(tmp_path, "9.2", "L", -80.0)
    _, meta = vol.prepare_study(comp, "train", "9.2", table, 3, 24)
    assert (meta["laterality"], meta["laterality_source"]) == ("L", "Laterality")
    assert meta["position_side"] == "R"


def test_near_the_centre_stays_unknown(vol, tmp_path):
    comp, table = _study(tmp_path, "9.3", "", -3.0)
    _, meta = vol.prepare_study(comp, "train", "9.3", table, 3, 24)
    assert meta["laterality"] == "U"


@pytest.mark.parametrize(
    "tags,description,expected",
    [
        ({"Laterality": "L"}, "", ("L", "Laterality")),
        ({"ImageLaterality": "R"}, "SAG PD FS LEFT", ("R", "ImageLaterality")),
        ({}, "COR T1 RIGHT KNEE", ("R", "description")),
        ({}, "Knie links PD", ("L", "description")),
        ({}, "SAG T2 FS", ("U", "unknown")),          # "sag" is sagittal, not Turkish "right"
        ({}, "right vs left comparison", ("U", "conflict")),
        ({}, "BRIGHT", ("U", "unknown")),              # "right" inside a word is not a side
    ],
)
def test_detect_laterality(vol, tags, description, expected):
    ds = SimpleNamespace(SeriesDescription=description, **tags)
    assert vol.detect_laterality(ds) == expected


def test_canonicalise_mirrors_only_left_knees(mdl):
    volume = np.arange(3 * 4 * 5 * 6, dtype=np.uint8).reshape(3, 4, 5, 6)
    assert mdl.canonicalise(volume, "R") is volume
    assert mdl.canonicalise(volume, "U") is volume
    left = mdl.canonicalise(volume, "L")
    np.testing.assert_array_equal(left[0], volume[0][::-1])
    np.testing.assert_array_equal(left[1], volume[1][:, :, ::-1])
    np.testing.assert_array_equal(left[2], volume[2][:, :, ::-1])
    np.testing.assert_array_equal(mdl.canonicalise(left, "L"), volume)   # mirroring twice undoes it


@pytest.mark.parametrize("mask", [[True, True, True], [True, False, False], [False, False, False]])
def test_kneenet_output_finite_with_missing_planes(mdl, mask):
    torch.manual_seed(0)
    model = mdl.KneeNet(len(LABELS), pretrained=False).eval()
    x = torch.randint(0, 255, (2, 3, 3, 32, 32), dtype=torch.uint8)
    with torch.no_grad():
        out = model(x, torch.tensor([mask, mask]))
    assert out.shape == (2, len(LABELS)) and torch.isfinite(out).all()


def test_missing_plane_pixels_cannot_change_the_output(mdl):
    # A plane marked missing must be ignored completely, whatever it contains.
    torch.manual_seed(0)
    model = mdl.KneeNet(len(LABELS), pretrained=False).eval()
    x = torch.randint(0, 255, (1, 3, 3, 32, 32), dtype=torch.uint8)
    y = x.clone()
    y[:, 2] = 255 - y[:, 2]
    mask = torch.tensor([[True, True, False]])
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), model(y, mask))


# --- 2b. v4: physical grid, crop around the knee, second series ---------------------
V3_COMMIT = "8f47fd3"      # the last commit whose preprocess_images.py is v3


def write_phantom(folder, spacing, fov_mm, disk_mm=30.0, centre_mm=(0.0, 0.0), n=4,
                  write_spacing=True):
    """An axial series showing a bright disk on a dark background.

    The disk's size and place are given in MILLIMETRES, so series written at
    different pixel sizes show the same object, as two scanners would.
    """
    pixels_across = int(round(fov_mm / spacing))
    grid = (np.arange(pixels_across) + 0.5) * spacing - fov_mm / 2
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    disk = ((yy - centre_mm[0]) ** 2 + (xx - centre_mm[1]) ** 2) <= (disk_mm / 2) ** 2
    image = np.where(disk, 1000, 20).astype(np.int16)
    for k in range(n):
        write_dicom(folder / f"1.2.{k}.dcm", image, (1, 0, 0), (0, 1, 0), [0.0, 0.0, 4.0 * k],
                    instance=k, spacing=(spacing, spacing) if write_spacing else None)


def bright_extent(volume):
    """(height, width, centre row, centre col) of the bright region of the middle slice."""
    ys, xs = np.nonzero(volume[len(volume) // 2] > 127)
    return np.ptp(ys) + 1, np.ptp(xs) + 1, ys.mean(), xs.mean()


def test_crop_off_is_pixel_identical_to_v3(vol, tmp_path):
    # Every model up to the 0.886 submission was trained on v3 images, and the
    # submission script now shares this block. With crop_mm=None the output
    # must not change by a single pixel, compared against v3's own code.
    try:
        v3_source = subprocess.run(["git", "show", f"{V3_COMMIT}:kaggle/preprocess_images.py"],
                                   cwd=KAGGLE.parent, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history with the v3 script is not available")
    namespace: dict = {}
    exec(re.search(r"# ==== SHARED BLOCK: volume =+\n.*?# ==== END SHARED BLOCK: volume =+\n",
                   v3_source, re.S).group(0), namespace)
    write_series(tmp_path / "s", "Coronal", n=9, size=30, flip_row=True, bright=True)
    old, *_ = namespace["load_series"](tmp_path / "s", 5, 16)
    new, *_ = vol.load_series(tmp_path / "s", 5, 16)
    np.testing.assert_array_equal(old, new)


def test_same_knee_same_size_whatever_the_scanner(vol, tmp_path):
    # One disk, 30 mm across, scanned at 0.5 mm and at 0.25 mm per pixel, with
    # different fields of view. On the fixed grid (100 mm in 64 px) it must be
    # the same size: 30 / (100 / 64) = 19.2 pixels.
    write_phantom(tmp_path / "coarse", spacing=0.5, fov_mm=120)
    write_phantom(tmp_path / "fine", spacing=0.25, fov_mm=180)
    coarse, *_ = vol.load_series(tmp_path / "coarse", 4, 64, crop_mm=100)
    fine, *_ = vol.load_series(tmp_path / "fine", 4, 64, crop_mm=100)
    for volume in (coarse, fine):
        height, width, *_ = bright_extent(volume)
        assert abs(height - 19.2) <= 1.5 and abs(width - 19.2) <= 1.5
    assert np.abs(coarse.astype(int) - fine.astype(int)).mean() < 8


def test_whole_image_mode_does_not_keep_the_scale(vol, tmp_path):
    # The reason for v4, measured: shrinking whole images makes the same disk
    # a different size on each scanner.
    write_phantom(tmp_path / "small", spacing=0.5, fov_mm=100)
    write_phantom(tmp_path / "large", spacing=0.5, fov_mm=200)
    small, *_ = vol.load_series(tmp_path / "small", 4, 64)
    large, *_ = vol.load_series(tmp_path / "large", 4, 64)
    assert bright_extent(small)[0] > 1.7 * bright_extent(large)[0]


def test_crop_is_centred_on_the_knee(vol, tmp_path):
    # The disk sits 40 mm off-centre in a 200 mm view; the 100 mm window must
    # follow it rather than cut it off.
    write_phantom(tmp_path / "s", spacing=0.5, fov_mm=200, disk_mm=40, centre_mm=(40.0, -40.0))
    volume, *_ = vol.load_series(tmp_path / "s", 4, 64, crop_mm=100)
    height, width, cy, cx = bright_extent(volume)
    assert abs(cy - 31.5) <= 2 and abs(cx - 31.5) <= 2
    assert abs(height - 40 * 64 / 100) <= 2


def test_small_field_of_view_is_padded_not_stretched(vol, tmp_path):
    # A 50 mm view inside a 100 mm window fills the middle half; the rest is zero.
    write_phantom(tmp_path / "s", spacing=0.5, fov_mm=50, disk_mm=20)
    volume, *_ = vol.load_series(tmp_path / "s", 4, 64, crop_mm=100)
    assert volume.shape == (4, 64, 64)
    assert (volume[:, :, :15] == 0).all() and (volume[:, :, -15:] == 0).all()
    assert abs(bright_extent(volume)[0] - 20 * 64 / 100) <= 1.5


def test_missing_pixel_spacing_falls_back_to_the_whole_image(vol, tmp_path):
    write_phantom(tmp_path / "s", spacing=0.5, fov_mm=100, write_spacing=False)
    cropped, *_ = vol.load_series(tmp_path / "s", 4, 64, crop_mm=100)
    whole, *_ = vol.load_series(tmp_path / "s", 4, 64)
    np.testing.assert_array_equal(cropped, whole)


def _series_table(kinds):
    """One plane's series: kinds like "FN" = one fluid-sensitive, one not."""
    return pd.DataFrame([{ID: "1", "SeriesInstanceUID": f"s{i}{k}", "Anatomical_Plane": "Sagittal",
                          "Fluid_Sensitive": int(k == "F")} for i, k in enumerate(kinds)],
                        columns=[ID, "SeriesInstanceUID", "Anatomical_Plane", "Fluid_Sensitive"])


@pytest.mark.parametrize("kinds,primary,secondary", [
    ("FN", ["s0F", "s1N"], ["s1N"]),                  # the usual case: one of each
    ("NF", ["s1F", "s0N"], ["s0N"]),                  # order in the table does not matter
    ("FF", ["s0F", "s1F"], []),                       # no second kind: secondary stays empty
    ("N", ["s0N"], []),                               # primary took the only series
    ("NN", ["s0N", "s1N"], ["s1N"]),                  # never the series primary took
    ("", [], []),
])
def test_series_groups_never_repeat_primarys_choice(vol, kinds, primary, secondary):
    table = _series_table(kinds)
    assert vol.candidate_series(table, "Sagittal", "primary") == primary
    assert vol.candidate_series(table, "Sagittal", "secondary") == secondary
    assert vol.candidate_series(table, "Sagittal") == primary       # default is primary


def test_prepare_study_records_the_scanners_field_of_view(vol, tmp_path):
    comp, table = _study(tmp_path, "9.4", "R", 0.0)
    _, meta = vol.prepare_study(comp, "train", "9.4", table, 3, 24, crop_mm=12)
    assert meta["Sagittal_fov_mm"] == 12.0 and meta["Sagittal_pixel_mm"] == 0.5


def test_preprocess_refuses_a_cache_over_the_output_limit(tmp_path):
    # Found out before 40 minutes of work, not after.
    inputs = tmp_path / "input"
    make_competition(inputs, n_train=2, n_test=1)
    source = configure(PREPROCESS.read_text(), {"SIZE = 336 ": "SIZE = 400 "})
    path = tmp_path / "pre.py"
    path.write_text(source)
    result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300,
                            env={**os.environ, "KNEE_INPUT_ROOT": str(inputs),
                                 "KNEE_WORKING": str(tmp_path)})
    assert result.returncode != 0 and "over the 19.0 GB limit" in result.stderr
    assert not (tmp_path / "cache_images.npy").exists()


# --- 2c. v5: a series whose CSV plane label is wrong ------------------------------
def _rotated(plane, degrees):
    """The plane's (row, col) turned about the axis in its image, as a tilted scan is."""
    row, col, _ = PLANE_GEOMETRY[plane]
    a = np.radians(degrees)
    row = np.array(row, float) * np.cos(a) + np.cross(col, row) * np.sin(a)
    return SimpleNamespace(ImageOrientationPatient=[*row, *col])


@pytest.mark.parametrize("plane", ["Sagittal", "Coronal", "Axial"])
def test_plane_from_orientation(vol, plane):
    row, col, _ = PLANE_GEOMETRY[plane]
    assert vol.plane_from_orientation(SimpleNamespace(ImageOrientationPatient=[*row, *col])) == plane
    # knee planes are routinely tilted 10-20 degrees: still the same plane
    assert vol.plane_from_orientation(_rotated(plane, 20)) == plane
    # halfway between two planes the geometry cannot overrule a label
    assert vol.plane_from_orientation(_rotated(plane, 45)) is None


def test_plane_from_orientation_without_geometry(vol):
    assert vol.plane_from_orientation(SimpleNamespace()) is None


def _mislabelled_study(root, second_is_coronal=True):
    """A study whose first 'Coronal' series is really axial, as in the v4 preview."""
    comp = root / "comp"
    rows = []
    for name, plane, fluid, geometry in (
            ("s", "Sagittal", 1, None), ("a", "Axial", 1, None),
            ("c1", "Coronal", 1, "Axial"),                 # labelled coronal, really axial
            *((("c2", "Coronal", 0, None),) if second_is_coronal else ())):
        write_series(comp / "train_series" / "7.1" / name, plane, n=3, geometry=geometry,
                     seed=len(rows), laterality="R")
        rows.append({ID: "7.1", "SeriesInstanceUID": name, "Fluid_Sensitive": fluid,
                     "Anatomical_Plane": plane})
    return comp, pd.DataFrame(rows)


def test_mislabelled_series_is_skipped_for_the_next_one(vol, tmp_path):
    comp, table = _mislabelled_study(tmp_path)
    volume, meta = vol.prepare_study(comp, "train", "7.1", table, 3, 24, use_geometry=True)
    right, *_ = vol.load_series(comp / "train_series" / "7.1" / "c2", 3, 24)
    np.testing.assert_array_equal(volume[1], right)
    assert meta["plane_mismatch"] == "Coronal>Axial;" and meta["planes"] == 7


def test_mislabelled_series_alone_leaves_the_slot_empty(vol, tmp_path):
    # Missing is better than wrong: the model can ignore a missing plane, but
    # an axial image in the coronal slot would be read as coronal anatomy.
    comp, table = _mislabelled_study(tmp_path, second_is_coronal=False)
    volume, meta = vol.prepare_study(comp, "train", "7.1", table, 3, 24, use_geometry=True)
    assert meta["planes"] == 0b101 and not volume[1].any()
    assert meta["plane_mismatch"] == "Coronal>Axial;" and meta["error"] == ""


def test_plane_check_off_keeps_the_old_choice(vol, tmp_path):
    # The 0.886 model was trained without the check; its submission must
    # prepare test studies the same way, mislabelled series included.
    comp, table = _mislabelled_study(tmp_path)
    volume, meta = vol.prepare_study(comp, "train", "7.1", table, 3, 24)
    wrong, *_ = vol.load_series(comp / "train_series" / "7.1" / "c1", 3, 24)
    np.testing.assert_array_equal(volume[1], wrong)
    assert meta["plane_mismatch"] == ""


@pytest.mark.slow
def test_preprocess_report_counts_wrong_plane_labels(tmp_path):
    inputs = tmp_path / "input"
    comp = make_competition(inputs, n_train=2, n_test=1)
    # Study 0's fat-suppressed "Coronal" series is rewritten as an axial stack.
    folder = comp / "train_series" / "1.9.False.0" / "1.9.False.0.1.1"
    for f in folder.iterdir():
        f.unlink()
    write_series(folder, "Coronal", n=5, geometry="Axial")
    out = run(PREPROCESS, configure(PREPROCESS.read_text(), {
        "LIMIT = 50 ": "LIMIT = None ", "N_SLICES = 18 ": "N_SLICES = 4 ", 'CACHE_PLANES = ("Sagittal", "Coronal")': 'CACHE_PLANES = ("Sagittal", "Coronal", "Axial")', 
        "SIZE = 336 ": "SIZE = 32 ", "CROP_MM = 140 ": "CROP_MM = 12 ", "WORKERS = 4 ": "WORKERS = 2 "}),
        {**os.environ, "KNEE_INPUT_ROOT": str(inputs), "KNEE_WORKING": str(tmp_path)}, tmp_path)
    assert "PLANE LABEL WRONG (CSV says one plane, the images another): 1 studies" in out
    assert re.search(r"labelled Coronal\s+but really Axial\s+1 series\s+\(0 of those studies", out)
    index = pd.read_csv(tmp_path / "cache_index.csv")
    assert index.loc[0, "planes"] == 7               # the plain coronal series took the slot


# --- 2d. v6: a standard series before an oblique one ----------------------------------
@pytest.mark.parametrize("plane", ["Sagittal", "Coronal", "Axial"])
def test_tilt_degrees(vol, plane):
    row, col, _ = PLANE_GEOMETRY[plane]
    assert vol.tilt_degrees(SimpleNamespace(ImageOrientationPatient=[*row, *col]), plane) == pytest.approx(0)
    assert vol.tilt_degrees(_rotated(plane, 33), plane) == pytest.approx(33, abs=0.01)
    assert vol.tilt_degrees(SimpleNamespace(), plane) is None


@pytest.mark.parametrize("kinds,tilted,primary,secondary", [
    ("FF", {"s0F"}, ["s1F", "s0F"], []),              # the ACL oblique listed first goes last
    ("FFN", {"s0F", "s1F"}, ["s0F", "s1F", "s2N"], ["s2N"]),   # all oblique: CSV order kept
    ("NN", {"s0N"}, ["s1N", "s0N"], ["s0N"]),         # primary takes the standard one; never repeated
    ("FNN", {"s1N"}, ["s0F", "s2N", "s1N"], ["s2N", "s1N"]),   # kinds are never mixed up
])
def test_standard_series_before_oblique(vol, kinds, tilted, primary, secondary):
    table = _series_table(kinds)
    assert vol.candidate_series(table, "Sagittal", "primary", tilted) == primary
    assert vol.candidate_series(table, "Sagittal", "secondary", tilted) == secondary


def _oblique_first_study(root):
    """Like study index 3 on Kaggle: an oblique ACL coronal listed before the standard one."""
    comp = root / "comp"
    rows = []
    for name, plane, tilt in (("s", "Sagittal", 0), ("a", "Axial", 0),
                              ("obl", "Coronal", 33), ("std", "Coronal", 10)):
        write_series(comp / "train_series" / "8.1" / name, plane, n=4, tilt=tilt, seed=len(rows))
        rows.append({ID: "8.1", "SeriesInstanceUID": name, "Fluid_Sensitive": 1,
                     "Anatomical_Plane": plane})
    return comp, pd.DataFrame(rows)


def test_oblique_series_listed_first_is_passed_over(vol, tmp_path):
    comp, table = _oblique_first_study(tmp_path)
    volume, meta = vol.prepare_study(comp, "train", "8.1", table, 3, 24, use_geometry=True)
    standard, *_ = vol.load_series(comp / "train_series" / "8.1" / "std", 3, 24)
    np.testing.assert_array_equal(volume[1], standard)
    assert meta["oblique_avoided"] == "Coronal;" and meta["Coronal_tilt_deg"] == pytest.approx(10, abs=0.1)
    assert meta["plane_mismatch"] == ""                      # 33 degrees is still coronal


def test_without_geometry_the_first_listed_series_is_kept(vol, tmp_path):
    comp, table = _oblique_first_study(tmp_path)
    volume, meta = vol.prepare_study(comp, "train", "8.1", table, 3, 24)
    oblique, *_ = vol.load_series(comp / "train_series" / "8.1" / "obl", 3, 24)
    np.testing.assert_array_equal(volume[1], oblique)
    assert meta["oblique_avoided"] == ""


# --- 2e. T4: a second series per plane, six slots -----------------------------------
def test_canonicalise_mirrors_every_slot_by_its_plane(mdl):
    volume = np.arange(6 * 4 * 5 * 6, dtype=np.uint8).reshape(6, 4, 5, 6)
    left = mdl.canonicalise(volume, "L")
    for k in (0, 3):                                         # sagittal slots: slice order reversed
        np.testing.assert_array_equal(left[k], volume[k][::-1])
    for k in (1, 2, 4, 5):                                   # coronal and axial: left-right flip
        np.testing.assert_array_equal(left[k], volume[k][:, :, ::-1])
    np.testing.assert_array_equal(mdl.canonicalise(left, "L"), volume)
    assert mdl.canonicalise(volume, "R") is volume


def test_plane_mask_reads_one_bit_per_slot(mdl):
    assert mdl.plane_mask(0b101).tolist() == [True, False, True]
    assert mdl.plane_mask(0b101 | (0b011 << 3), 6).tolist() == [True, False, True, True, True, False]


@pytest.mark.parametrize("mask", [[True] * 6, [True, True, True, False, False, False],
                                  [False] * 6])
def test_six_slot_network_is_finite_and_ignores_missing_slots(mdl, mask):
    torch.manual_seed(0)
    model = mdl.KneeNet(len(LABELS), pretrained=False, n_slots=6).eval()
    x = torch.randint(0, 255, (1, 6, 3, 32, 32), dtype=torch.uint8)
    y = x.clone()
    for k, present in enumerate(mask):
        if not present:
            y[:, k] = 255 - y[:, k]
    m = torch.tensor([mask])
    with torch.no_grad():
        out = model(x, m)
        assert out.shape == (1, len(LABELS)) and torch.isfinite(out).all()
        if any(mask):
            torch.testing.assert_close(out, model(y, m))


def test_three_slot_checkpoints_still_load(mdl):
    # T2 and T3 were saved before slots existed; the ensemble must still use them.
    old = mdl.KneeNet(len(LABELS), pretrained=False).state_dict()
    assert old["plane_embed"].shape == (3, 512)
    mdl.KneeNet(len(LABELS), pretrained=False, n_slots=3).load_state_dict(old)


def test_dinov2_backbone_builds_offline_and_ignores_missing_slots(mdl):
    # pretrained=False must not touch the internet: the submission runs offline
    # and fills the empty network from our checkpoint.
    torch.manual_seed(0)
    model = mdl.KneeNet(len(LABELS), pretrained=False, backbone="dinov2_small", image_size=32).eval()
    assert model.plane_embed.shape == (3, 384)
    assert 20e6 < sum(p.numel() for p in model.encoder.parameters()) < 23e6
    x = torch.randint(0, 255, (2, 3, 2, 32, 32), dtype=torch.uint8)
    y = x.clone()
    y[:, 2] = 255 - y[:, 2]
    m = torch.tensor([[True, True, False], [True, True, False]])
    with torch.no_grad():
        out = model(x, m)
        assert out.shape == (2, len(LABELS)) and torch.isfinite(out).all()
        torch.testing.assert_close(out, model(y, m))
    # same key names as the ResNet model, so one loading path serves both
    resnet_keys = {k for k in mdl.KneeNet(len(LABELS)).state_dict() if not k.startswith("encoder.")}
    assert resnet_keys == {k for k in model.state_dict() if not k.startswith("encoder.")}
    mdl.KneeNet(len(LABELS), backbone="dinov2_small", image_size=32).load_state_dict(model.state_dict())


def test_unknown_backbone_is_a_clear_error(mdl):
    with pytest.raises(ValueError, match="unknown backbone 'vit_huge'.*newer script"):
        mdl.KneeNet(len(LABELS), backbone="vit_huge")


def test_backbone_learns_more_slowly_than_the_new_layers():
    source = TRAIN.read_text()
    assert 'BACKBONE_LR_SCALE = {"resnet18": 1.0, "dinov2_small": 0.1}' in source
    assert 'max_lr=[g["lr"] for g in groups]' in source
    assert '"backbone": BACKBONE' in source            # the submission rebuilds from this


@pytest.fixture(scope="module")
def check_second_cache():
    source = TRAIN.read_text()
    function = re.search(r"def check_second_cache\(.*?\n\n\n", source, re.S).group(0)
    namespace = {"ID": ID}
    exec(function, namespace)
    return namespace["check_second_cache"]


def test_second_cache_must_line_up_with_the_first(check_second_cache):
    config = {"n_studies": 2, "n_slices": 4, "size": 32, "crop_mm": 12, "use_geometry": True,
              "group": "primary"}
    index = pd.DataFrame({ID: ["a", "b"]})
    check_second_cache(config, {**config, "group": "secondary"}, index, index.copy())
    with pytest.raises(ValueError, match="secondary"):
        check_second_cache(config, config, index, index)                   # a second PRIMARY cache
    with pytest.raises(ValueError, match="size"):
        check_second_cache(config, {**config, "group": "secondary", "size": 64}, index, index)
    with pytest.raises(ValueError, match="order"):
        check_second_cache(config, {**config, "group": "secondary"}, index,
                           pd.DataFrame({ID: ["b", "a"]}))


# --- 3. end to end ---------------------------------------------------------------------
def configure(source, replacements):
    # Anchored to the start of a line, so a comment that quotes a setting
    # ("LIMIT = 50 below") is not what gets changed.
    for old, new in replacements.items():
        source, count = re.subn(rf"^{re.escape(old)}", new, source, count=1, flags=re.M)
        assert count == 1, f"setting line not found: {old!r}"
    return source


def make_competition(root, n_train=12, n_test=3, off_centre=False):
    comp = root / "competitions" / "rsna-knee-abnormality-detection"
    rng = np.random.default_rng(0)
    series_rows, train_rows = {"train": [], "test": []}, []
    for split, n in (("train", n_train), ("test", n_test)):
        for s in range(n):
            study = f"1.9.{split == 'test'}.{s}"
            planes = ["Sagittal", "Coronal", "Axial"]
            if split == "train" and s == 1:
                planes = ["Sagittal"]                  # a study missing two planes
            for p, plane in enumerate(planes):
                for fluid in (0, 1):
                    series = f"{study}.{p}.{fluid}"
                    write_series(comp / f"{split}_series" / study / series, plane, n=5,
                                 seed=s * 10 + p + 1000 * fluid,   # the two series differ
                                 # study 3 has no side tag: its side must come from position
                                 laterality="" if s == 3 else ("L" if s % 2 else "R"),
                                 offset_x=-80.0 if s == 3 else 0.0,
                                 off_centre=off_centre and s % 2 == 0)
                    series_rows[split].append({ID: study, "SeriesInstanceUID": series,
                                               "Fluid_Sensitive": fluid, "Fat_Suppression": fluid,
                                               "Anatomical_Plane": plane})
            if split == "train":
                labelled = s < 6
                values = {label: float(rng.integers(0, 2)) if labelled else np.nan
                          for label in LABELS}
                if labelled:
                    values.update({label: float(s % 2) for label in LABELS[:3]})
                train_rows.append({ID: study, "Report": "report text", **values})
    for split in ("train", "test"):
        pd.DataFrame(series_rows[split]).to_csv(comp / f"{split}_series.csv", index=False)
    pd.DataFrame(train_rows).to_csv(comp / "train.csv", index=False)
    test_ids = [f"1.9.True.{s}" for s in range(n_test)]
    pd.DataFrame({ID: test_ids}).to_csv(comp / "test.csv", index=False)
    pd.DataFrame({ID: test_ids, **{label: 0.5 for label in LABELS}}).to_csv(
        comp / "sample_submission.csv", index=False)

    # What step 1 would have saved.
    bases = ["asserted", "denied", "absent", "hedged", "no_text", "mentioned_only"]
    labels = pd.DataFrame({ID: [r[ID] for r in train_rows]})
    for j, label in enumerate(LABELS):
        column = [bases[(i + j) % len(bases)] for i in range(len(labels))]
        labels[label] = [int(b in ("asserted", "hedged")) for b in column]
        labels[f"{label}__basis"] = column
    out = root / "labels_from_reports"
    out.mkdir()
    labels.to_csv(out / "labels_from_reports.csv", index=False)
    return comp


def run(script, source, env, cwd):
    path = cwd / script.name
    path.write_text(source)
    result = subprocess.run([sys.executable, str(path)], env=env, cwd=cwd,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-3000:] + "\n" + result.stderr[-5000:]
    return result.stdout


@pytest.mark.slow
def test_three_notebooks_run_end_to_end(tmp_path):
    inputs = tmp_path / "input"
    make_competition(inputs)
    env = {**os.environ, "KNEE_INPUT_ROOT": str(inputs), "PYTHONHASHSEED": "0",
           "CUDA_VISIBLE_DEVICES": ""}

    # step 2 - its output lands inside the input root, as "+ Add Input" would place it
    pre_out = inputs / "preprocess_images"
    pre_out.mkdir()
    settings = {"LIMIT = 50 ": "LIMIT = None ", "N_SLICES = 18 ": "N_SLICES = 4 ", 'CACHE_PLANES = ("Sagittal", "Coronal")': 'CACHE_PLANES = ("Sagittal", "Coronal", "Axial")',

                "SIZE = 336 ": "SIZE = 32 ", "CROP_MM = 140 ": "CROP_MM = 12 ",
                "SPAN = (0.15, 0.85)": "SPAN = None",       # the v6 preparation T3 and T4 used
                "WORKERS = 4 ": "WORKERS = 2 "}
    out = run(PREPROCESS, configure(PREPROCESS.read_text(), settings),
              {**env, "KNEE_WORKING": str(pre_out)}, tmp_path)
    assert out.splitlines()[0].startswith("preprocess_images.py  v")
    assert "SCANNER FIELD OF VIEW" in out and (pre_out / "cache_preview.png").exists()
    assert "PLANE LABEL WRONG (CSV says one plane, the images another): 0 studies" in out
    assert "SERIES GEOMETRY" in out and "still oblique:    0" in out
    index = pd.read_csv(pre_out / "cache_index.csv")
    cache = np.load(pre_out / "cache_images.npy", mmap_mode="r")
    assert cache.shape == (12, 3, 4, 32, 32)
    assert json.loads((pre_out / "cache_config.json").read_text())["crop_mm"] == 12

    # the second series per plane, in its own output folder, as a second notebook
    pre2_out = inputs / "preprocess_images_2"
    pre2_out.mkdir()
    run(PREPROCESS, configure(PREPROCESS.read_text(), {
        **settings, 'SLOT_GROUP = "primary"': 'SLOT_GROUP = "secondary"'}),
        {**env, "KNEE_WORKING": str(pre2_out)}, tmp_path)
    assert not (pre2_out / "cache_images.npy").exists()
    second = np.load(pre2_out / "cache2_images.npy", mmap_mode="r")
    assert second.shape == cache.shape and not np.array_equal(second, cache)
    assert pd.read_csv(pre2_out / "cache2_index.csv")["planes"].tolist() == index["planes"].tolist()
    assert index.loc[1, "planes"] == 1                         # sagittal only
    assert set(index["planes"]) == {1, 7}
    assert set(index["laterality"]) == {"L", "R"}
    assert index.loc[3, "laterality"] == "R" and index.loc[3, "laterality_source"] == "position"
    assert (index["error"].fillna("") == "").all()

    # step 3
    train_out = inputs / "train_image_model"
    train_out.mkdir()
    out = run(TRAIN, configure(TRAIN.read_text(), {
        'LABELS_FILE = "labels_llm.csv"': 'LABELS_FILE = "labels_from_reports.csv"',
        "EPOCHS = 12": "EPOCHS = 1", "BATCH = 4 ": "BATCH = 2 ",
        # MICRO_BATCH 1 with BATCH 2: two parts per step, so gradients must add up
        'BACKBONE = "dinov2_small"': 'BACKBONE = "resnet18"', "SECOND_SERIES = False ": "SECOND_SERIES = True ",
        "PRETRAINED = True ": "PRETRAINED = False ", "VALID_FRACTION = 0.1 ": "VALID_FRACTION = 0.34 ",
        "WORKERS = 2": "WORKERS = 0"}),
        {**env, "KNEE_WORKING": str(train_out)}, tmp_path)
    assert "second series (cache2)" in out and "6 slots per study" in out
    assert "6 studies with real labels held out" in out
    saved = torch.load(train_out / "knee_model_best.pt", map_location="cpu", weights_only=False)
    assert saved["labels"] == LABELS and saved["n_slices"] == 4 and saved["size"] == 32
    assert saved["crop_mm"] == 12              # so the submission crops test images the same way
    assert saved["use_geometry"] is True
    assert saved["n_slots"] == 6 and saved["model"]["plane_embed"].shape == (6, 512)
    assert saved["backbone"] == "resnet18"

    # step 4
    sub_out = tmp_path / "submission"
    sub_out.mkdir()
    out = run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2"}),
              {**env, "KNEE_WORKING": str(sub_out)}, tmp_path)
    assert "12 mm around the knee, series chosen by geometry, second series per plane (6 slots)" in out
    sample = pd.read_csv(inputs / "competitions" / "rsna-knee-abnormality-detection"
                         / "sample_submission.csv")
    submission = pd.read_csv(sub_out / "submission.csv")
    assert list(submission.columns) == list(sample.columns)
    assert submission[ID].tolist() == sample[ID].tolist()
    values = submission[LABELS].to_numpy()
    assert np.isfinite(values).all() and ((values > 0) & (values < 1)).all()
    assert not np.allclose(values, 0.5)         # predictions came from the model, not the fallback
    assert "1 model(s)" in out and "preparation mismatch" not in out
    # The submission re-scores the model on the labelled studies; it must match
    # what training measured, or the two paths prepare images differently.
    assert re.search(r"model \[0\]\s+([\d.]+)\s+\(saved in its checkpoint: \1\)", out), out

    # ---- ensemble: a second model, DINOv2 on WHOLE images (v3 preparation) ----
    other = tmp_path / "input_whole"                    # its own inputs, so training sees one cache
    other.mkdir()
    os.symlink(inputs / "competitions", other / "competitions")
    os.symlink(inputs / "labels_from_reports", other / "labels_from_reports")
    (other / "pre").mkdir()
    run(PREPROCESS, configure(PREPROCESS.read_text(), {**settings, "CROP_MM = 140 ": "CROP_MM = None ",
                                                        "USE_GEOMETRY = True ": "USE_GEOMETRY = False "}),
        {**env, "KNEE_INPUT_ROOT": str(other), "KNEE_WORKING": str(other / "pre")}, tmp_path)
    model_b = other / "model_b"
    model_b.mkdir()
    run(TRAIN, configure(TRAIN.read_text(), {
        'LABELS_FILE = "labels_llm.csv"': 'LABELS_FILE = "labels_from_reports.csv"',
        "EPOCHS = 12": "EPOCHS = 1", "BATCH = 4 ": "BATCH = 2 ", "SEED = 42 ": "SEED = 7 ",
        "PRETRAINED = True ": "PRETRAINED = False ", "VALID_FRACTION = 0.1 ": "VALID_FRACTION = 0.34 ",
        "WORKERS = 2": "WORKERS = 0"}), {**env, "KNEE_INPUT_ROOT": str(other), "KNEE_WORKING": str(model_b)},
        tmp_path)
    saved_b = torch.load(model_b / "knee_model_best.pt", map_location="cpu", weights_only=False)
    assert saved_b["backbone"] == "dinov2_small" and saved_b["model"]["plane_embed"].shape == (3, 384)
    alone_b = tmp_path / "sub_b"
    alone_b.mkdir()
    run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2"}),
        {**env, "KNEE_INPUT_ROOT": str(other), "KNEE_WORKING": str(alone_b)}, tmp_path)

    # both models, plus the cropped one attached a second time
    (inputs / "model_b").symlink_to(model_b)
    (inputs / "same_model_again").symlink_to(train_out)
    both = tmp_path / "sub_both"
    both.mkdir()
    out = run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2"}),
              {**env, "KNEE_WORKING": str(both)}, tmp_path)
    assert "2 model(s)  -> their predictions are averaged" in out
    assert "resnet18" in out and "dinov2_small" in out
    assert "skipping a duplicate" in out
    assert "whole image" in out and "12 mm around the knee" in out     # two preparations
    assert "ENSEMBLE" in out and "preparation mismatch" not in out
    for m in (0, 1):                  # a 6-slot ResNet and a 3-slot DINOv2 model, each reproduced
        assert re.search(rf"model \[{m}\]\s+([\d.]+)\s+\(saved in its checkpoint: \1\)", out), out
    a = submission[LABELS].to_numpy()
    b = pd.read_csv(alone_b / "submission.csv")[LABELS].to_numpy()
    ensemble = pd.read_csv(both / "submission.csv")
    assert ensemble[ID].tolist() == sample[ID].tolist()
    np.testing.assert_allclose(ensemble[LABELS].to_numpy(), (a + b) / 2, atol=1e-5)
    assert not np.allclose(a, b)                 # the two models really differ


@pytest.mark.slow
def test_submission_matches_training_preprocessing(tmp_path, vol):
    # The same study prepared by the training path and the submission path
    # must give identical pixels - that is the whole point of the shared block.
    inputs = tmp_path / "input"
    comp = make_competition(inputs, n_train=2, n_test=1)
    series = pd.read_csv(comp / "train_series.csv", dtype=str)
    series["Fluid_Sensitive"] = series["Fluid_Sensitive"].astype(int)
    sub = load_block(SUBMIT, "volume")
    for crop in (None, 12):
        a, meta_a = vol.prepare_study(comp, "train", "1.9.False.0", series, 4, 32, crop)
        b, meta_b = sub.prepare_study(comp, "train", "1.9.False.0", series, 4, 32, crop)
        np.testing.assert_array_equal(a, b)
        assert meta_a == meta_b and meta_a["planes"] == 7


# --- 03_which_knee.py diagnostic ------------------------------------------------------
WHICH_KNEE = KAGGLE / "03_which_knee.py"


@pytest.fixture(scope="module")
def knee():
    source = WHICH_KNEE.read_text().split("# RUN\n")[0]
    namespace: dict = {}
    exec(compile(source, str(WHICH_KNEE), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.mark.parametrize(
    "report,expected",
    [
        ("MRI of the RIGHT knee. Menisci intact.", "R"),
        ("Left knee MRI: small effusion.", "L"),
        ("MRT Kniegelenk links: kein Erguss.", "L"),
        ("Resonancia de rodilla derecha.", "R"),
        ("Sağ diz MR incelemesi.", "R"),               # accent folded: sağ -> sag
        ("Sol diz MR incelemesi.", "L"),
        ("Right knee compared with the left knee.", "both"),
        ("Menisci intact. No effusion.", "not stated"),
        ("", "no report"),
    ],
)
def test_report_side(knee, report, expected):
    assert knee.report_side(report) == expected


def test_sagittal_abbreviation_is_not_a_side(knee):
    ds = pydicom.Dataset()
    ds.SeriesDescription = "SAG PD FS"
    ds.StudyDescription = "MR KNEE"
    assert knee.header_hits(ds) == {}


@pytest.mark.slow
def test_which_knee_runs_on_a_competition_mount(tmp_path):
    inputs = tmp_path / "input"
    make_competition(inputs, n_train=4, n_test=2)
    result = subprocess.run([sys.executable, str(WHICH_KNEE)], capture_output=True, text=True,
                            env={**os.environ, "KNEE_INPUT_ROOT": str(inputs)}, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "PUBLIC TEST STUDIES" in result.stdout


# --- 04_inspect_series.py diagnostic -----------------------------------------------------
@pytest.mark.slow
def test_inspect_series_finds_an_axial_slice_inside_a_coronal_series(tmp_path):
    inputs = tmp_path / "input"
    comp = make_competition(inputs, n_train=4, n_test=1)
    folder = comp / "train_series" / "1.9.False.3" / "1.9.False.3.1.1"      # a coronal series
    row, col, _ = PLANE_GEOMETRY["Axial"]
    write_dicom(folder / "9.9.9.dcm", np.zeros((24, 24)), row, col, [0.0, 0.0, 50.0], instance=99)
    result = subprocess.run([sys.executable, str(KAGGLE / "04_inspect_series.py")], capture_output=True,
                            text=True, timeout=300, env={**os.environ, "KNEE_INPUT_ROOT": str(inputs)})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert "study 3: 1.9.False.3" in out
    assert re.search(r"5 x  Coronal   normal \(0.0, 1.0, 0.0\).*\n\s+1 x  Axial", out)   # the scout is seen
    # ...and it would have been 3 of the 24 kept slices, which v5's first-slice check misses
    assert "keeps: {'Coronal': 21, 'Axial': 3}" in out


# --- 05_check_laterality.py diagnostic ---------------------------------------------------
def test_laterality_check_measures_the_position_rule_where_it_is_used(tmp_path):
    comp = tmp_path / "input" / "competitions" / "knee"
    pre = tmp_path / "input" / "preprocess_images"
    comp.mkdir(parents=True)
    pre.mkdir(parents=True)
    rows, reports = [], []
    for i in range(40):                     # tagged: the report agrees with the tag
        side = "R" if i % 2 else "L"
        rows.append({ID: f"t{i}", "laterality": side, "laterality_source": "Laterality",
                     "centre_x": -80.0 if side == "R" else 80.0})
        reports.append({ID: f"t{i}", "Report": "MRI of the right knee." if side == "R"
                        else "Resonancia de rodilla izquierda. Bright signal."})
    for i in range(40):                     # position-decided: half of them wrong
        rows.append({ID: f"p{i}", "laterality": "R", "laterality_source": "position",
                     "centre_x": -30.0 if i < 20 else -120.0})
        reports.append({ID: f"p{i}", "Report": "Sol diz MR incelemesi." if i % 2 else "Sağ diz."})
    rows.append({ID: "u0", "laterality": "U", "laterality_source": "unknown", "centre_x": 3.0})
    reports.append({ID: "u0", "Report": "SAG PD: left and right compared."})       # both: no key
    pd.DataFrame(rows).to_csv(pre / "cache_index.csv", index=False)
    pd.DataFrame(reports).to_csv(comp / "train.csv", index=False)
    result = subprocess.run([sys.executable, str(KAGGLE / "05_check_laterality.py")], capture_output=True,
                            text=True, timeout=120,
                            env={**os.environ, "KNEE_INPUT_ROOT": str(tmp_path / "input")})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert out.startswith("05_check_laterality.py  v1")
    assert "report names exactly one side in 80" in out          # not "bright", not "SAG", not both
    assert "agrees with the tag on 100.0% of 40" in out
    assert "agrees with the report on 50.0% of 40" in out
    assert "about 20 knees" in out and "close to a guess" in out
    assert re.search(r"20-50 mm\s+20 studies\s+checked\s+20", out)


# --- T6: spans, 2.5-D windows, WindowNet ------------------------------------------------
def test_crop_centre_knee_follows_the_tissue_image_uses_the_middle(vol):
    # A picture whose tissue is all on the right: "knee" (v4-v7) slides the
    # window towards it, "image" (v8) keeps the scanner's centre.
    volume = np.zeros((1, 40, 40), np.float32)
    volume[:, :, 26:] = 100.0
    volume += np.arange(40, dtype=np.float32)[None, None, :] / 1000     # tells the columns apart
    knee = vol._crop_on_knee(volume, 20, "knee")
    image = vol._crop_on_knee(volume, 20, "image")
    first_column = lambda crop: round(float(crop[0, 0, 0] % 100) * 1000)
    assert first_column(knee) == 20        # slid right as far as the picture allows: columns 20-39
    assert first_column(image) == 10       # the middle: columns 10-29
    assert (knee > 100).mean() > (image > 100).mean()             # knee's window holds more tissue
    np.testing.assert_array_equal(vol._crop_on_knee(volume, 20), knee)   # the default is still v7's
    with pytest.raises(ValueError, match="crop centre"):
        vol._crop_on_knee(volume, 20, "patella")


def test_slice_positions_without_a_span_are_the_v6_choice(vol):
    for available in (5, 24, 30, 160):
        expected = np.linspace(0, available - 1, 12).round().astype(int)
        assert vol.slice_positions(available, 12).tolist() == expected.tolist()


def test_slice_positions_stay_inside_the_span(vol):
    keep = vol.slice_positions(40, 12, (0.15, 0.85))
    assert keep[0] == round(0.15 * 39) and keep[-1] == round(0.85 * 39)
    assert (np.diff(keep) >= 1).all() and len(keep) == 12      # 40 slices: no repeats needed


def test_window_centres_need_three_slices(mdl):
    assert mdl.window_centres(12).tolist() == list(range(1, 11))
    with pytest.raises(ValueError, match="at least 3 slices"):
        mdl.window_centres(2)


def _all_windows(volume):
    n = volume.shape[1]
    return [(k, volume[k, c - 1:c + 2]) for k in range(len(volume)) for c in range(1, n - 1)]


@pytest.mark.parametrize("n_slots", [3, 6])
def test_mirroring_one_window_matches_mirroring_the_whole_volume(mdl, n_slots):
    # Training mirrors random windows; validation and the submission mirror whole
    # volumes. Both must produce exactly the same set of windows.
    rng = np.random.default_rng(1)
    volume = rng.integers(0, 255, (n_slots, 5, 6, 7), dtype=np.uint8)
    one_by_one = sorted((k, mdl.canonicalise_window(w, k, "L").tobytes()) for k, w in _all_windows(volume))
    whole = sorted((k, w.tobytes()) for k, w in _all_windows(mdl.canonicalise(volume, "L")))
    assert one_by_one == whole
    assert mdl.canonicalise_window(volume[0, 0:3], 0, "R") is volume[0, 0:3] or \
        np.array_equal(mdl.canonicalise_window(volume[0, 0:3], 0, "R"), volume[0, 0:3])


@pytest.fixture(scope="module")
def window_net(mdl):
    torch.manual_seed(0)
    return mdl.WindowNet(len(LABELS), n_slots=6, backbone="resnet18", image_size=32).eval()


def test_windownet_sees_every_window_and_ignores_missing_slots(window_net):
    x = torch.randint(0, 255, (2, 6, 5, 32, 32), dtype=torch.uint8)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    with torch.no_grad():
        full = window_net(x, mask)
        # the same windows, built by hand, through the training entry point
        windows = torch.stack([x[:, :, c - 1:c + 2] for c in (1, 2, 3)], dim=2).reshape(2, 18, 3, 32, 32)
        slots = torch.arange(6).repeat_interleave(3).expand(2, -1)
        valid = mask[:, :, None].expand(2, 6, 3).reshape(2, 18)
        torch.testing.assert_close(full, window_net.forward_windows(windows, slots, valid))
        # what is in a missing slot changes nothing
        y = x.clone()
        y[0, 4:] = 255 - y[0, 4:]
        y[1, 1:] = 0
        torch.testing.assert_close(full, window_net(y, mask))
        # and the order of the windows does not matter either
        order = torch.randperm(18)
        torch.testing.assert_close(full, window_net.forward_windows(windows[:, order], slots[:, order],
                                                                    valid[:, order]))
        empty = window_net(x, torch.zeros(2, 6, dtype=torch.bool))       # nothing readable: no NaN
        assert torch.isfinite(empty).all()


def test_windownet_has_one_attention_per_finding(window_net):
    assert window_net.attend[-1].out_features == len(LABELS)
    assert window_net.classify.shape == (len(LABELS), 512)


def test_build_model_rebuilds_both_kinds(mdl, window_net):
    windows = mdl.build_model({"model_type": "windows", "n_slots": 6, "backbone": "resnet18", "size": 32})
    windows.load_state_dict(window_net.state_dict())
    old = mdl.build_model({"size": 32})                                  # T2's checkpoint had neither key
    old.load_state_dict(mdl.KneeNet(len(LABELS)).state_dict())
    with pytest.raises(ValueError, match="unknown model type"):
        mdl.build_model({"model_type": "voxels", "size": 32})


def test_convnext_builds_offline(mdl):
    net = mdl.WindowNet(len(LABELS), n_slots=3, backbone="convnext_tiny", image_size=32).eval()
    assert 27e6 < sum(p.numel() for p in net.encoder.parameters()) < 29e6
    with torch.no_grad():
        out = net(torch.randint(0, 255, (1, 3, 3, 32, 32), dtype=torch.uint8), torch.ones(1, 3, dtype=torch.bool))
    assert out.shape == (1, len(LABELS)) and torch.isfinite(out).all()


@pytest.fixture(scope="module")
def check_caches():
    namespace = {"ID": ID, "PLANE_NAMES": ("Sagittal", "Coronal", "Axial"),
                 "CACHE_KEYS": ("n_studies", "n_slices", "size", "crop_mm", "use_geometry", "span", "crop_centre")}
    exec(re.search(r"def check_caches\(.*?\n\n\n", WINDOWS.read_text(), re.S).group(0), namespace)
    return namespace["check_caches"]


def _cache(name, group, planes, **changes):
    config = {"n_studies": 2, "n_slices": 18, "size": 32, "crop_mm": 12, "use_geometry": True,
              "span": [0.15, 0.85], "crop_centre": "knee", "group": group, "planes": list(planes), **changes}
    return {"name": name, "config": config, "index": pd.DataFrame({ID: ["a", "b"]})}


def test_split_caches_are_joined_and_mismatches_refused(check_caches):
    sc = _cache("sc", "primary", ["Sagittal", "Coronal"])
    ax = _cache("ax", "primary", ["Axial"])
    second = _cache("two", "secondary", ["Sagittal", "Coronal", "Axial"])
    holders = check_caches([sc, ax, second])
    assert holders[("primary", "Axial")] == "ax" and holders[("secondary", "Coronal")] == "two"
    with pytest.raises(ValueError, match="no primary cache holds Axial"):
        check_caches([sc, second])
    with pytest.raises(ValueError, match="in two attached caches"):
        check_caches([sc, ax, _cache("again", "primary", ["Axial"])])
    with pytest.raises(ValueError, match="differ in n_slices"):
        check_caches([sc, _cache("ax12", "primary", ["Axial"], n_slices=12)])
    with pytest.raises(ValueError, match="differ in span"):
        check_caches([sc, _cache("axspan", "primary", ["Axial"], span=None)])
    shuffled = _cache("axorder", "primary", ["Axial"])
    shuffled["index"] = pd.DataFrame({ID: ["b", "a"]})
    with pytest.raises(ValueError, match="different order"):
        check_caches([sc, shuffled])
    # an old v7 cache (no "planes" key meaning all three) still works alone
    old = _cache("v7", "primary", ["Sagittal", "Coronal", "Axial"])
    del old["config"]["planes"]
    assert len(check_caches([old])) == 3


@pytest.mark.slow
def test_t6_windows_pipeline_end_to_end(tmp_path):
    inputs = tmp_path / "input"
    make_competition(inputs, off_centre=True)
    (inputs / "labels_from_reports" / "labels_from_reports.csv").rename(
        inputs / "labels_from_reports" / "labels_llm.csv")
    env = {**os.environ, "KNEE_INPUT_ROOT": str(inputs), "CUDA_VISIBLE_DEVICES": ""}
    # An 8 mm crop of a 12 mm scan whose tissue is off-centre in half the studies:
    # centring on the image and on the tissue cut different windows, so the
    # submission must use the crop centre the model was trained with.
    small = {"LIMIT = 50 ": "LIMIT = None ", "N_SLICES = 18 ": "N_SLICES = 4 ",
             "SIZE = 336 ": "SIZE = 32 ", "CROP_MM = 140 ": "CROP_MM = 8 ", "WORKERS = 4 ": "WORKERS = 2 ",
             'CROP_CENTRE = "knee"': 'CROP_CENTRE = "image"'}
    # v9: the primary series split over two notebooks (sagittal + coronal, then
    # axial), the secondary series in one: train_windows must find and join them.
    notebooks = (("preprocess_images", "primary", '("Sagittal", "Coronal")'),
                 ("preprocess_images_ax", "primary", '("Axial",)'),
                 ("preprocess_images_2", "secondary", '("Sagittal", "Coronal", "Axial")'))
    for folder, group, planes in notebooks:
        (inputs / folder).mkdir()
        out = run(PREPROCESS, configure(PREPROCESS.read_text(), {
            **small, 'SLOT_GROUP = "primary"': f'SLOT_GROUP = "{group}"',
            'CACHE_PLANES = ("Sagittal", "Coronal")': f"CACHE_PLANES = {planes}"}),
            {**env, "KNEE_WORKING": str(inputs / folder)}, tmp_path)
        assert "from 15% to 85% of each series" in out
    assert (inputs / "preprocess_images" / "cache_SC_images.npy").exists()
    assert np.load(inputs / "preprocess_images_ax" / "cache_A_images.npy").shape == (12, 1, 4, 32, 32)
    assert (inputs / "preprocess_images_2" / "cache2_images.npy").exists()
    config = json.loads((inputs / "preprocess_images" / "cache_SC_config.json").read_text())
    assert config["span"] == [0.15, 0.85] and config["planes"] == ["Sagittal", "Coronal"]
    axial = pd.read_csv(inputs / "preprocess_images_ax" / "cache_A_index.csv")
    assert set(axial["planes"]) <= {0, 4}                       # bits keep their usual meaning
    # the fixture really is sensitive to the crop centre
    vol = load_block(PREPROCESS, "volume")
    comp = inputs / "competitions" / "rsna-knee-abnormality-detection"
    rows = pd.read_csv(comp / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
    by = {c: vol.prepare_study(comp, "train", "1.9.False.0", rows, 4, 32, 8, "primary", True, (0.15, 0.85), c)[0]
          for c in ("image", "knee")}
    cache = np.load(inputs / "preprocess_images" / "cache_SC_images.npy")
    np.testing.assert_array_equal(cache[0], by["image"][:2])
    assert not np.array_equal(by["image"], by["knee"])

    trained = inputs / "train_windows"
    trained.mkdir()
    settings = {"FOLDS = (0,) ": "FOLDS = (0, 1) ", "N_FOLDS = 5": "N_FOLDS = 3", "EPOCHS = 8": "EPOCHS = 2",
                "WINDOWS_PER_STUDY = 12 ": "WINDOWS_PER_STUDY = 5 ", "BATCH = 8 ": "BATCH = 2 ",
                "MICRO_BATCH = 2 ": "MICRO_BATCH = 1 ", "PRETRAINED = True ": "PRETRAINED = False ",
                'BACKBONE = "convnext_tiny"': 'BACKBONE = "resnet18"', "WORKERS = 4": "WORKERS = 0"}
    out = run(WINDOWS, configure(WINDOWS.read_text(), settings), {**env, "KNEE_WORKING": str(trained)},
              tmp_path)
    assert out.startswith("train_windows.py  v13")
    assert "cache preprocess_images/cache_SC: primary series, Sagittal, Coronal" in out
    assert "cache preprocess_images_ax/cache_A: primary series, Axial" in out
    header = next(line for line in out.splitlines() if line.strip().startswith("fold 0") and "averaged" in line)
    assert header.split() == ["fold", "0", "fold", "1", "averaged"]        # every fold shown, not the last
    assert re.search(r"^\s+Fracture\s+[\d.]+\s+[\d.]+\s+[\d.]+$", out, re.M)
    assert "6 slots x 2 windows of 3 slices = up to 12 windows per study; 5 random" in out
    assert "FOLD 0: train 4   validate on derived 2" in out and "FOLD 1:" in out
    assert "the 2 folds averaged: REAL AUC" in out
    oof = [pd.read_csv(trained / f"oof_fold{f}.csv") for f in (0, 1)]
    assert not set(oof[0][ID]) & set(oof[1][ID])              # each study held out once
    assert (pd.read_csv(trained / "real_fold0.csv")[ID].nunique()) == 6
    saved = torch.load(trained / "knee_model_fold1.pt", map_location="cpu", weights_only=False)
    assert saved["model_type"] == "windows" and saved["fold"] == 1 and saved["span"] == [0.15, 0.85]
    assert saved["crop_centre"] == "image"                   # the cache's setting, carried to the submission
    assert saved["n_slots"] == 6 and saved["model"]["slot_embed"].shape == (6, 512)

    # a v6 cache is refused with a clear message, not trained on silently
    old = tmp_path / "old_input"
    old.mkdir()
    for name in ("competitions", "labels_from_reports"):
        os.symlink(inputs / name, old / name)
    for folder, prefix in (("preprocess_images", "cache_SC"), ("preprocess_images_ax", "cache_A"),
                           ("preprocess_images_2", "cache2")):
        (old / folder).mkdir()
        for part in ("images.npy", "index.csv"):
            os.symlink(inputs / folder / f"{prefix}_{part}", old / folder / f"{prefix}_{part}")
        config = json.loads((inputs / folder / f"{prefix}_config.json").read_text())
        del config["span"]                                   # what a v6 cache looks like
        (old / folder / f"{prefix}_config.json").write_text(json.dumps(config))
    result = subprocess.run([sys.executable, str(WINDOWS)], capture_output=True, text=True, timeout=300,
                            env={**env, "KNEE_INPUT_ROOT": str(old), "KNEE_WORKING": str(tmp_path)})
    assert result.returncode != 0 and "need v7 or later" in result.stderr

    # the submission averages both folds and reproduces each fold's REAL AUC
    sub_out = tmp_path / "submission"
    sub_out.mkdir()
    out = run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2"}),
              {**env, "KNEE_WORKING": str(sub_out)}, tmp_path)
    assert "2 model(s)  -> their predictions are averaged" in out
    assert "in 1 group(s): [0 1]   weighting: each group one vote" in out
    assert "(each group one vote)" in out and "the other weighting:" in out
    assert "resnet18 windows  fold 0" in out and "slices from 15%-85% of each series" in out
    assert "crop centred on the image" in out
    assert "preparation mismatch" not in out
    for m in (0, 1):
        assert re.search(rf"model \[{m}\]\s+([\d.]+)\s+\(saved in its checkpoint: \1\)", out), out
    submission = pd.read_csv(sub_out / "submission.csv")
    values = submission[LABELS].to_numpy()
    assert len(submission) == 3 and np.isfinite(values).all() and not np.allclose(values, 0.5)

    # v13 TTA_MIRROR: every study also scored mirrored; the parity check still uses the plain pass
    tta_out = tmp_path / "submission_tta"
    tta_out.mkdir()
    out = run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2", "TTA_MIRROR = False ": "TTA_MIRROR = True "}),
              {**env, "KNEE_WORKING": str(tta_out)}, tmp_path)
    assert "WITH MIRRORING (TTA)" in out and "mirrored pass (test-time augmentation):" in out
    for m in (0, 1):
        assert re.search(rf"model \[{m}\]\s+([\d.]+)\s+\(saved in its checkpoint: \1\)", out), out
    mirrored = pd.read_csv(tta_out / "submission.csv")[LABELS].to_numpy()
    assert np.isfinite(mirrored).all() and not np.allclose(mirrored, values)

    # v11 EVALUATE: the saved fold models re-score their held-out studies plain
    # (reproducing the AUC saved at training) and mirrored, then judge TTA.
    evaluated = tmp_path / "evaluated"
    evaluated.mkdir()
    out = run(WINDOWS, configure(WINDOWS.read_text(), {**settings, "EVALUATE = False ": "EVALUATE = True "}),
              {**env, "KNEE_WORKING": str(evaluated)}, tmp_path)
    assert "EVALUATE: fold models [0, 1], plain and mirrored" in out and "FOLD 0" not in out
    assert "fold 0: model loaded (resnet18); scoring" in out and "fold 1: plain done in" in out
    for line in [l for l in out.splitlines() if "plain derived AUC" in l]:
        again, stored = re.search(r"plain derived AUC ([\d.]+|nan) \(saved at training: ([\d.]+|nan)\)",
                                  line).groups()
        assert again == stored and "DIFFERS" not in line, line      # tiny data: both may be nan
    # the mirrored pass really scores a different picture: its predictions differ from the plain ones
    plain_rows = pd.read_csv(trained / "oof_fold0.csv")[LABELS].to_numpy()
    tta_rows = pd.read_csv(evaluated / "tta_fold0.csv")[LABELS].to_numpy()
    assert not np.allclose(plain_rows, tta_rows)
    assert "TTA minus plain:" in out and "VERDICT: " in out
    assert (evaluated / "tta_fold0.csv").exists() and not list(evaluated.glob("*.pt"))

    # v5 self-teaching: the run above held out folds 0 and 1; a stand-in fold 2
    # completes the teacher, which then teaches a new fold-0 model.
    labelled = pd.read_csv(comp / "train.csv", dtype={ID: str})
    gold_ids = set(labelled.loc[labelled[LABELS].notna().any(axis=1), ID])
    pool_ids = [i for i in pd.read_csv(inputs / "labels_from_reports" / "labels_llm.csv", dtype={ID: str})[ID]
                if i not in gold_ids]
    held = set(oof[0][ID].astype(str)) | set(oof[1][ID].astype(str))
    rest = [i for i in pool_ids if i not in held]
    pd.DataFrame({ID: rest, **{label: 0.5 for label in LABELS}, "fold": 2}).to_csv(
        trained / "oof_fold2.csv", index=False)
    taught = tmp_path / "taught"
    taught.mkdir()
    teach = {**settings, "FOLDS = (0,) ": "FOLDS = (0,) ", "EPOCHS = 8": "EPOCHS = 1",
             "TEACHER_WEIGHT = 0.0 ": "TEACHER_WEIGHT = 0.5 ",
             "PROGRESS_EVERY = 25 ": "PROGRESS_EVERY = 1 ", "TRIAL_STEPS = None ": "TRIAL_STEPS = 1 "}
    out = run(WINDOWS, configure(WINDOWS.read_text(), teach), {**env, "KNEE_WORKING": str(taught)}, tmp_path)
    assert f"they cover 100.0% of the {len(pool_ids)} studies" in out
    assert "Targets = 0.50 x report + 0.50 x teacher" in out and "Judge this run on REAL AUC" in out
    with_teacher, alone = map(float, re.search(
        r"training targets with the teacher: mean ([\d.]+) \(report labels alone: ([\d.]+)\)", out).groups())
    assert with_teacher != alone                        # the teacher really changed what was learned
    # v7: a trial stops after TRIAL_STEPS and every step reports its speed
    assert "TRIAL: one epoch of at most 1 steps, validated on" in out
    assert re.search(r"step 1/1  [\d.]+ s/step", out) and "validation: " in out
    assert len(re.findall(r"^fold 0  epoch", out, re.M)) == 1
    saved = torch.load(taught / "knee_model_fold0.pt", map_location="cpu", weights_only=False)
    assert saved["teacher_weight"] == 0.5
    # v8 speed check: data and network timed apart, then it stops without training
    speed = tmp_path / "speed"
    speed.mkdir()
    check = {**settings, "SPEED_CHECK = False ": "SPEED_CHECK = True ", "SPEED_STEPS = 10 ": "SPEED_STEPS = 1 "}
    # v9: in a CPU notebook only the data half runs (no GPU quota needed)
    out = run(WINDOWS, configure(WINDOWS.read_text(), check), {**env, "KNEE_WORKING": str(speed)}, tmp_path)
    assert re.search(r"DATA +[\d.]+ s/step", out) and "NETWORK  skipped: no GPU" in out
    assert "speed check: the data half only" in out and "FOLD 0" not in out
    check = {**check, 'SPEED_NETWORK = "gpu" ': 'SPEED_NETWORK = "always" '}
    out = run(WINDOWS, configure(WINDOWS.read_text(), check), {**env, "KNEE_WORKING": str(speed)}, tmp_path)
    assert re.search(r"DATA +[\d.]+ s/step", out)
    assert re.search(r"NETWORK +[\d.]+ s/step  resnet18 at 32 px on 1 GPU", out)
    assert re.search(r"NETWORK +[\d.]+ s/step  convnext_tiny at 32 px on 1 GPU", out)
    assert "the limit for resnet18:" in out and "FOLD 0" not in out
    assert not list(speed.glob("*.pt"))
    # a second run's predictions for a fold make the teacher ambiguous: refused
    (inputs / "another_run").mkdir()
    (inputs / "another_run" / "oof_fold0.csv").write_text((trained / "oof_fold0.csv").read_text())
    source = configure(WINDOWS.read_text(), teach)
    (tmp_path / "teach.py").write_text(source)
    result = subprocess.run([sys.executable, str(tmp_path / "teach.py")], capture_output=True, text=True,
                            timeout=300, env={**env, "KNEE_WORKING": str(taught)})
    assert result.returncode != 0 and "More than one run's held-out predictions" in result.stderr


@pytest.fixture(scope="module")
def teaching():
    namespace = {"np": np}
    source = WINDOWS.read_text()
    for name in ("check_teacher", "blend_targets"):
        exec(re.search(rf"def {name}\(.*?\n\n\n", source, re.S).group(0), namespace)
    return namespace


def test_teacher_targets_mix_report_and_teacher(teaching):
    report_t = np.array([[0.95, 0.10], [0.02, 0.0]], np.float32)
    report_w = np.array([[1, 1], [1, 0]], np.float32)            # study 2 has no report label for B
    teacher = np.array([[0.40, 0.80], [0.60, 0.30]], np.float32)
    t, w = teaching["blend_targets"](report_t, report_w, teacher, 0.5)
    np.testing.assert_allclose(t, [[0.675, 0.45], [0.31, 0.30]], rtol=1e-6)   # no label: the teacher alone
    assert (w == 1).all()
    # a study the teacher never saw keeps its report target and weight
    t, w = teaching["blend_targets"](report_t, report_w, np.full((2, 2), np.nan, np.float32), 0.5)
    np.testing.assert_array_equal(t, report_t)
    np.testing.assert_array_equal(w, report_w)


def test_teacher_must_cover_every_fold_once(teaching):
    check = teaching["check_teacher"]
    assert check({0: ["a"], 1: ["b"]}, 2) == ["a", "b"]
    with pytest.raises(FileNotFoundError, match=r"missing folds \[1\]"):
        check({0: ["a"]}, 2)
    with pytest.raises(ValueError, match="More than one run"):
        check({0: ["a", "c"], 1: ["b"]}, 2)


@pytest.fixture(scope="module")
def grading():
    source = WINDOWS.read_text()
    namespace = {"np": np, "pd": pd, "LABELS": ["A", "B"], "LABELS_FILE": "labels_llm2.csv"}
    exec(re.search(r"^GRADED_SOFT = .*$", source, re.M).group(0), namespace)
    for name in ("derived_targets", "check_graded", "check_coverage"):
        exec(re.search(rf"def {name}\(.*?\n\n\n", source, re.S).group(0), namespace)
    return namespace


def test_graded_targets_rank_major_above_minor(grading):
    # v13 (G1): an asserted finding's target follows its size; everything else as before
    frame = pd.DataFrame({"A__basis": ["asserted", "asserted", "asserted", "hedged", "denied", None],
                          "A__grade": ["major", "minor", "", "", "", ""],
                          "B__basis": ["asserted"] * 6, "B__grade": ["oddity", None, "major", "", "", ""]})
    soft = {"asserted": 0.95, "hedged": 0.75, "denied": 0.02}
    plain_t, plain_w = grading["derived_targets"](frame, soft)
    t, w = grading["derived_targets"](frame, soft, graded=True)
    np.testing.assert_allclose(t[:, 0], [0.95, 0.85, 0.90, 0.75, 0.02, 0.0], rtol=1e-6)
    np.testing.assert_allclose(t[:, 1], [0.90, 0.90, 0.95, 0.90, 0.90, 0.90], rtol=1e-6)  # unknown: no size
    np.testing.assert_array_equal(w, plain_w)                 # grading never changes which labels count
    np.testing.assert_allclose(plain_t[:, 0], [0.95, 0.95, 0.95, 0.75, 0.02, 0.0], rtol=1e-6)
    assert t[1, 0] > soft["hedged"]                           # minor is still above "hedged"


def test_graded_needs_grade_columns_and_counts_them(grading):
    frame = pd.DataFrame({"A__basis": ["asserted", "asserted", "denied"], "A__grade": ["major", "", "minor"],
                          "B__basis": ["asserted"] * 3, "B__grade": ["minor", "minor", None]})
    assert grading["check_graded"](frame, ["A", "B"]) == {"major": 1, "(no size)": 2, "minor": 2}
    with pytest.raises(ValueError, match="no grade columns"):
        grading["check_graded"](frame.drop(columns="B__grade"), ["A", "B"])


def test_a_label_file_missing_studies_is_refused(grading):
    # the folds are dealt from the pool: one missing study would shift every fold
    grading["check_coverage"](4349, 4349, "labels_llm2.csv")
    with pytest.raises(ValueError, match="labels for 2700 of the 4349"):
        grading["check_coverage"](2700, 4349, "labels_llm2.csv")


@pytest.mark.slow
def test_train_windows_does_not_start_a_fold_it_cannot_finish(tmp_path):
    inputs = tmp_path / "input"
    make_competition(inputs)
    (inputs / "labels_from_reports" / "labels_from_reports.csv").rename(
        inputs / "labels_from_reports" / "labels_llm.csv")
    env = {**os.environ, "KNEE_INPUT_ROOT": str(inputs), "CUDA_VISIBLE_DEVICES": ""}
    (inputs / "pre").mkdir()
    run(PREPROCESS, configure(PREPROCESS.read_text(), {
        "LIMIT = 50 ": "LIMIT = None ", "N_SLICES = 18 ": "N_SLICES = 3 ", "SIZE = 336 ": "SIZE = 32 ", 'CACHE_PLANES = ("Sagittal", "Coronal")': 'CACHE_PLANES = ("Sagittal", "Coronal", "Axial")',

        "CROP_MM = 140 ": "CROP_MM = 12 ", "WORKERS = 4 ": "WORKERS = 2 "}),
        {**env, "KNEE_WORKING": str(inputs / "pre")}, tmp_path)
    out = run(WINDOWS, configure(WINDOWS.read_text(), {
        "FOLDS = (0,) ": "FOLDS = (0, 1, 2) ", "N_FOLDS = 5": "N_FOLDS = 3", "EPOCHS = 8": "EPOCHS = 3",
        "SECOND_SERIES = True ": "SECOND_SERIES = False ", "BATCH = 8 ": "BATCH = 2 ",
        "MICRO_BATCH = 2 ": "MICRO_BATCH = 1 ", "PRETRAINED = True ": "PRETRAINED = False ",
        'BACKBONE = "convnext_tiny"': 'BACKBONE = "resnet18"', "WORKERS = 4": "WORKERS = 0",
        "TIME_BUDGET_MIN = 480 ": "TIME_BUDGET_MIN = 0.0001 "}), {**env, "KNEE_WORKING": str(tmp_path)}, tmp_path)
    assert "stopping fold 0" in out
    assert "not starting fold 1" in out and "FOLDS = (1, 2)" in out
    assert (tmp_path / "knee_model_fold0.pt").exists() and not (tmp_path / "knee_model_fold1.pt").exists()


def test_submission_gives_each_group_one_vote():
    source = SUBMIT.read_text()
    namespace = {"np": np, "LABELS": LABELS}
    exec(re.search(r"def average\(.*?\n\n\n", source, re.S).group(0), namespace)
    average = namespace["average"]
    ones, zeros = np.ones(len(LABELS)), np.zeros(len(LABELS))
    per_model = {0: {"a": ones, "b": ones}, 1: {"a": ones}, 2: {"a": zeros, "b": zeros}}
    # models 0 and 1 are two folds of one run; model 2 is another model
    grouped = average(per_model, ["a", "b", "c"], [[0, 1], [2]])
    assert np.allclose(grouped["a"], 0.5)                 # (mean of folds) and model 2, one vote each
    assert np.allclose(average(per_model, ["a"])["a"], 2 / 3)       # every model one vote
    assert np.allclose(grouped["b"], 0.5)                 # fold 1 missed b: its group still votes once
    assert np.allclose(grouped["c"], 0.5)                 # nobody read c: neutral


# --- 06_check_crop.py diagnostic ----------------------------------------------------------
def test_crop_check_finds_tissue_cut_at_the_front_edge(tmp_path):
    pre = tmp_path / "input" / "preprocess_images"
    pre.mkdir(parents=True)
    n, size = 10, 32
    cache = np.zeros((n, 3, 4, size, size), np.uint8)
    cache[:, :, :, 8:24, 8:24] = 120                 # a knee in the middle: no edge touched
    cache[:3, 0, :, 6:26, 0:20] = 120                # studies 0-2: sagittal tissue runs into the LEFT edge
    cache[0, 2, :, 0:10, 8:24] = 120                 # study 0: axial tissue runs into the TOP edge
    cache[5, 1] = 0                                  # study 5 has no coronal series
    np.save(pre / "cache_images.npy", cache)
    planes = [7] * n
    planes[5] = 0b101
    pd.DataFrame({"index": range(n), ID: [f"s{i}" for i in range(n)], "planes": planes}).to_csv(
        pre / "cache_index.csv", index=False)
    (pre / "cache_config.json").write_text(json.dumps(
        {"n_studies": n, "n_slices": 4, "size": size, "crop_mm": 12, "script_version": "test"}))
    result = subprocess.run([sys.executable, str(KAGGLE / "06_check_crop.py")], capture_output=True,
                            text=True, timeout=120,
                            env={**os.environ, "KNEE_INPUT_ROOT": str(tmp_path / "input"),
                                 "KNEE_WORKING": str(tmp_path)})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert out.startswith("06_check_crop.py  v3")
    assert "SAGITTAL FRONT cut in 30.0% of studies (back 0.0%); AXIAL FRONT cut in 10.0%." in out
    assert "often cuts the front" in out
    assert "Coronal  (9 studies)" in out                     # a missing series is not counted
    assert re.search(r"Coronal.*\n.*\n.*\n.*\n\s+bottom.*tissue at the edge\s+0\.0%", out)
    assert (tmp_path / "crop_check_0_worst_front.png").exists()
    assert "SIDE BY SIDE" not in out                          # only one cache attached

    # a second, better-centred cache attached beside it: both checked, side by side
    trial = tmp_path / "input" / "trial"
    trial.mkdir()
    centred = np.zeros_like(cache)
    centred[:, :, :, 8:24, 8:24] = 120
    np.save(trial / "cache_images.npy", centred)
    for name in ("cache_index.csv", "cache_config.json"):
        (trial / name).write_text((pre / name).read_text())
    result = subprocess.run([sys.executable, str(KAGGLE / "06_check_crop.py")], capture_output=True,
                            text=True, timeout=120,
                            env={**os.environ, "KNEE_INPUT_ROOT": str(tmp_path / "input"),
                                 "KNEE_WORKING": str(tmp_path)})
    assert result.returncode == 0, result.stderr[-3000:]
    table = result.stdout[result.stdout.index("SIDE BY SIDE"):]
    assert re.search(r"30\.0%\s+0\.0%\s+10\.0%\s+\[0\]", table)
    assert re.search(r"0\.0%\s+0\.0%\s+0\.0%\s+\[1\]", table)


# --- 07_compare_oof.py diagnostic ---------------------------------------------------------
COMPARE = KAGGLE / "07_compare_oof.py"


def test_compare_oof_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    namespace = {"np": np}
    exec(re.search(r"def auc\(.*?\n\n\n", COMPARE.read_text(), re.S).group(0), namespace)
    rng = np.random.default_rng(3)
    for _ in range(20):
        truth = rng.integers(0, 2, 60)
        score = rng.integers(0, 6, 60).astype(float)          # many ties
        assert namespace["auc"](truth, score) == pytest.approx(roc_auc_score(truth, score))


def _oof_inputs(root, same):
    rng = np.random.default_rng(0)
    comp = root / "competitions" / "knee"
    comp.mkdir(parents=True)
    (comp / "train_series.csv").write_text(f"{ID}\n")
    n, real_n = 600, 58
    ids = [f"s{i}" for i in range(n)]
    real_ids = [f"r{i}" for i in range(real_n)]
    truth = rng.integers(0, 2, (n, len(LABELS)))
    real_truth = rng.integers(0, 2, (real_n, len(LABELS)))
    pd.DataFrame({ID: ids + real_ids, **{label: [np.nan] * n + list(real_truth[:, j])
                                         for j, label in enumerate(LABELS)}}).to_csv(comp / "train.csv",
                                                                                     index=False)
    labels = root / "labels_llm"
    labels.mkdir()
    frame = pd.DataFrame({ID: ids})
    for j, label in enumerate(LABELS):
        frame[f"{label}__basis"] = np.where(truth[:, j] == 1, "asserted", "absent")
    frame.loc[:9, f"{LABELS[0]}__basis"] = "no_text"              # unscored, as in training
    frame.to_csv(labels / "labels_llm.csv", index=False)
    noise_a = rng.normal(0, 1.0, truth.shape)
    noise_b = noise_a if same else rng.normal(0, 1.0, truth.shape)
    real_a, real_b = rng.normal(0, 1.0, real_truth.shape), rng.normal(0, 1.0, real_truth.shape)
    for name, noise, real_noise in (("knee-model-t6-fold0", noise_a, real_a),
                                    ("knee-model-t7-fold0", noise_b, real_a if same else real_b)):
        folder = root / name
        folder.mkdir()
        pd.DataFrame({ID: ids, **{label: truth[:, j] + noise[:, j] for j, label in enumerate(LABELS)},
                      "fold": 0}).to_csv(folder / "oof_fold0.csv", index=False)
        pd.DataFrame({ID: real_ids, **{label: real_truth[:, j] + real_noise[:, j]
                                       for j, label in enumerate(LABELS)}, "fold": 0}).to_csv(
            folder / "real_fold0.csv", index=False)


def _run_compare(tmp_path, settings):
    source = configure(COMPARE.read_text(), settings)
    (tmp_path / "compare.py").write_text(source)
    return subprocess.run([sys.executable, str(tmp_path / "compare.py")], capture_output=True, text=True,
                          timeout=300, env={**os.environ, "KNEE_INPUT_ROOT": str(tmp_path / "input")})


@pytest.mark.parametrize("same", [False, True])
def test_compare_oof_says_whether_an_average_helps(tmp_path, same):
    _oof_inputs(tmp_path / "input", same)
    result = _run_compare(tmp_path, {'BASELINE = "knee-model-t6-fold0"': 'BASELINE = ""',
                                     "MIN_GAIN = 0.01 ": "MIN_GAIN = 0.005 "})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert out.startswith("07_compare_oof.py  v3")
    assert "FOLD 0: knee-model-t6-fold0, knee-model-t7-fold0" in out
    assert "DERIVED AUC on fold 0's held-out studies" in out and "REAL AUC on the 58" in out
    if same:                                   # identical opinions: averaging cannot help
        assert "average minus" in out and "does not beat the better run (+0.0000)" in out
        assert "(Spearman, mean over findings): 1.000" in out
    else:                                      # independent mistakes: the average helps, clearly
        assert "Worth training the other folds" in out


@pytest.mark.parametrize("better", [True, False])
def test_compare_oof_judges_a_challenger_on_the_58(tmp_path, better):
    # T9's rule: the challenger must beat the baseline on the 58 by MIN_GAIN, paired.
    root = tmp_path / "input"
    _oof_inputs(root, same=False)
    real = pd.read_csv(root / "knee-model-t7-fold0" / "real_fold0.csv")
    truth = pd.read_csv(next(root.glob("competitions/*/train.csv"))).dropna(subset=[LABELS[0]])
    rng = np.random.default_rng(5)
    noise = 0.15 if better else 1.0                       # a much better ranker, or an equal one
    real[LABELS] = truth[LABELS].to_numpy() + rng.normal(0, noise, (len(real), len(LABELS)))
    real.to_csv(root / "knee-model-t7-fold0" / "real_fold0.csv", index=False)
    result = _run_compare(tmp_path, {})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert "derived section is shown for information only" in out
    assert "judged on the 58): knee-model-t7-fold0 minus knee-model-t6-fold0 = " in out
    assert ("PASS" if better else "FAIL") + ": the rule asks for at least 0.01" in out


def test_compare_oof_can_judge_the_average_against_the_baseline(tmp_path):
    # B1's rule: does AVERAGING the new run with the baseline beat the baseline?
    # A run whose mistakes differ from the baseline's helps the average.
    root = tmp_path / "input"
    _oof_inputs(root, same=False)
    result = _run_compare(tmp_path, {'CHALLENGER = "run" ': 'CHALLENGER = "average" '})
    assert result.returncode == 0, result.stderr[-3000:]
    out = result.stdout
    assert ("judged on the 58): the average of knee-model-t7-fold0 and knee-model-t6-fold0 minus"
            " knee-model-t6-fold0 = ") in out
    gain = float(re.search(r"minus knee-model-t6-fold0 = ([+-][\d.]+)", out).group(1))
    assert gain > 0.01                               # two independent noisy readers: averaging helps
    assert "PASS: the rule asks for at least 0.01" in out


def test_compare_oof_baseline_must_match_one_run(tmp_path):
    _oof_inputs(tmp_path / "input", same=False)
    result = _run_compare(tmp_path, {'BASELINE = "knee-model-t6-fold0"': 'BASELINE = "knee-model"'})
    assert result.returncode != 0 and "must match exactly one attached run" in result.stderr


# --- finding inputs without walking the DICOM folders ----------------------------------
# On Kaggle every folder listing is a network round trip, and the first
# submission spent 14 minutes walking 29,000 DICOM folders to find three files.
def test_find_file_never_enters_the_dicom_folders(vol, tmp_path):
    hidden = tmp_path / "competitions" / "rsna" / "train_series" / "1.2" / "1.2.3"
    hidden.mkdir(parents=True)
    (hidden / "knee_model_best.pt").touch()
    assert vol.find_file("knee_model_best.pt", tmp_path) is None


def test_find_file_prefers_the_shallowest_copy(vol, tmp_path):
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "sample_submission.csv").touch()
    (tmp_path / "z").mkdir()
    (tmp_path / "z" / "sample_submission.csv").touch()
    assert vol.find_file("sample_submission.csv", tmp_path) == tmp_path / "z" / "sample_submission.csv"


def test_training_search_never_enters_the_dicom_folders(tmp_path):
    source = TRAIN.read_text()
    function = re.search(r"SKIP_DIRS = .*?\n\n\ndef find_file\(.*?raise FileNotFoundError\(.*?\)\n",
                         source, re.S).group(0)
    namespace = {"os": os, "Path": Path, "INPUT_ROOT": tmp_path}
    exec(function, namespace)
    hidden = tmp_path / "comp" / "test_series" / "9"
    hidden.mkdir(parents=True)
    (hidden / "cache_images.npy").touch()
    with pytest.raises(FileNotFoundError):
        namespace["find_file"]("cache_images.npy", "the preprocess notebook")
    (tmp_path / "prep").mkdir()
    (tmp_path / "prep" / "cache_images.npy").touch()
    assert namespace["find_file"]("cache_images.npy", "x") == tmp_path / "prep" / "cache_images.npy"


def test_train_step_is_the_window_pass_and_stays_single_without_two_gpus(mdl):
    # v6 trains through TrainStep so DataParallel can split it across GPUs. It
    # must give exactly what forward_windows gives, and without two GPUs the
    # step must be the plain module (the CPU tests and a one-GPU session).
    source = WINDOWS.read_text()
    namespace = {"nn": torch.nn, "torch": torch, "MULTI_GPU": True}
    for name in ("class TrainStep", "def spread"):
        exec(re.search(rf"{name}\(.*?\n\n\n", source, re.S).group(0), namespace)
    net = mdl.WindowNet(len(LABELS), n_slots=3, backbone="resnet18", image_size=32).eval()
    windows = torch.randint(0, 255, (2, 4, 3, 32, 32), dtype=torch.uint8)
    slots = torch.tensor([[0, 1, 2, 0], [1, 1, 2, 2]])
    valid = torch.tensor([[True, True, False, True], [True, True, True, True]])
    step = namespace["TrainStep"](net)
    with torch.no_grad():
        torch.testing.assert_close(step(windows, slots, valid), net.forward_windows(windows, slots, valid))
    if torch.cuda.device_count() < 2:
        assert namespace["spread"](step) is step
    assert "logits = step(windows[piece], slots[piece], valid[piece])" in source
    assert "predict(infer, valid_loader)" in source and "predict(infer, real_loader)" in source


def test_convnext_small_builds_offline_with_768_features(mdl):
    encoder, dim = mdl.build_encoder("convnext_small", pretrained=False, image_size=32)
    assert dim == 768 and sum(p.numel() for p in encoder.parameters()) > 45e6
    net = mdl.WindowNet(len(LABELS), n_slots=6, backbone="convnext_small", image_size=32).eval()
    with torch.no_grad():
        out = net(torch.randint(0, 255, (1, 6, 4, 32, 32), dtype=torch.uint8), torch.ones(1, 6, dtype=torch.bool))
    assert out.shape == (1, len(LABELS)) and torch.isfinite(out).all()


def test_gradient_checkpointing_changes_memory_not_gradients(mdl):
    # v7's GRAD_CHECKPOINT recomputes activations instead of storing them. The
    # gradients must be exactly those of a normal backward pass.
    torch.manual_seed(0)
    encoder, _ = mdl.build_encoder("convnext_small", pretrained=False, image_size=64)
    x = torch.randn(2, 3, 64, 64)
    encoder(x).sum().backward()
    plain = [p.grad.clone() for p in encoder.parameters()]
    encoder.zero_grad()
    encoder.set_grad_checkpointing(True)
    encoder(x).sum().backward()
    for a, b in zip(plain, (p.grad for p in encoder.parameters())):
        torch.testing.assert_close(a, b)
    source = WINDOWS.read_text()
    assert "model.encoder.set_grad_checkpointing(True)" in source


def test_two_gpus_stay_off_by_default():
    # Measured on Kaggle (4 Oct): DataParallel made a step 14x slower (1.7 -> 23.3 s).
    assert re.search(r"^MULTI_GPU = False ", WINDOWS.read_text(), re.M)
