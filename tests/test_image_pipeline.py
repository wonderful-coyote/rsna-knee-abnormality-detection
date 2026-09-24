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
    assert block(TRAIN, "model") == block(SUBMIT, "model")


def test_label_lists_agree_with_the_labels_script(mdl):
    source = (KAGGLE / "labels_from_reports.py").read_text()
    labels_ns: dict = {}
    exec(re.search(r"LABELS = \[.*?\]", source, re.S).group(0), labels_ns)
    assert mdl.LABELS == labels_ns["LABELS"] == LABELS


@pytest.mark.parametrize("path", [KAGGLE / "labels_from_reports.py", PREPROCESS, TRAIN, SUBMIT])
def test_every_script_prints_its_version(path):
    # The user once ran a stale copy from an old browser tab. The first line of
    # output now says which version ran.
    text = path.read_text()
    assert re.search(r'^SCRIPT_VERSION = "', text, re.M)
    assert "print(SCRIPT_VERSION)" in text


# --- synthetic DICOM writer -----------------------------------------------------
def write_dicom(path, pixels, row, col, position, laterality="", description="",
                instance=1):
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
    ds.PixelSpacing = [0.5, 0.5]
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
                 bright=False, reverse_files=False, flip_row=False, offset_x=0.0):
    row, col, axis = PLANE_GEOMETRY[plane]
    if flip_row:
        row = tuple(-v for v in row)
    order = range(n)[::-1] if reverse_files else range(n)
    for file_index, k in enumerate(order):
        # Pixels depend on the slice's POSITION, not on file order, so a
        # series written in reverse holds the same anatomy.
        pixels = np.random.default_rng((seed, k)).integers(-50, 400, (size, size))
        pixels[:, :3] = 2000 if bright else pixels[:, :3]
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


# --- 3. end to end ---------------------------------------------------------------------
def configure(source, replacements):
    # Anchored to the start of a line, so a comment that quotes a setting
    # ("LIMIT = 50 below") is not what gets changed.
    for old, new in replacements.items():
        source, count = re.subn(rf"^{re.escape(old)}", new, source, count=1, flags=re.M)
        assert count == 1, f"setting line not found: {old!r}"
    return source


def make_competition(root, n_train=12, n_test=3):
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
                                 seed=s * 10 + p,
                                 # study 3 has no side tag: its side must come from position
                                 laterality="" if s == 3 else ("L" if s % 2 else "R"),
                                 offset_x=-80.0 if s == 3 else 0.0)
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
    out = run(PREPROCESS, configure(PREPROCESS.read_text(), {
        "LIMIT = 50 ": "LIMIT = None ", "N_SLICES = 24 ": "N_SLICES = 4 ",
        "SIZE = 160 ": "SIZE = 32 ", "WORKERS = 4 ": "WORKERS = 2 "}),
        {**env, "KNEE_WORKING": str(pre_out)}, tmp_path)
    assert out.splitlines()[0].startswith("preprocess_images.py  v")
    index = pd.read_csv(pre_out / "cache_index.csv")
    cache = np.load(pre_out / "cache_images.npy", mmap_mode="r")
    assert cache.shape == (12, 3, 4, 32, 32)
    assert index.loc[1, "planes"] == 1                         # sagittal only
    assert set(index["planes"]) == {1, 7}
    assert set(index["laterality"]) == {"L", "R"}
    assert index.loc[3, "laterality"] == "R" and index.loc[3, "laterality_source"] == "position"
    assert (index["error"].fillna("") == "").all()

    # step 3
    train_out = inputs / "train_image_model"
    train_out.mkdir()
    out = run(TRAIN, configure(TRAIN.read_text(), {
        "EPOCHS = 12": "EPOCHS = 1", "BATCH = 4 ": "BATCH = 2 ",
        "PRETRAINED = True ": "PRETRAINED = False ", "VALID_FRACTION = 0.1 ": "VALID_FRACTION = 0.34 ",
        "WORKERS = 2": "WORKERS = 0"}),
        {**env, "KNEE_WORKING": str(train_out)}, tmp_path)
    assert "6 studies with real labels held out" in out
    saved = torch.load(train_out / "knee_model_best.pt", map_location="cpu", weights_only=False)
    assert saved["labels"] == LABELS and saved["n_slices"] == 4 and saved["size"] == 32

    # step 4
    sub_out = tmp_path / "submission"
    sub_out.mkdir()
    run(SUBMIT, configure(SUBMIT.read_text(), {"WORKERS = 4": "WORKERS = 2"}),
        {**env, "KNEE_WORKING": str(sub_out)}, tmp_path)
    sample = pd.read_csv(inputs / "competitions" / "rsna-knee-abnormality-detection"
                         / "sample_submission.csv")
    submission = pd.read_csv(sub_out / "submission.csv")
    assert list(submission.columns) == list(sample.columns)
    assert submission[ID].tolist() == sample[ID].tolist()
    values = submission[LABELS].to_numpy()
    assert np.isfinite(values).all() and ((values > 0) & (values < 1)).all()
    assert not np.allclose(values, 0.5)         # predictions came from the model, not the fallback


@pytest.mark.slow
def test_submission_matches_training_preprocessing(tmp_path, vol):
    # The same study prepared by the training path and the submission path
    # must give identical pixels - that is the whole point of the shared block.
    inputs = tmp_path / "input"
    comp = make_competition(inputs, n_train=2, n_test=1)
    series = pd.read_csv(comp / "train_series.csv", dtype=str)
    series["Fluid_Sensitive"] = series["Fluid_Sensitive"].astype(int)
    sub = load_block(SUBMIT, "volume")
    a, meta_a = vol.prepare_study(comp, "train", "1.9.False.0", series, 4, 32)
    b, meta_b = sub.prepare_study(comp, "train", "1.9.False.0", series, 4, 32)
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
