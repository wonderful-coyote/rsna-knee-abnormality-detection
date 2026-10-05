# =============================================================================
# MAKE SUBMISSION  -  step 4 of 4, one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator GPU,  Internet OFF (the competition requires it)
#   + Add Input -> the competition
#   + Add Input -> Your Work -> train_image_model       (step 3; or train_windows for T6)
#   ENSEMBLE: attach several trained models and their predictions are averaged.
#   Kaggle attaches one version per notebook, so to add an older model, open
#   that training version -> Output -> "New Dataset" (keep it Private), then
#   + Add Input -> Your Work -> Datasets -> that dataset.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# Reads each test study's DICOMs with EXACTLY the code step 2 used (the volume
# block below is a copy, and a test in the repo fails if the copies differ),
# runs the trained model(s), and writes submission.csv.
#
# v7: every attached knee_model_best.pt is used, and their probabilities are
# averaged (an ENSEMBLE). Two models that saw the data differently make partly
# different mistakes, and averaging cancels some of them. Before predicting the
# test set, each model and the average are scored on the 58 expert-labelled
# studies (REAL AUC), so you can see whether the ensemble helps before spending
# a submission. The same run checks that this script prepares images exactly as
# training did: each model's REAL AUC here should match the one it saved.
#
# v8: a model trained with a second series per plane (train v8, 6 slots) gets
# both series prepared for every test study; older 3-slot models are unchanged.
# v9: models may use the DINOv2 backbone (train v9). Its network is built empty
# (nothing downloaded: Internet is off) and filled with the checkpoint's weights.
# v10: T6 models (train_windows.py): 2.5-D windows, one attention per finding,
# images prepared from the middle part of each series (span). Every
# knee_model_fold<k>.pt is used as well as knee_model_best.pt, so the five fold
# models of one run are averaged together with any older model attached.
# v11: WEIGHTING. With five T6 folds and T2, T3, T4 attached, "every model one
# vote" would give the folds 5/8 of the average only because T6 was cut into
# five pieces. "group" averages the folds first, then treats T6 as one member
# like any other model. The check on the 58 prints the ensemble both ways.
# v12: each model's crop centre (preprocess v8: the image centre; older
# models: the bright region, "knee") is prepared exactly as it was trained.
#
# When you run it, you will see only 3 test studies. That is the public
# sample. When you SUBMIT, Kaggle re-runs this notebook on the hidden test
# set, so the real run is longer and may meet images the sample did not have.
# The code is written for that: a study it cannot read gets a neutral 0.5
# instead of crashing the whole submission.
# =============================================================================
#
# PIPELINE - four notebooks, run in this order:
#
#   1  labels_from_reports.py   CPU  Internet OFF   reports        -> labels CSV
#   2  preprocess_images.py     CPU  Internet OFF   569 GB DICOMs  -> ~8 GB image cache 
#   3  train_image_model.py     GPU  Internet ON    labels + cache -> model checkpoint
#   4  make_submission.py       GPU  Internet OFF   model + test   -> submission.csv
#
# Steps 1 and 2 do not depend on each other: run them at the same time.
#
# Each later step reads an earlier step's SAVED OUTPUT. To make output
# available: in the finished notebook click  Save Version -> Save & Run All.
# It runs in the background and you can close the tab. Then in the next
# notebook:  + Add Input -> Your Work -> pick that notebook.
# Nothing is downloaded and nothing is uploaded.

# =============================================================================
# SETTINGS - the only lines you should normally change
# =============================================================================
SCRIPT_VERSION = "make_submission.py  v13  (2026-10-05)"

BATCH = 8
WORKERS = 4
CHECK_ON_REAL = True    # score each model and the ensemble on the 58 before predicting
WEIGHTING = "group"     # "group": the folds of one training run share ONE vote, every other
                        # model has its own; "model": every model one vote (v7 to v10)
TTA_MIRROR = False      # v13: also score every study MIRRORED (as if it were the other knee) and
                        # average the two. Only for models trained without mirroring. Turn on only
                        # once train_windows' EVALUATE verdict has passed (guide 15.7).

# ==== SHARED BLOCK: volume ===================================================
# This block is IDENTICAL in preprocess_images.py and make_submission.py, and a
# test in the repo fails if the two copies ever differ. It is the code that
# turns raw DICOM files into model input. If training images and test images
# were prepared even slightly differently, the model would be judged on
# pictures unlike the ones it learned from - and nothing would crash.
import os
import re as _re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
ID = "StudyInstanceUID"
PLANES = ("Sagittal", "Coronal", "Axial")


# The DICOM folders hold 819,640 files in about 29,000 folders. Kaggle serves
# inputs from network storage, where listing one folder is a round trip, so a
# search that walks into them costs minutes. The first submission spent 14 of
# its 14 minutes here: sorted(rglob(...)) has to finish the whole walk before
# it can return anything. So: shallowest folders first, never into these.
SKIP_DIRS = {"train_series", "test_series"}
MAX_DEPTH = 6


def find_file(name, root=None):
    """First file with this exact name under the inputs, shallowest first.

    Kaggle mounts competitions, datasets and notebook outputs at different
    depths, so searching is more reliable than guessing a path. The search
    goes level by level and never enters the DICOM folders.
    """
    level = [Path(root or INPUT_ROOT)]
    for _ in range(MAX_DEPTH):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name == name and entry.is_file():
                    return Path(entry.path)
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in SKIP_DIRS]
        level = deeper
    return None


def find_competition_dir():
    # train_series.csv exists only in the competition data, so it cannot be
    # confused with a train.csv from some other attached input.
    hit = find_file("train_series.csv")
    if hit is None:
        raise FileNotFoundError("Competition data not attached. + Add Input -> the competition.")
    return hit.parent


def _dicom_files(folder):
    # Test the NAME, never Path.suffix: every id here is a dotted UID, so
    # .suffix returns a fragment of the UID rather than ".dcm".
    return sorted(p for p in folder.iterdir() if p.name.lower().endswith(".dcm"))


def _orientation(ds):
    try:
        values = [float(v) for v in ds.ImageOrientationPatient]
        return np.array(values[:3]), np.array(values[3:])
    except Exception:
        return None, None


def _stack_position(ds):
    """Where this slice sits in the stack, measured along a FIXED patient axis.

    The stacking direction is the slice normal, but its SIGN depends on how the
    scanner chose to describe the image, so sorting by position-along-normal
    runs medial-to-lateral on one scanner and lateral-to-medial on the next.
    Sorting by the raw coordinate on the normal's dominant axis (x for
    sagittal, y for coronal, z for axial) gives the same direction everywhere.
    """
    row, col = _orientation(ds)
    try:
        position = [float(v) for v in ds.ImagePositionPatient]
        axis = int(np.argmax(np.abs(np.cross(row, col))))
        return position[axis]
    except Exception:
        return float(getattr(ds, "InstanceNumber", 0) or 0)


# Which plane a series REALLY is, from where its slices face. The slice
# normal (row direction x column direction) points mostly along x for a
# sagittal stack, y for coronal, z for axial. The CSV's Anatomical_Plane
# label was trusted until a v4 preview showed an axial image in a coronal
# slot. Knee planes are often tilted 10-20 degrees (along the ACL, along the
# back of the condyles), which still leaves the main component above 0.9; only
# a normal clearly along ONE axis (component >= 0.8, about 37 degrees) is
# allowed to overrule the label.
AXIS_PLANE = ("Sagittal", "Coronal", "Axial")


class PlaneMismatch(ValueError):
    """The series' own orientation says it is a different plane from its label."""


def plane_from_orientation(ds, clear=0.8):
    """'Sagittal' | 'Coronal' | 'Axial' from the header's geometry, or None if unclear."""
    row, col = _orientation(ds)
    if row is None:
        return None
    normal = np.cross(row, col)
    length = float(np.linalg.norm(normal))
    if length == 0:
        return None
    normal = np.abs(normal) / length
    axis = int(np.argmax(normal))
    return AXIS_PLANE[axis] if normal[axis] >= clear else None


# A series more than this far from its plane is OBLIQUE: a special-purpose
# stack such as "cor_obl_ACL", tilted about 33 degrees to follow the ACL, with
# 16 slices around the notch. The v4 preview showed one: it was the first
# fat-suppressed coronal series in the CSV, so it was picked over the standard
# 32-slice coronal behind it, and its middle slice looked like an axial image.
# Routine knee planes are tilted 5-15 degrees.
STANDARD_TILT_DEGREES = 20.0


def tilt_degrees(ds, plane):
    """How far this series' slices are tilted from the pure plane, or None."""
    row, col = _orientation(ds)
    if row is None:
        return None
    normal = np.cross(row, col)
    length = float(np.linalg.norm(normal))
    if length == 0:
        return None
    along = min(1.0, abs(float(normal[AXIS_PLANE.index(plane)])) / length)
    return float(np.degrees(np.arccos(along)))


def _tilted_series(series_dirs, plane):
    """Series ids (from {id: folder}) that are oblique, or whose geometry is unknown.

    One header per series, no pixels: cheap next to loading the series.
    """
    tilted = set()
    for series_id, folder in series_dirs.items():
        try:
            first = _dicom_files(folder)[0]
            degrees = tilt_degrees(pydicom.dcmread(str(first), stop_before_pixels=True), plane)
        except Exception:
            degrees = None
        if degrees is None or degrees > STANDARD_TILT_DEGREES:
            tilted.add(series_id)
    return tilted


LATERALITY_WORDS = {
    "R": ("right", "rechts", "derecha", "derecho", "droit", "droite", "destro", "rt"),
    "L": ("left", "links", "izquierda", "izquierdo", "gauche", "sinistro", "lt"),
}
# Turkish "sag" (right) is deliberately absent: without its accent it is the
# universal abbreviation for SAGITTAL in series descriptions.


# Which knee, from WHERE it sits. DICOM's x axis runs towards the patient's
# LEFT, and scanners place the imaged knee off the body's midline, so right
# knees sit at negative x and left knees at positive x. Measured on 202
# training knees whose side a report or tag confirmed (03_which_knee.py):
# right median -76 mm, left median +78 mm, about 98% on the expected side.
# Within this margin of zero the evidence is too weak to act on.
POSITION_MARGIN_MM = 20.0


def _centre_x(ds):
    """x (mm) of the image's centre in patient coordinates, or None."""
    row, col = _orientation(ds)
    try:
        corner = float(ds.ImagePositionPatient[0])
        row_spacing, col_spacing = (float(v) for v in ds.PixelSpacing)
        return (corner + row[0] * (int(ds.Columns) - 1) / 2 * col_spacing
                + col[0] * (int(ds.Rows) - 1) / 2 * row_spacing)
    except Exception:
        return None


def side_from_position(centre_x):
    if centre_x is None or not np.isfinite(centre_x) or abs(centre_x) < POSITION_MARGIN_MM:
        return "U"
    return "R" if centre_x < 0 else "L"


def detect_laterality(ds):
    """('R' | 'L' | 'U', where the answer came from). Tags first, text second."""
    for tag in ("Laterality", "ImageLaterality", "FrameLaterality"):
        value = str(getattr(ds, tag, "") or "").strip().upper()
        if value in ("R", "L"):
            return value, tag
    text = " ".join(
        str(getattr(ds, t, "") or "")
        for t in ("StudyDescription", "SeriesDescription", "ProtocolName", "BodyPartExamined")
    ).lower()
    found = {
        side for side, words in LATERALITY_WORDS.items()
        if _re.search(r"(?<![a-z])(?:" + "|".join(words) + r")(?![a-z])", text)
    }
    if len(found) == 1:
        return found.pop(), "description"
    return "U", ("conflict" if found else "unknown")


def candidate_series(series_rows, plane, group="primary", tilted=()):
    """Series ids for one plane, in the order to try them.

    primary:   fluid-sensitive first, then anything else in the plane. This is
               the one series per plane every model so far has used.
    secondary: the series that are NOT fluid-sensitive (T1, plain PD, T2), for
               a second slot per plane. If the plane has no fluid-sensitive
               series, primary already took the first of these, so secondary
               starts from the next one and never repeats primary's choice.

    tilted: series ids known to be OBLIQUE (see _tilted_series). Within each
    kind they go after the standard ones, keeping the CSV order otherwise.

    Fluid-sensitive and fat-suppressed are the same column in this dataset -
    they agree on all 24,371 series - so one preference covers both.
    """
    rows = series_rows[series_rows["Anatomical_Plane"] == plane]
    preferred = [str(s) for s in rows[rows["Fluid_Sensitive"] == 1]["SeriesInstanceUID"]]
    rest = [str(s) for s in rows[rows["Fluid_Sensitive"] != 1]["SeriesInstanceUID"]]
    # sorted() keeps equal keys in their original order: standard first, then oblique.
    preferred = sorted(preferred, key=lambda s: s in tilted)
    rest = sorted(rest, key=lambda s: s in tilted)
    if group == "primary":
        return preferred + rest
    if group == "secondary":
        return rest if preferred else rest[1:]
    raise ValueError(f"unknown series group {group!r}")


def _pixel_spacing(ds):
    """(mm between rows, mm between columns), or None if the header lacks it."""
    try:
        row_mm, col_mm = (float(v) for v in ds.PixelSpacing)
        return (row_mm, col_mm) if row_mm > 0 and col_mm > 0 else None
    except Exception:
        return None


def _to_physical_grid(frame, spacing, pixel_mm):
    """Resample one slice so every pixel covers pixel_mm x pixel_mm of the patient.

    Scanners use different fields of view and matrix sizes, so the same
    meniscus can be 40 pixels wide on one and 90 on another. On a fixed
    physical grid it is the same size everywhere. Area averaging when
    shrinking (no jagged artefacts), linear interpolation when enlarging.
    """
    height = max(1, int(round(frame.shape[0] * spacing[0] / pixel_mm)))
    width = max(1, int(round(frame.shape[1] * spacing[1] / pixel_mm)))
    shrinking = height * width < frame.shape[0] * frame.shape[1]
    return cv2.resize(frame, (width, height),
                      interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)


def _window(length, centre, size):
    """(source start, source end, destination start) for one axis of a crop.

    Longer than the window: take `size` pixels centred on `centre`, slid back
    inside the image rather than padding past its edge. Shorter: keep it all
    and centre it in the window; the rest stays zero.
    """
    if length <= size:
        return 0, length, (size - length) // 2
    start = int(np.clip(round(centre - size / 2), 0, length - size))
    return start, start + size, 0


CROP_CENTRES = ("knee", "image")


def _crop_on_knee(volume, size, centre_on="knee"):
    """Cut the same size x size window from every slice.

    centre_on="knee" (v4 to v7): centred on the bright part of the average of
    all slices (MRI background is dark, tissue is not); if that finds almost
    nothing, the image centre. In SIDE views this centre sits BEHIND the
    joint, because the calf and thigh muscles behind the knee are far bulkier
    than the thin kneecap region in front: 06_check_crop found the front of
    the knee cut off in 37% of sagittal pictures at 140 mm.
    centre_on="image" (v8): the scanner's own image centre. Radiographers
    centre the scan on the knee joint, and it is what the strongest measured
    design used.
    """
    if centre_on not in CROP_CENTRES:
        raise ValueError(f"crop centre must be one of {CROP_CENTRES}, not {centre_on!r}")
    image_centre = ((volume.shape[1] - 1) / 2, (volume.shape[2] - 1) / 2)
    centre = image_centre
    if centre_on == "knee":
        projection = volume.mean(axis=0)
        low, high = np.percentile(projection, [1, 99])
        ys, xs = np.nonzero(projection > low + 0.2 * (high - low))
        if high > low and len(ys) >= 0.01 * projection.size:
            centre = (ys.mean(), xs.mean())
    y0, y1, dy = _window(volume.shape[1], centre[0], size)
    x0, x1, dx = _window(volume.shape[2], centre[1], size)
    out = np.zeros((volume.shape[0], size, size), volume.dtype)
    out[:, dy:dy + y1 - y0, dx:dx + x1 - x0] = volume[:, y0:y1, x0:x1]
    return out


def slice_positions(n_available, n_slices, span=None):
    """Which of a series' ordered slices to keep: n_slices evenly spaced.

    span=None spreads them over the whole series (v2 to v6). span=(0.15, 0.85)
    keeps them within the middle 70%: the first and last slices of a knee
    series are mostly soft tissue beside the joint, so the same number of
    slices lands closer together, where the findings are. Adjacent kept slices
    are then close enough to stack three of them as one 2.5-D window.
    """
    first, last = (0.0, 1.0) if span is None else span
    return np.linspace(first * (n_available - 1), last * (n_available - 1),
                       n_slices).round().astype(int)


def load_series(series_dir, n_slices, size, crop_mm=None, expect_plane=None, span=None,
                crop_centre="knee"):
    """One series -> (uint8 array (n_slices, size, size), first header, centre x in mm).

    crop_mm=None: each whole slice is shrunk to size x size (every model up to
    and including the 0.886 submission was trained this way).
    crop_mm=160:  each slice is put on a fixed grid of crop_mm / size mm per
    pixel, and a size x size window (crop_mm x crop_mm of patient) is cut
    around the knee. Smaller fields of view are padded with zeros.
    expect_plane: raise PlaneMismatch, before any pixels are read, if the
    series' geometry clearly says it is another plane.
    span: which part of the series the slices come from (slice_positions).
    crop_centre: where the crop window is centred (_crop_on_knee).
    """
    paths = _dicom_files(series_dir)
    if not paths:
        raise FileNotFoundError(f"no .dcm files in {series_dir}")

    # Headers first (cheap), pixels only for the slices we keep. A 160-slice
    # series keeps 24; reading all 160 pixel arrays would waste most of the time.
    headers = [(pydicom.dcmread(str(p), stop_before_pixels=True), p) for p in paths]
    shape = Counter((int(h.Rows), int(h.Columns)) for h, _ in headers).most_common(1)[0][0]
    headers = [(h, p) for h, p in headers if (int(h.Rows), int(h.Columns)) == shape]
    headers.sort(key=lambda hp: _stack_position(hp[0]))
    if expect_plane:
        actual = plane_from_orientation(headers[0][0])
        if actual and actual != expect_plane:
            raise PlaneMismatch(actual)

    centres = [c for c in (_centre_x(h) for h, _ in headers) if c is not None]
    centre_x = float(np.median(centres)) if centres else None

    keep = slice_positions(len(headers), n_slices, span)
    # One spacing for the whole series, so every slice lands on the same grid.
    spacing = _pixel_spacing(headers[keep[0]][0]) if crop_mm else None
    frames, first = [], None
    for index in keep:
        ds = pydicom.dcmread(str(headers[index][1]))
        first = first or ds
        pixels = ds.pixel_array
        if pixels.ndim == 3:            # multi-frame file: take its middle frame
            pixels = pixels[pixels.shape[0] // 2]
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        frame = pixels.astype(np.float32) * slope + intercept
        if spacing:
            frames.append(_to_physical_grid(frame, spacing, crop_mm / size))
        else:
            # Whole image (v3), or no pixel spacing in the header to crop by.
            frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    volume = np.stack(frames)

    # Put every image the same way round. Scanners disagree about which way an
    # image's rows and columns run in the patient; flipping so both run towards
    # the positive patient axis makes a given pixel mean the same place on
    # every scanner. Consistency is what matters to the model, not convention.
    row, col = _orientation(first)
    if row is not None:
        if row[np.argmax(np.abs(row))] < 0:
            volume = volume[:, :, ::-1]
        if col[np.argmax(np.abs(col))] < 0:
            volume = volume[:, ::-1, :]

    # Crop after flipping, so the window is found on the image as the model sees it.
    if spacing:
        volume = _crop_on_knee(volume, size, crop_centre)

    # MRI has no absolute intensity scale, and this data spans 16 sites.
    low, high = np.percentile(volume, [0.5, 99.5])
    if high <= low:
        return np.zeros((n_slices, size, size), np.uint8), first, centre_x
    volume = np.clip((volume - low) / (high - low), 0, 1)
    return np.ascontiguousarray((volume * 255).astype(np.uint8)), first, centre_x


def prepare_study(comp_dir, split, study_id, series_table, n_slices, size,
                  crop_mm=None, group="primary", use_geometry=False, span=None,
                  crop_centre="knee", planes=PLANES):
    """A study -> (uint8 array (3, n_slices, size, size), metadata dict).

    Order is always Sagittal, Coronal, Axial. A missing plane stays all-zero
    and its bit is left unset in meta['planes'], so the model can ignore it.
    crop_mm and group: see load_series and candidate_series. use_geometry:
    read each series' own geometry to (1) prefer a standard series over an
    oblique one of the same kind, and (2) skip a series that is clearly
    another plane, trying the plane's next one; if none fits, the slot stays
    empty (missing is better than wrong). span: see slice_positions.
    crop_centre: see _crop_on_knee. planes: which planes to prepare (a cache
    that holds only some of them); the volume then has one row per plane in
    that order, while meta['planes'] keeps the usual bits (bit k = PLANES[k]).
    The defaults reproduce v3 exactly.
    """
    volume = np.zeros((len(planes), n_slices, size, size), np.uint8)
    meta = {"planes": 0, "laterality": "U", "laterality_source": "unknown", "error": "",
            "centre_x": np.nan, "position_side": "U", "plane_mismatch": "", "oblique_avoided": ""}
    rows = series_table[series_table[ID] == study_id]
    votes, centres = [], []

    for k, plane in enumerate(PLANES):
        if plane not in planes:
            continue
        row = planes.index(plane)
        candidates = candidate_series(rows, plane, group)
        if use_geometry:
            # Judge every series of the plane, not only this group's, so both
            # groups agree on the order and secondary never repeats primary.
            everything = candidate_series(rows, plane, "primary")
            folders = {s: comp_dir / f"{split}_series" / str(study_id) / s for s in everything}
            tilted = _tilted_series({s: f for s, f in folders.items() if f.exists()}, plane)
            reordered = candidate_series(rows, plane, group, tilted)
            if candidates and reordered and reordered[0] != candidates[0]:
                meta["oblique_avoided"] += f"{plane};"
            candidates = reordered
        for series_id in candidates:
            folder = comp_dir / f"{split}_series" / str(study_id) / series_id
            if not folder.exists():
                continue
            try:
                volume[row], ds, centre_x = load_series(folder, n_slices, size, crop_mm,
                                                      plane if use_geometry else None, span,
                                                      crop_centre)
            except PlaneMismatch as exc:
                meta["plane_mismatch"] += f"{plane}>{exc};"
                continue
            except Exception as exc:
                meta["error"] += f"{plane}:{type(exc).__name__};"
                continue
            meta["planes"] |= 1 << k
            # The scanner's own field of view and pixel size, for the report:
            # they decide how much a fixed crop pads or throws away.
            spacing = _pixel_spacing(ds)
            if spacing:
                meta[f"{plane}_fov_mm"] = round(min(int(ds.Rows) * spacing[0],
                                                    int(ds.Columns) * spacing[1]), 1)
                meta[f"{plane}_pixel_mm"] = round(min(spacing), 3)
            tilt = tilt_degrees(ds, plane)
            if tilt is not None:
                meta[f"{plane}_tilt_deg"] = round(tilt, 1)
            if centre_x is not None:
                centres.append(centre_x)
            side, source = detect_laterality(ds)
            if side != "U":
                votes.append((side, source))
            break

    # All planes image the same knee, so their centres agree to a few mm. The
    # first loaded plane (sagittal, when present) is the one that was measured.
    if centres:
        meta["centre_x"] = centres[0]
        meta["position_side"] = side_from_position(centres[0])

    # Order of trust: what the scanner or technologist wrote down, then where
    # the knee sits. Both are kept in meta so the report can check one
    # against the other on every study that has both.
    sides = {side for side, _ in votes}
    if len(sides) == 1:
        meta["laterality"], meta["laterality_source"] = votes[0]
    elif meta["position_side"] != "U":
        meta["laterality"], meta["laterality_source"] = meta["position_side"], "position"
    elif len(sides) > 1:
        meta["laterality_source"] = "conflict"
    return volume, meta
# ==== END SHARED BLOCK: volume ===============================================


# ==== SHARED BLOCK: model ====================================================
# IDENTICAL in train_image_model.py and make_submission.py, enforced by a test.
# The submission must rebuild exactly the network that was trained and feed it
# exactly the same kind of input.
import numpy as np
import torch
import torch.nn as nn
import torchvision

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]

# ImageNet statistics collapsed to one grey channel. The backbone learned on
# ImageNet expects inputs scaled like its training photos.
GREY_MEAN, GREY_STD = 0.449, 0.226


def canonicalise(volume, laterality):
    """Mirror LEFT knees so every knee looks like a right knee.

    Medial and lateral are on opposite sides of the image for left and right
    knees. Without this the model has to learn every finding twice, once per
    side - and "Medial Meniscus" vs "Lateral Meniscus" is exactly the kind of
    distinction that depends on which side is which.

    After preprocessing, sagittal slices run along the patient's left-right
    axis, and coronal and axial image rows run left-right too. So mirroring is
    one reversal per plane. Unknown laterality is left untouched.

    Slots come in plane order, repeated for each series group: slot k is plane
    k % 3 (sagittal, coronal, axial, then the second series of each).
    """
    if laterality != "L":
        return volume
    mirrored = volume.copy()
    for k in range(len(volume)):
        if k % 3 == 0:
            mirrored[k] = mirrored[k][::-1]           # sagittal: reverse slice order
        else:
            mirrored[k] = mirrored[k][:, :, ::-1]     # coronal, axial: flip left-right
    return np.ascontiguousarray(mirrored)


def plane_mask(planes_bits, n_slots=3):
    """Which slots hold a series: bit k of planes_bits is slot k."""
    return np.array([bool(planes_bits & (1 << k)) for k in range(n_slots)])


BACKBONES = ("resnet18", "dinov2_small", "convnext_tiny", "convnext_small")


def build_encoder(backbone, pretrained, image_size):
    """(network turning one slice into a vector, that vector's length).

    resnet18:     torchvision's, pretrained on ImageNet's 1.2 million labelled
                  photos. 11.7 million weights, 512 numbers per slice.
    dinov2_small: a vision transformer (ViT-S/14) pretrained WITHOUT labels on
                  about 142 million images (Meta's DINOv2, Apache-2.0), via
                  timm. 21.6 million weights, 384 numbers per slice. It was
                  trained at 518 px; timm resizes its position table to
                  image_size. With pretrained=False nothing is downloaded: the
                  submission builds the empty network and loads our weights.
    convnext_tiny: a modern convolutional network (ConvNeXt-Tiny, MIT licence),
                  pretrained on ImageNet-22k (14 million photos, 21,841
                  classes) then ImageNet-1k, via timm. 27.8 million weights,
                  768 numbers per image. The T6 backbone.
    convnext_small: the same family and pretraining, deeper (27 blocks in its third
                  stage against 9). 49.5 million weights, 768 numbers per image.
                  The B1 backbone.
    """
    if backbone == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = nn.Identity()
        return net, 512
    if backbone == "dinov2_small":
        import timm
        net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                num_classes=0, img_size=image_size)
        return net, net.num_features
    if backbone == "convnext_tiny":
        import timm
        net = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0)
        return net, net.num_features
    if backbone == "convnext_small":
        import timm
        net = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0)
        return net, net.num_features
    raise ValueError(f"unknown backbone {backbone!r}; this script knows {BACKBONES}."
                     " A newer script may be needed.")


class KneeNet(nn.Module):
    """Every slice of all three planes -> one shared 2-D network -> attention.

    A finding may be visible on two or three slices out of seventy. Averaging
    over all slices would dilute it seventy-fold, so a small attention layer
    learns WHICH slices matter. The plane embedding tells the network which
    view a slice came from, since the same pixel pattern means different
    things in a sagittal and an axial image.
    """

    def __init__(self, n_labels=12, pretrained=False, n_slots=3, backbone="resnet18", image_size=224):
        super().__init__()
        self.encoder, dim = build_encoder(backbone, pretrained, image_size)
        # One learned tag per slot: which plane AND which kind of series (fat-
        # suppressed or not), since the same tissue looks different in each.
        self.plane_embed = nn.Parameter(torch.zeros(n_slots, dim))
        self.attend = nn.Linear(dim, 128)
        self.gate = nn.Linear(dim, 128)
        self.score = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, n_labels))

    def forward(self, x, mask):
        # x: (batch, slots, slices, H, W) uint8.  mask: (batch, slots) bool.
        b, p, s, h, w = x.shape
        images = (x.float() / 255.0 - GREY_MEAN) / GREY_STD
        images = images.reshape(b * p * s, 1, h, w).expand(-1, 3, -1, -1)
        features = self.encoder(images).reshape(b, p, s, -1)
        features = features + self.plane_embed[None, :, None, :]
        features = features.reshape(b, p * s, -1)

        logits = self.score(torch.tanh(self.attend(features)) * torch.sigmoid(self.gate(features)))
        logits = logits.squeeze(-1).float()
        keep = mask[:, :, None].expand(b, p, s).reshape(b, p * s)
        logits = logits.masked_fill(~keep, float("-inf"))
        # A study with no readable plane at all: attend uniformly instead of
        # producing NaN from a softmax over nothing.
        logits = logits.masked_fill(~keep.any(dim=1, keepdim=True), 0.0)
        weights = torch.softmax(logits, dim=1).to(features.dtype)
        return self.head((weights[..., None] * features).sum(dim=1))


# -----------------------------------------------------------------------------
# T6: 2.5-D WINDOWS (WindowNet). The design other teams measured at 0.91-0.92
# on the 58 (guide 15.6), written from scratch here.
# -----------------------------------------------------------------------------
# The backbone was pretrained on colour photos, so each window's three slices
# are scaled like the photos' red, green and blue channels.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def window_centres(n_slices):
    """Centre slice of every 2.5-D window in a slot: each needs a neighbour on both sides."""
    if n_slices < 3:
        raise ValueError(f"2.5-D windows need at least 3 slices per slot, got {n_slices}.")
    return np.arange(1, n_slices - 1)


def canonicalise_window(window, slot, laterality):
    """canonicalise() for ONE window (3, H, W): a left knee's window, mirrored.

    Mirroring a whole sagittal stack reverses the slice order, which turns the
    window centred on slice c into the window centred on n-1-c with its three
    slices in reverse order; coronal and axial windows are flipped left-right.
    The windows a mirrored volume contains are exactly these, so training on
    random windows and predicting from a mirrored volume see the same images.
    """
    if laterality != "L":
        return window
    return np.ascontiguousarray(window[::-1] if slot % 3 == 0 else window[:, :, ::-1])


class WindowNet(nn.Module):
    """Windows of three neighbouring slices -> one 2-D network -> one attention PER FINDING.

    Three things differ from KneeNet, each taken from the design that other
    teams measured at 0.91-0.92 on the 58:
    - a window is three NEIGHBOURING slices as the three colour channels, so
      the 2-D network sees a little depth instead of one flat slice;
    - each of the twelve findings has its OWN attention over the windows, so
      the windows that show an ACL do not compete with the ones that show a
      Baker's cyst for one shared set of weights;
    - in training, each study shows a random handful of its windows, different
      every epoch (the training script's job): more variety than the same 72
      slices every time, and much less work per study.
    A learned tag per slot says which plane and series a window came from.
    """

    def __init__(self, n_labels=12, pretrained=False, n_slots=6, backbone="convnext_tiny",
                 image_size=336):
        super().__init__()
        self.encoder, dim = build_encoder(backbone, pretrained, image_size)
        self.slot_embed = nn.Parameter(torch.zeros(n_slots, dim))
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Dropout(0.2),
                                    nn.Linear(256, n_labels))
        self.classify = nn.Parameter(torch.zeros(n_labels, dim))
        self.bias = nn.Parameter(torch.zeros(n_labels))
        nn.init.trunc_normal_(self.classify, std=0.02)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward_windows(self, windows, slots, valid, chunk=64):
        """windows (b, k, 3, H, W) uint8, slots (b, k) int, valid (b, k) bool -> (b, n_labels).

        Only valid windows go through the backbone (a missing series costs
        nothing), at most `chunk` at a time so a big batch cannot run out of memory.
        """
        b, k = valid.shape
        flat = windows.reshape(b * k, *windows.shape[2:])
        keep = valid.reshape(-1).nonzero().squeeze(1)
        parts = [self.encoder((flat[keep[i:i + chunk]].float() / 255.0 - self.mean) / self.std)
                 for i in range(0, len(keep), chunk)]
        features = torch.zeros(b * k, self.slot_embed.shape[1], device=windows.device,
                               dtype=parts[0].dtype if parts else torch.float32)
        if parts:
            features[keep] = torch.cat(parts)
        features = features.reshape(b, k, -1) + self.slot_embed[slots]
        h = self.norm(features)
        scores = self.attend(h).float()                                    # (b, k, findings)
        scores = scores.masked_fill(~valid[:, :, None], float("-inf"))
        # A study with no readable window: attend uniformly instead of NaN.
        scores = scores.masked_fill(~valid.any(dim=1)[:, None, None], 0.0)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bkl,bkd->bld", weights, h.float())          # one vector per finding
        return (pooled * self.classify).sum(-1) + self.bias

    def forward(self, x, mask):
        """EVERY window of every present slot: x (b, slots, slices, H, W) uint8, mask (b, slots).

        The same call signature as KneeNet, so the submission and the
        training's validation use both models the same way.
        """
        b, p, s, h, w = x.shape
        centres = torch.as_tensor(window_centres(s), device=x.device)
        n = len(centres)
        windows = torch.stack([x[:, :, centres - 1], x[:, :, centres], x[:, :, centres + 1]], dim=3)
        slots = torch.arange(p, device=x.device).repeat_interleave(n).expand(b, -1)
        valid = mask[:, :, None].expand(b, p, n).reshape(b, p * n)
        return self.forward_windows(windows.reshape(b, p * n, 3, h, w), slots, valid)


def build_model(saved, pretrained=False):
    """The network a checkpoint was trained as, empty (weights not loaded)."""
    kind = saved.get("model_type", "slices")
    common = dict(pretrained=pretrained, n_slots=saved.get("n_slots", 3),
                  backbone=saved.get("backbone", "resnet18"), image_size=saved["size"])
    if kind == "windows":
        return WindowNet(len(LABELS), **common)
    if kind == "slices":
        return KneeNet(len(LABELS), **common)
    raise ValueError(f"unknown model type {kind!r}; a newer make_submission.py may be needed.")
# ==== END SHARED BLOCK: model ================================================


# =============================================================================
# RUN
# =============================================================================
import multiprocessing as mp
import time

from sklearn.metrics import roc_auc_score

print(SCRIPT_VERSION)
started = time.time()
COMP = find_competition_dir()


def find_all(name, root=None):
    """Every file whose name matches this pattern under the inputs, shallowest first.

    Same bounded walk as find_file (never into the DICOM folders), but it does
    not stop at the first hit: an ensemble needs every attached checkpoint.
    """
    pattern = _re.compile(name)
    hits, level = [], [Path(root or INPUT_ROOT)]
    for _ in range(MAX_DEPTH):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            hits += [Path(e.path) for e in entries if pattern.fullmatch(e.name) and e.is_file()]
            deeper += [Path(e.path) for e in entries if e.is_dir() and e.name not in SKIP_DIRS]
        level = deeper
    return hits


# -----------------------------------------------------------------------------
# THE MODELS
# Each checkpoint carries how its images were prepared. Models that share a
# preparation share one pass over the DICOMs; a different preparation (whole
# image at 160 px against a 224 px crop) needs its own pass.
# -----------------------------------------------------------------------------
MODELS, seen = [], set()
for path in find_all(r"knee_model_(best|fold\d+)\.pt"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["labels"] != LABELS:
        raise ValueError(f"{path} was trained with a different label order than this script.")
    signature = (saved["script_version"], saved.get("fold"), saved["epoch"], round(saved["real_auc"], 6),
                 round(saved["derived_auc"], 6))
    if signature in seen:         # the same model attached twice counts once
        print(f"  skipping a duplicate of an attached model: {path}")
        continue
    seen.add(signature)
    if saved.get("backbone", "resnet18") not in BACKBONES:
        raise ValueError(f"{path} uses backbone {saved.get('backbone')!r}, which this script does not"
                         " know. Use the make_submission.py that matches the training script.")
    if saved.get("n_slots", 3) not in (3, 6):
        raise ValueError(f"{path} has {saved.get('n_slots')} slots; this script handles 3 or 6.")
    if saved.get("model_type", "slices") not in ("slices", "windows"):
        raise ValueError(f"{path} is a {saved.get('model_type')!r} model, which this script does not"
                         " know. Use the make_submission.py that matches the training script.")
    span = tuple(saved["span"]) if saved.get("span") else None     # older models: the whole series
    prep = (saved["n_slices"], saved["size"], saved.get("crop_mm"),
            saved.get("use_geometry", False), saved["canonicalise_laterality"],
            saved.get("n_slots", 3), span, saved.get("crop_centre", "knee"))
    MODELS.append({"path": path, "saved": saved, "prep": prep})
if not MODELS:
    raise FileNotFoundError("No knee_model_best.pt or knee_model_fold<k>.pt found. + Add Input ->"
                            " Your Work -> the train_image_model or train_windows notebook.")

print(f"{len(MODELS)} model(s)" + ("  -> their predictions are averaged" if len(MODELS) > 1 else ""))


def vote_of(saved, path):
    """Fold models from one training run share one vote; any other model is its own."""
    if saved.get("fold") is None:
        return str(path)
    return (saved["script_version"], saved.get("model_type"), saved.get("backbone"), saved.get("n_folds"))


VOTES = {}                                    # {vote: [model indices]}, in order of appearance
for m, model_info in enumerate(MODELS):
    VOTES.setdefault(vote_of(model_info["saved"], model_info["path"]), []).append(m)
VOTES = list(VOTES.values())
if WEIGHTING not in ("group", "model"):
    raise ValueError(f"WEIGHTING must be 'group' or 'model', not {WEIGHTING!r}")
if len(VOTES) < len(MODELS):
    print(f"  in {len(VOTES)} group(s): " + ", ".join("[" + " ".join(map(str, v)) + "]" for v in VOTES)
          + f"   weighting: {'each group one vote' if WEIGHTING == 'group' else 'each model one vote'}")
for m, model_info in enumerate(MODELS):
    saved, (n, s, crop, geometry, _, slots, span, centre) = model_info["saved"], model_info["prep"]
    fold = f"  fold {saved['fold']}" if saved.get("fold") is not None else ""
    print(f"  [{m}] {saved.get('backbone', 'resnet18')} {saved.get('model_type', 'slices')}{fold}"
          f"  epoch {saved['epoch']}  derived AUC {saved['derived_auc']:.3f}"
          f"  REAL AUC {saved['real_auc']:.3f}  ({saved['script_version']})")
    print(f"      images: {n} slices x {s} px, " + (f"{crop} mm around the knee" if crop else "whole image")
          + (", series chosen by geometry" if geometry else "")
          + (", second series per plane (6 slots)" if slots == 6 else "")
          + (f", slices from {span[0]:.0%}-{span[1]:.0%} of each series" if span else "")
          + (", crop centred on the image" if crop and centre == "image" else ""))

SERIES = pd.read_csv(COMP / "test_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
TEST = pd.read_csv(COMP / "test.csv", dtype={ID: str})
SAMPLE_PATH = find_file("sample_submission.csv", COMP)
print(f"inputs found in {time.time() - started:.1f} s")

# -----------------------------------------------------------------------------
# WHICH ROWS AND COLUMNS
#
# The scorer matches rows by id and columns by NAME, but a reordered or
# misspelled column still scores - it just scores the wrong finding, and looks
# exactly like a bad model. So the output copies sample_submission.csv's
# columns, in its order, instead of trusting our own list.
#
# While you run this notebook you see a 3-study public test set. When you
# submit, Kaggle re-runs the notebook with the hidden test set swapped in, so
# nothing here may assume which studies or how many.
# -----------------------------------------------------------------------------
if SAMPLE_PATH is not None:
    SAMPLE = pd.read_csv(SAMPLE_PATH, dtype={ID: str})
    COLUMNS = list(SAMPLE.columns)
    if set(COLUMNS) != {ID, *LABELS}:
        raise ValueError(f"sample_submission columns are not the twelve findings: {COLUMNS}")
    STUDIES = SAMPLE[ID].tolist()
    extra = set(TEST[ID]) - set(STUDIES)
    if extra:
        print(f"  note: {len(extra)} test.csv studies are not in sample_submission; predicting them too")
        STUDIES += sorted(extra)
else:
    COLUMNS = [ID] + LABELS
    STUDIES = TEST[ID].tolist()
print(f"{len(STUDIES)} test studies")

# Everything the worker processes read must exist BEFORE they start: they are
# copies of this process taken at that moment, and never see later changes.
SERIES_BY_STUDY = {"test": {study: rows for study, rows in SERIES.groupby(ID)}}
if CHECK_ON_REAL:
    TRUTH = pd.read_csv(COMP / "train.csv", dtype={ID: str}).set_index(ID)
    REAL = TRUTH[TRUTH[LABELS].notna().any(axis=1)][LABELS].astype(float)
    TRAIN_SERIES = pd.read_csv(COMP / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
    TRAIN_SERIES = TRAIN_SERIES[TRAIN_SERIES[ID].isin(REAL.index)]
    SERIES_BY_STUDY["train"] = {study: rows for study, rows in TRAIN_SERIES.groupby(ID)}
EMPTY = SERIES.iloc[0:0]

def work(job):
    """Same preparation as training, via the shared block above.

    job = (study id, "train" or "test", preparation): passed with each study,
    because the workers cannot see anything set after they started.
    """
    study_id, split, (n, s, crop, geometry, mirror, slots, span, centre), flip = job
    rows = SERIES_BY_STUDY[split].get(study_id, EMPTY)
    try:
        volume, meta = prepare_study(COMP, split, study_id, rows, n, s, crop, "primary", geometry, span,
                                     centre)
        if slots == 6:
            # The second series per plane, exactly as preprocess_images_2 made it.
            # The side comes from the primary series, as in training.
            second, meta2 = prepare_study(COMP, split, study_id, rows, n, s, crop, "secondary", geometry,
                                          span, centre)
            volume = np.concatenate([volume, second])
            meta["planes"] |= meta2["planes"] << 3
    except Exception as exc:
        volume = np.zeros((slots, n, s, s), np.uint8)
        meta = {"planes": 0, "laterality": "U", "error": f"study:{type(exc).__name__}"}
    if mirror:
        volume = canonicalise(volume, meta["laterality"])
    if flip:
        volume = canonicalise(volume, "L")          # test-time mirroring: the whole study, whatever its side
    return study_id, volume, meta


# The worker processes read DICOMs while the GPU predicts, so neither waits
# for the other. Two rules for starting them, both learned the hard way:
# AFTER `work` is defined, because each worker is a copy of this program at the
# moment it starts and a function defined later does not exist in it (the
# workers die and the run waits forever); and BEFORE any model touches the
# GPU, because copying a process that holds a GPU context is a known cause of
# hangs.
pool = mp.get_context("fork").Pool(WORKERS)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
for model_info in MODELS:
    net = build_model(model_info["saved"])              # empty; the weights come from the checkpoint
    net.load_state_dict(model_info["saved"]["model"])
    model_info["net"] = net.to(device).eval()


@torch.no_grad()
def predict(nets, batch, n_slots):
    volumes = torch.from_numpy(np.stack([v for _, v, _ in batch])).to(device)
    masks = torch.from_numpy(np.stack([plane_mask(m["planes"], n_slots) for _, _, m in batch])).to(device)
    out = []
    for net in nets:
        with torch.autocast(device.type, enabled=use_amp):
            logits = net(volumes, masks)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return out


def run_models(split, studies, show_progress=False, flip=False):
    """{model index: {study id: 12 probabilities}}, plus unreadable studies and sides.

    One pass over the DICOMs per distinct preparation; within a pass every
    model that uses that preparation predicts the same batch. flip=True is the
    mirrored pass, for the models trained without mirroring only.
    """
    per_model = {m: {} for m in range(len(MODELS))}
    problems, sides = {}, Counter()
    for prep in dict.fromkeys(model_info["prep"] for model_info in MODELS):
        if flip and prep[4]:
            continue                                  # trained on mirrored knees: a flip is not a view it knows
        members = [m for m, model_info in enumerate(MODELS) if model_info["prep"] == prep]
        nets = [MODELS[m]["net"] for m in members]
        batch = []
        jobs = [(study_id, split, prep, flip) for study_id in studies]
        for done, item in enumerate(pool.imap(work, jobs, chunksize=1), start=1):
            study_id, volume, meta = item
            if prep == MODELS[0]["prep"]:
                sides[f"{meta['laterality']} ({meta.get('laterality_source', 'unknown')})"] += 1
            if meta["planes"] == 0:
                problems[study_id] = meta["error"] or "no series found"
            else:
                batch.append(item)
            if len(batch) == BATCH or (done == len(studies) and batch):
                for m, probabilities in zip(members, predict(nets, batch, prep[5])):
                    for (sid, _, _), row in zip(batch, probabilities):
                        per_model[m][sid] = row
                batch = []
            if show_progress and done % 200 == 0:
                print(f"  {done}/{len(studies)}  {(time.time() - started) / 60:.1f} min")
    return per_model, problems, sides


def with_mirrored(plain, flipped):
    """Each model's plain and mirrored probabilities averaged, where both exist."""
    return {m: {sid: (row + flipped[m][sid]) / 2 if sid in flipped.get(m, {}) else row
                for sid, row in rows.items()} for m, rows in plain.items()}


def average(per_model, studies, votes=None):
    """Mean probability over the models that could read each study; 0.5 if none could.

    votes: lists of model indices that share one vote (the folds of one run).
    Each group is averaged first, then the groups; None = every model one vote.
    0.5 is the neutral value for AUC: it places the study in the middle of the
    ranking and claims nothing.
    """
    votes = votes or [[m] for m in per_model]
    out = {}
    for sid in studies:
        rows = []
        for group in votes:
            members = [per_model[m][sid] for m in group if m in per_model and sid in per_model[m]]
            if members:
                rows.append(np.mean(members, axis=0))
        out[sid] = np.mean(rows, axis=0) if rows else np.full(len(LABELS), 0.5)
    return out


def real_auc(predictions, truth):
    """Per-finding AUC exactly as training computes it, then their mean."""
    scores = np.stack([predictions[sid] for sid in truth.index])
    per_label = []
    for j, label in enumerate(LABELS):
        keep = truth[label].notna().to_numpy()
        t = truth[label].to_numpy()[keep]
        per_label.append(roc_auc_score(t, scores[keep, j]) if len(np.unique(t)) == 2 else np.nan)
    per_label = np.array(per_label)
    scored = per_label[~np.isnan(per_label)]
    return (float(scored.mean()) if len(scored) else float("nan")), per_label


# -----------------------------------------------------------------------------
# CHECK ON THE 58 - before spending a submission
# -----------------------------------------------------------------------------
if CHECK_ON_REAL:
    real_models, _, _ = run_models("train", list(REAL.index))
    print(f"\nREAL AUC on the {len(REAL)} expert-labelled studies (recomputed here):")
    table = {}
    for m, model_info in enumerate(MODELS):
        score, table[f"[{m}]"] = real_auc(average({0: real_models[m]}, REAL.index), REAL)
        stored = model_info["saved"]["real_auc"]
        flag = "" if abs(score - stored) < 0.01 else "   <- differs from training: preparation mismatch?"
        print(f"  model [{m}]   {score:.3f}   (saved in its checkpoint: {stored:.3f}){flag}")
    if len(MODELS) > 1:
        chosen = VOTES if WEIGHTING == "group" else None
        score, table["mean"] = real_auc(average(real_models, REAL.index, chosen), REAL)
        print(f"  ENSEMBLE    {score:.3f}" + ("   (each group one vote)" if chosen and len(VOTES) < len(MODELS)
                                           else "   (each model one vote)" if len(VOTES) < len(MODELS) else ""))
        if len(VOTES) < len(MODELS):
            other = None if chosen else VOTES
            score, _ = real_auc(average(real_models, REAL.index, other), REAL)
            print(f"  the other weighting: {score:.3f}"
                  + ("   (each model one vote)" if chosen else "   (each group one vote)")
                  + "   <- not used; set WEIGHTING to switch")
    if TTA_MIRROR:
        mirrored, _, _ = run_models("train", list(REAL.index), flip=True)
        chosen = VOTES if WEIGHTING == "group" else None
        plain_score, _ = real_auc(average(real_models, REAL.index, chosen), REAL)
        score, table["mirror"] = real_auc(average(with_mirrored(real_models, mirrored), REAL.index, chosen), REAL)
        print(f"  WITH MIRRORING (TTA)   {score:.3f}   (plain {plain_score:.3f}, {score - plain_score:+.3f})")
    print("\n  per finding: " + "  ".join(f"{name:>8}" for name in table))
    for j, label in enumerate(LABELS):
        print(f"  {label:17}" + "  ".join(f"{values[j]:8.3f}" for values in table.values()))

# -----------------------------------------------------------------------------
# THE TEST SET
# -----------------------------------------------------------------------------
test_models, problems, sides = run_models("test", STUDIES, show_progress=True)
if TTA_MIRROR:
    print("  mirrored pass (test-time augmentation):")
    test_models = with_mirrored(test_models, run_models("test", STUDIES, show_progress=True, flip=True)[0])
pool.close()
pool.join()
predictions = average(test_models, STUDIES, VOTES if WEIGHTING == "group" else None)
# A study none of the models could read still gets a row, at 0.5.
unreadable = [sid for sid in STUDIES if all(sid not in test_models[m] for m in test_models)]

rows = [{ID: sid, **dict(zip(LABELS, predictions[sid]))} for sid in STUDIES]
submission = pd.DataFrame(rows)[COLUMNS]
assert submission[LABELS].notna().all().all(), "a prediction is missing"
assert submission[ID].is_unique, "a study appears twice"
submission.to_csv(WORKING / "submission.csv", index=False)

print("\n" + "=" * 70)
print(f"  submission.csv: {len(submission)} rows, {len(COLUMNS)} columns, {len(MODELS)} model(s),"
      f" {(time.time() - started) / 60:.1f} min")
print("  knee side:", dict(sides.most_common()))
print(f"  studies with no readable image (filled with 0.5): {len(unreadable)}")
for sid in unreadable[:10]:
    print(f"    {sid}  {problems.get(sid, '')}")
print("=" * 70)
print(submission.head())
print("""
To submit: Save Version -> Save & Run All. When it finishes, open the saved
version -> Output -> Submit. Internet must be OFF for this notebook.
""")
