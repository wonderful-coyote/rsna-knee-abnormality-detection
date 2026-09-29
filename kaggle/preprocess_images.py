# =============================================================================
# PREPROCESS IMAGES  -  step 2 of 4, one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator None (CPU),  Internet off,  + Add Input the competition
# Runtime: measure it with the trial run first (LIMIT = 50 below). The full run
# prints its own estimate after 20 and 100 studies. CPU sessions allow 12 hours.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# The competition holds 569 GB of DICOM files: about 820,000 single images. A
# model cannot learn from that directly within Kaggle's time limits, and
# re-reading it every training epoch would take days. So this reads it ONCE and
# saves a small, fixed-size version of every study:
#
#     for each study, for each of the 3 planes (sagittal, coronal, axial):
#         pick one series (which one: SLOT_GROUP below)
#         put the slices in anatomical order
#         keep 24 evenly spaced slices
#         put each slice on a fixed physical grid (CROP_MM / SIZE mm per pixel)
#         cut a SIZE x SIZE window around the knee
#         turn every image the same way round (scanners disagree)
#         rescale brightness to 0-255 (MRI has no absolute brightness scale)
#
# -----------------------------------------------------------------------------
# WHAT CHANGED IN v4, AND WHY
#
# v3 shrank each WHOLE image to 160 x 160: about 1.1 mm per pixel, and a
# different scale on every scanner. The leading teams feed about three times
# as many pixels per knee. v4 puts every slice on the same physical grid and
# keeps 224 x 224 pixels covering 160 x 160 mm around the knee: 0.71 mm per
# pixel, the same on every scanner. A meniscus is then the same size in pixels
# whichever hospital scanned it, and thin tears get more pixels.
#
# The 20 GB output limit decides the sizes: 4,407 x 3 x 24 x 224 x 224 bytes
# is 15.9 GB. A second series per plane would not fit in the same notebook,
# so it is a second notebook running this same script with
# SLOT_GROUP = "secondary", writing cache2_* files instead of cache_*.
#
# CROP_MM = None reproduces v3 exactly (whole image, shrunk).
#
# v6: the v4 trial's preview showed what looked like an axial image in one
# study's coronal slot. It was a special OBLIQUE coronal stack (16 slices,
# tilted 33 degrees along the ACL), picked only because it came first in the
# CSV. v6 reads each series' own geometry (USE_GEOMETRY): standard series
# before oblique ones of the same kind, and a series that is clearly another
# plane than its label is skipped.
#
# v7 (the T6 cache): 140 mm at 336 px = 0.42 mm per pixel, 1.7 times finer
# than v6, and 12 slices from the middle 70% of each series (SPAN), so that
# three neighbouring kept slices can be stacked into one 2.5-D window. These
# are the settings other teams' strongest models were measured with. 4,407 x
# 3 x 12 x 336 x 336 bytes is 17.9 GB: it fits, and the second series per
# plane is again a second notebook (SLOT_GROUP = "secondary").
#
# v8: CROP_CENTRE. v7 centred each crop on the bright part of the picture. In
# side views that centre sits behind the joint (the muscles behind the knee
# are bulkier than the kneecap region in front), and 06_check_crop found knee
# tissue running into the FRONT edge in 37% of sagittal pictures, the kneecap
# cut off in the worst ones. PF OA, which needs the kneecap, was T6's weakest
# finding. v8 can centre on the scanner's image centre instead, but on the
# same 50 studies that only moved the cut to the BACK (front 42% -> 20%, back
# 14% -> 52%): at 140 mm the knee's front-to-back extent simply does not fit
# in about half of side views. So the default stays "knee" (the T6 cache);
# the next candidate is a wider side-view crop.
#
# v9 (the T7 cache): SLICE DENSITY. 18 slices per series instead of 12, over
# the same middle 70%, so neighbouring kept slices are about one scanner slice
# apart and a 2.5-D window really is three adjacent slices. 18 slices of all
# three planes do not fit in 20 GB, so CACHE_PLANES lets one notebook store
# some planes (sagittal + coronal, 17.9 GB) and another the rest (axial,
# 9 GB); train_windows finds and joins them. Resolution was NOT raised: the
# other team measured 384 px no better than 336 px (0.917 vs 0.920).
# =============================================================================
#
# PIPELINE - four notebooks, run in this order:
#
#   1  labels_llm.py            GPU  Internet ON    reports        -> labels CSV
#   2  preprocess_images.py     CPU  Internet OFF   569 GB DICOMs  -> image cache (18 GB)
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
SCRIPT_VERSION = "preprocess_images.py  v9  (2026-09-30)"

LIMIT = 50        # TRIAL: first 50 studies only. Set to None for the real run.
# v9 defaults are the T7 cache. The T6 cache (v7) was N_SLICES = 12 with all
# three planes in one notebook; the T3/T4 cache (v6): N_SLICES = 24, SIZE = 224,
# CROP_MM = 160, SPAN = None.
N_SLICES = 18     # slices kept per plane (T6: 12)
CACHE_PLANES = ("Sagittal", "Coronal")   # the planes THIS notebook stores. 18 slices of all three
                  # would be 26.9 GB, over Kaggle's 20 GB: run a second notebook with ("Axial",).
                  # All three = the old single cache (cache_*); a subset writes cache_SC_*, cache_A_*
SIZE = 336        # pixels per side (v3: 160, v6: 224)
CROP_MM = 140     # millimetres of patient kept around the knee; None = whole image (v3)
SPAN = (0.15, 0.85)  # slices come from this part of each series; None = all of it (v6)
CROP_CENTRE = "knee"    # "knee" = the bright region's centre (v4-v7, the T6 cache); "image" =
                        # the scanner's image centre: front cuts 42% -> 20% but back 14% -> 52%
USE_GEOMETRY = True  # read each series' own geometry: prefer standard over oblique series,
                     # and skip one that is clearly another plane than its label
SLOT_GROUP = "primary"   # "primary": fat-suppressed series first (the usual one)
                         # "secondary": the other series per plane, in its own notebook
WORKERS = 4       # Kaggle CPU notebooks have 4 cores
MAX_OUTPUT_GB = 19.0   # Kaggle keeps at most 20 GB of output: refuse to start above this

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


# =============================================================================
# RUN
# =============================================================================
import json
import multiprocessing as mp
import time

print(SCRIPT_VERSION)
unknown = [p for p in CACHE_PLANES if p not in PLANES]
if unknown or not CACHE_PLANES:
    raise ValueError(f"CACHE_PLANES must be taken from {PLANES}, not {CACHE_PLANES}")
CACHE_PLANES = tuple(p for p in PLANES if p in CACHE_PLANES)      # always in the usual order
PREFIX = {"primary": "cache", "secondary": "cache2"}[SLOT_GROUP]
if CACHE_PLANES != PLANES:
    PREFIX += "_" + "".join(p[0] for p in CACHE_PLANES)            # e.g. cache_SC, cache_A
search_started = time.time()
COMP = find_competition_dir()
print(f"inputs found in {time.time() - search_started:.1f} s")
SERIES = pd.read_csv(COMP / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
STUDIES = pd.read_csv(COMP / "train.csv", dtype={ID: str})[ID].tolist()
if LIMIT:
    STUDIES = STUDIES[:LIMIT]
    print(f"TRIAL RUN: first {LIMIT} studies only. Set LIMIT = None for the real run.")
print(f"series group: {SLOT_GROUP}, planes {', '.join(CACHE_PLANES)}  ->  {PREFIX}_* files")
print(f"{N_SLICES} slices x {SIZE} px" + (f", {CROP_MM} mm around the knee = {CROP_MM / SIZE:.2f} mm"
                                          f" per pixel" if CROP_MM else ", whole image")
      + (f", from {SPAN[0]:.0%} to {SPAN[1]:.0%} of each series" if SPAN else ", from the whole series")
      + (f", crop centred on the {CROP_CENTRE}" if CROP_MM else ""))

# Check the output fits BEFORE spending 40 minutes making it. The full run's
# size is what matters, even during the trial.
full_gb = 4407 * len(CACHE_PLANES) * N_SLICES * SIZE * SIZE / 1e9
print(f"full-run cache size: {full_gb:.1f} GB  (Kaggle keeps at most 20 GB)")
if full_gb > MAX_OUTPUT_GB:
    raise ValueError(f"A full run would write {full_gb:.1f} GB, over the {MAX_OUTPUT_GB} GB limit."
                     " Lower SIZE or N_SLICES, or store fewer planes per notebook (CACHE_PLANES).")

# Grouping once up front avoids filtering 24,371 rows for every single study.
GROUPS = {study: rows for study, rows in SERIES.groupby(ID)}
EMPTY = SERIES.iloc[0:0]


def work(study_id):
    started = time.time()
    try:
        volume, meta = prepare_study(COMP, "train", study_id, GROUPS.get(study_id, EMPTY),
                                     N_SLICES, SIZE, CROP_MM, SLOT_GROUP, USE_GEOMETRY, SPAN,
                                     CROP_CENTRE, CACHE_PLANES)
    except Exception as exc:    # one bad study must never stop the other 4,406
        volume = np.zeros((len(CACHE_PLANES), N_SLICES, SIZE, SIZE), np.uint8)
        meta = {"planes": 0, "laterality": "U", "laterality_source": "unknown",
                "error": f"study:{type(exc).__name__}", "centre_x": np.nan, "position_side": "U"}
    meta["seconds"] = round(time.time() - started, 2)
    return volume, meta


# One big file rather than 4,407 small ones: a single memory-mapped array is
# faster to read during training and simpler to attach as an input.
images = np.lib.format.open_memmap(WORKING / f"{PREFIX}_images.npy", mode="w+", dtype=np.uint8,
                                   shape=(len(STUDIES), len(CACHE_PLANES), N_SLICES, SIZE, SIZE))
rows = []
started = time.time()
with mp.get_context("fork").Pool(WORKERS) as pool:
    for i, (volume, meta) in enumerate(pool.imap(work, STUDIES, chunksize=2)):
        images[i] = volume
        rows.append({"index": i, ID: STUDIES[i], **meta})
        done = i + 1
        if done in (20, 100) or done % 500 == 0 or done == len(STUDIES):
            elapsed = time.time() - started
            remaining = (len(STUDIES) - done) / (done / elapsed)
            print(f"  {done:>5}/{len(STUDIES)}   {elapsed / 60:5.1f} min so far,"
                  f" about {remaining / 60:4.0f} min to go")
images.flush()

index = pd.DataFrame(rows)
index.to_csv(WORKING / f"{PREFIX}_index.csv", index=False)
with open(WORKING / f"{PREFIX}_config.json", "w") as handle:
    json.dump({"n_slices": N_SLICES, "size": SIZE, "crop_mm": CROP_MM, "group": SLOT_GROUP,
               "use_geometry": USE_GEOMETRY, "span": list(SPAN) if SPAN else None,
               "crop_centre": CROP_CENTRE,
               "n_studies": len(STUDIES), "planes": list(CACHE_PLANES),
               "script_version": SCRIPT_VERSION}, handle, indent=2)

# =============================================================================
# REPORT - check these before training on the cache
# =============================================================================
n = len(index)
print("\n" + "=" * 78)
print(f"  CACHE ({SLOT_GROUP}): {n} studies,"
      f"  {(WORKING / f'{PREFIX}_images.npy').stat().st_size / 1e9:.1f} GB,"
      f"  {(time.time() - started) / 60:.0f} min")
print("=" * 78)
for k, plane in enumerate(PLANES):
    if plane not in CACHE_PLANES:
        continue
    have = int(((index["planes"].to_numpy() >> k) & 1).sum())
    print(f"  {plane:9} found in {have:>5} studies ({have / n:.1%})")
none = int((index["planes"] == 0).sum())
if SLOT_GROUP == "primary":
    note = "  <- these will be skipped in training" if none else ""
else:
    note = "  (expected here: not every study has a second series)"
print(f"  NO usable plane at all: {none} studies{note}")

# Series whose CSV plane label contradicts their own geometry. Each was
# skipped; the slot then took the plane's next series, or stayed empty.
if USE_GEOMETRY:
    avoided = index.get("oblique_avoided", pd.Series("", index=index.index)).fillna("")
    print(f"\n  SERIES GEOMETRY: tilt of the chosen series from its plane (degrees),"
          f" oblique = over {STANDARD_TILT_DEGREES:.0f}")
    for plane in CACHE_PLANES:
        tilt = index.get(f"{plane}_tilt_deg", pd.Series(dtype=float)).dropna()
        if len(tilt):
            print(f"    {plane:9} median {tilt.median():4.0f}   90th {tilt.quantile(0.9):4.0f}"
                  f"   still oblique: {int((tilt > STANDARD_TILT_DEGREES).sum()):>4}"
                  f"   standard chosen over an oblique listed first:"
                  f" {int(avoided.str.contains(plane + ';', regex=False).sum()):>4}")
    found = index.get("plane_mismatch", pd.Series("", index=index.index)).fillna("")
    pairs = found.str.findall(r"(\w+)>(\w+);").explode().dropna()
    print(f"\n  PLANE LABEL WRONG (CSV says one plane, the images another):"
          f" {int((found != '').sum())} studies")
    for (said, actual), count in pairs.value_counts().items():
        k = PLANES.index(said)
        hit = found.str.contains(f"{said}>", regex=False)
        empty = int((hit & ((index["planes"].to_numpy() >> k) & 1 == 0)).sum())
        print(f"    labelled {said:9} but really {actual:9} {count:>4} series"
              f"   ({empty} of those studies have no {said} series left)")

# What the scanners actually captured, so the crop can be judged on evidence:
# a field of view smaller than CROP_MM is padded; a pixel far smaller than
# CROP_MM / SIZE means detail is being averaged away.
if CROP_MM:
    print(f"\n  SCANNER FIELD OF VIEW (mm) and PIXEL SIZE (mm); crop keeps {CROP_MM} mm"
          f" at {CROP_MM / SIZE:.2f} mm per pixel")
    for plane in CACHE_PLANES:
        fov = index.get(f"{plane}_fov_mm", pd.Series(dtype=float)).dropna()
        px = index.get(f"{plane}_pixel_mm", pd.Series(dtype=float)).dropna()
        if len(fov):
            q = fov.quantile([0.1, 0.5, 0.9])
            print(f"    {plane:9} field of view {q[0.1]:5.0f} / {q[0.5]:5.0f} / {q[0.9]:5.0f}"
                  f"  (10th / median / 90th)   pixel median {px.median():.2f}"
                  f"   padded (view < {CROP_MM} mm): {(fov < CROP_MM).mean():.0%}")

print("\n  LATERALITY (which knee) - used to mirror left knees onto right ones:")
for side, count in index["laterality"].value_counts().items():
    print(f"    {side}  {count:>5}  ({count / n:.1%})")
print("    sources:", {k: int(v) for k, v in index["laterality_source"].value_counts().items()})
# The position rule was measured on 202 knees. This checks it on every study
# where the scanner ALSO wrote the side down - thousands, not hundreds.
both = index[(index["laterality_source"] != "position") & index["laterality"].isin(["R", "L"])
             & index["position_side"].isin(["R", "L"])]
if len(both):
    agree = int((both["laterality"] == both["position_side"]).sum())
    print(f"    position rule vs written side: {agree}/{len(both)} agree ({agree / len(both):.1%})"
          + ("   <- lower than the 98% measured; paste this back" if agree / len(both) < 0.95 else ""))
near = int((index["centre_x"].abs() < POSITION_MARGIN_MM).sum())
print(f"    too close to the centre to call by position: {near}")
unknown = (index["laterality"] == "U").mean()
if unknown > 0.5:
    print(f"    {unknown:.0%} unknown - mirroring will help only a minority of studies.")

errors = index[index["error"].fillna("") != ""]
print(f"\n  studies with at least one unreadable series: {len(errors)} ({len(errors) / n:.1%})")
if len(errors):
    kinds = errors["error"].str.extractall(r":(\w+);?")[0].value_counts().head(5)
    for kind, count in kinds.items():
        print(f"    {kind:30} {count}")
print(f"\n  median {index['seconds'].median():.2f} s per study")

# LOOK AT THE PICTURES. Numbers cannot tell you the crop cut the knee in half;
# one glance can. Middle slice of each plane for the first 4 usable studies.
picks = index.index[index["planes"] > 0][:4]
if len(picks):
    tiles = [np.concatenate([images[i, k, N_SLICES // 2] for k in range(len(CACHE_PLANES))], axis=1)
             for i in picks]
    preview = np.concatenate(tiles, axis=0)
    cv2.imwrite(str(WORKING / f"{PREFIX}_preview.png"), preview)
    print(f"\n  preview: {PREFIX}_preview.png  (rows = studies; {', '.join(CACHE_PLANES).lower()})")
    try:
        from IPython.display import Image, display
        display(Image(filename=str(WORKING / f"{PREFIX}_preview.png")))
    except Exception:
        pass
print(f"""
Check: every plane found in ~100% of studies (primary), no crop cutting the
knee off in the preview, fields of view near or above {CROP_MM} mm.
Next: Save Version -> Save & Run All, so this output is kept. The training
notebook attaches it with + Add Input -> Your Work.
""")
