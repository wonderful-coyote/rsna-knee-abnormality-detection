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
#         pick one series (fat-suppressed if there is one - fluid shows bright,
#             which is where tears, effusion and bruising show up)
#         put the slices in anatomical order
#         keep 24 evenly spaced slices
#         shrink each to 160 x 160 pixels
#         turn every image the same way round (scanners disagree)
#         rescale brightness to 0-255 (MRI has no absolute brightness scale)
#
# Result: one array of 4,407 x 3 x 24 x 160 x 160 bytes, about 8 GB (1.8 MB
# per study). Kaggle keeps up to 20 GB of notebook output, which is the ceiling
# on how far slices and pixels can be raised later.
#
# Why these sizes: 24 slices and 160 px are a deliberate first choice, small
# enough to train quickly. A tear can be thin, so a later version may need
# more slices or pixels. Change it by measuring, not by guessing: re-run with
# bigger numbers and see whether the REAL score in step 3 goes up.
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
SCRIPT_VERSION = "preprocess_images.py  v3  (2026-09-24)"

LIMIT = 50        # TRIAL: first 50 studies only. Set to None for the real run.
N_SLICES = 24     # slices kept per plane
SIZE = 160        # pixels per side
WORKERS = 4       # Kaggle CPU notebooks have 4 cores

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


def candidate_series(series_rows, plane):
    """Series ids for one plane, fluid-sensitive first.

    Fluid-sensitive and fat-suppressed are the same column in this dataset -
    they agree on all 24,371 series - so one preference covers both.
    """
    rows = series_rows[series_rows["Anatomical_Plane"] == plane]
    preferred = rows[rows["Fluid_Sensitive"] == 1]
    rest = rows[rows["Fluid_Sensitive"] != 1]
    return [str(s) for s in pd.concat([preferred, rest])["SeriesInstanceUID"]]


def load_series(series_dir, n_slices, size):
    """One series -> (uint8 array (n_slices, size, size), first header, centre x in mm)."""
    paths = _dicom_files(series_dir)
    if not paths:
        raise FileNotFoundError(f"no .dcm files in {series_dir}")

    # Headers first (cheap), pixels only for the slices we keep. A 160-slice
    # series keeps 24; reading all 160 pixel arrays would waste most of the time.
    headers = [(pydicom.dcmread(str(p), stop_before_pixels=True), p) for p in paths]
    shape = Counter((int(h.Rows), int(h.Columns)) for h, _ in headers).most_common(1)[0][0]
    headers = [(h, p) for h, p in headers if (int(h.Rows), int(h.Columns)) == shape]
    headers.sort(key=lambda hp: _stack_position(hp[0]))

    centres = [c for c in (_centre_x(h) for h, _ in headers) if c is not None]
    centre_x = float(np.median(centres)) if centres else None

    keep = np.linspace(0, len(headers) - 1, n_slices).round().astype(int)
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

    # MRI has no absolute intensity scale, and this data spans 16 sites.
    low, high = np.percentile(volume, [0.5, 99.5])
    if high <= low:
        return np.zeros((n_slices, size, size), np.uint8), first, centre_x
    volume = np.clip((volume - low) / (high - low), 0, 1)
    return np.ascontiguousarray((volume * 255).astype(np.uint8)), first, centre_x


def prepare_study(comp_dir, split, study_id, series_table, n_slices, size):
    """A study -> (uint8 array (3, n_slices, size, size), metadata dict).

    Order is always Sagittal, Coronal, Axial. A missing plane stays all-zero
    and its bit is left unset in meta['planes'], so the model can ignore it.
    """
    volume = np.zeros((3, n_slices, size, size), np.uint8)
    meta = {"planes": 0, "laterality": "U", "laterality_source": "unknown", "error": "",
            "centre_x": np.nan, "position_side": "U"}
    rows = series_table[series_table[ID] == study_id]
    votes, centres = [], []

    for k, plane in enumerate(PLANES):
        for series_id in candidate_series(rows, plane):
            folder = comp_dir / f"{split}_series" / str(study_id) / series_id
            if not folder.exists():
                continue
            try:
                volume[k], ds, centre_x = load_series(folder, n_slices, size)
            except Exception as exc:
                meta["error"] += f"{plane}:{type(exc).__name__};"
                continue
            meta["planes"] |= 1 << k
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
search_started = time.time()
COMP = find_competition_dir()
print(f"inputs found in {time.time() - search_started:.1f} s")
SERIES = pd.read_csv(COMP / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
STUDIES = pd.read_csv(COMP / "train.csv", dtype={ID: str})[ID].tolist()
if LIMIT:
    STUDIES = STUDIES[:LIMIT]
    print(f"TRIAL RUN: first {LIMIT} studies only. Set LIMIT = None for the real run.")

# Grouping once up front avoids filtering 24,371 rows for every single study.
GROUPS = {study: rows for study, rows in SERIES.groupby(ID)}
EMPTY = SERIES.iloc[0:0]


def work(study_id):
    started = time.time()
    try:
        volume, meta = prepare_study(COMP, "train", study_id, GROUPS.get(study_id, EMPTY),
                                     N_SLICES, SIZE)
    except Exception as exc:    # one bad study must never stop the other 4,406
        volume = np.zeros((3, N_SLICES, SIZE, SIZE), np.uint8)
        meta = {"planes": 0, "laterality": "U", "laterality_source": "unknown",
                "error": f"study:{type(exc).__name__}", "centre_x": np.nan, "position_side": "U"}
    meta["seconds"] = round(time.time() - started, 2)
    return volume, meta


# One big file rather than 4,407 small ones: a single memory-mapped array is
# faster to read during training and simpler to attach as an input.
images = np.lib.format.open_memmap(WORKING / "cache_images.npy", mode="w+", dtype=np.uint8,
                                   shape=(len(STUDIES), 3, N_SLICES, SIZE, SIZE))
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
index.to_csv(WORKING / "cache_index.csv", index=False)
with open(WORKING / "cache_config.json", "w") as handle:
    json.dump({"n_slices": N_SLICES, "size": SIZE, "n_studies": len(STUDIES),
               "planes": list(PLANES), "script_version": SCRIPT_VERSION}, handle, indent=2)

# =============================================================================
# REPORT - check these before training on the cache
# =============================================================================
n = len(index)
print("\n" + "=" * 78)
print(f"  CACHE: {n} studies,  {(WORKING / 'cache_images.npy').stat().st_size / 1e9:.1f} GB,"
      f"  {(time.time() - started) / 60:.0f} min")
print("=" * 78)
for k, plane in enumerate(PLANES):
    have = int(((index["planes"].to_numpy() >> k) & 1).sum())
    print(f"  {plane:9} found in {have:>5} studies ({have / n:.1%})")
none = int((index["planes"] == 0).sum())
print(f"  NO usable plane at all: {none} studies"
      + ("  <- these will be skipped in training" if none else ""))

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
print("""
Next: Save Version -> Save & Run All, so this output is kept. The training
notebook attaches it with + Add Input -> Your Work.
""")
