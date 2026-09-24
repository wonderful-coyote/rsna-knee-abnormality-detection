# =============================================================================
# MAKE SUBMISSION  -  step 4 of 4, one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator GPU,  Internet OFF (the competition requires it)
#   + Add Input -> the competition
#   + Add Input -> Your Work -> train_image_model       (step 3)
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# Reads each test study's DICOMs with EXACTLY the code step 2 used (the volume
# block below is a copy, and a test in the repo fails if the copies differ),
# runs the trained model, and writes submission.csv.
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
SCRIPT_VERSION = "make_submission.py  v3  (2026-09-24)"

BATCH = 8
WORKERS = 4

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
    """
    if laterality != "L":
        return volume
    mirrored = volume.copy()
    mirrored[0] = mirrored[0][::-1]         # sagittal: reverse slice order
    mirrored[1] = mirrored[1][:, :, ::-1]   # coronal: flip each image left-right
    mirrored[2] = mirrored[2][:, :, ::-1]   # axial: flip each image left-right
    return np.ascontiguousarray(mirrored)


def plane_mask(planes_bits):
    return np.array([bool(planes_bits & (1 << k)) for k in range(3)])


class KneeNet(nn.Module):
    """Every slice of all three planes -> one shared 2-D network -> attention.

    A finding may be visible on two or three slices out of seventy. Averaging
    over all slices would dilute it seventy-fold, so a small attention layer
    learns WHICH slices matter. The plane embedding tells the network which
    view a slice came from, since the same pixel pattern means different
    things in a sagittal and an axial image.
    """

    def __init__(self, n_labels=12, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.plane_embed = nn.Parameter(torch.zeros(3, 512))
        self.attend = nn.Linear(512, 128)
        self.gate = nn.Linear(512, 128)
        self.score = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.2), nn.Linear(512, n_labels))

    def forward(self, x, mask):
        # x: (batch, 3 planes, slices, H, W) uint8.  mask: (batch, 3) bool.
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
# ==== END SHARED BLOCK: model ================================================


# =============================================================================
# RUN
# =============================================================================
import multiprocessing as mp
import time

print(SCRIPT_VERSION)
started = time.time()
COMP = find_competition_dir()
CHECKPOINT = find_file("knee_model_best.pt")
if CHECKPOINT is None:
    raise FileNotFoundError("knee_model_best.pt not found. "
                            "+ Add Input -> Your Work -> the train_image_model notebook.")

saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
N, S = saved["n_slices"], saved["size"]
print(f"model: {saved['arch']}  epoch {saved['epoch']}  derived AUC {saved['derived_auc']:.3f}"
      f"  REAL AUC {saved['real_auc']:.3f}  ({saved['script_version']})")
if saved["labels"] != LABELS:
    raise ValueError("The checkpoint was trained with a different label order than this "
                     "script. Use the same version of both files.")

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

GROUPS = {study: rows for study, rows in SERIES.groupby(ID)}
EMPTY = SERIES.iloc[0:0]


def work(study_id):
    """Same preparation as training, via the shared block above."""
    try:
        volume, meta = prepare_study(COMP, "test", study_id, GROUPS.get(study_id, EMPTY), N, S)
    except Exception as exc:
        volume = np.zeros((3, N, S, S), np.uint8)
        meta = {"planes": 0, "laterality": "U", "error": f"study:{type(exc).__name__}"}
    if saved["canonicalise_laterality"]:
        volume = canonicalise(volume, meta["laterality"])
    return study_id, volume, meta


# The worker processes read DICOMs while the GPU predicts, so neither waits
# for the other. They are started BEFORE the model touches the GPU: forking a
# process that already holds a GPU context is a known source of hangs.
pool = mp.get_context("fork").Pool(WORKERS)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KneeNet(len(LABELS), pretrained=False)   # weights come from the checkpoint
model.load_state_dict(saved["model"])
model.to(device).eval()
use_amp = device.type == "cuda"


@torch.no_grad()
def predict(batch):
    volumes = torch.from_numpy(np.stack([v for _, v, _ in batch])).to(device)
    masks = torch.from_numpy(np.stack([plane_mask(m["planes"]) for _, _, m in batch])).to(device)
    with torch.autocast(device.type, enabled=use_amp):
        logits = model(volumes, masks)
    return torch.sigmoid(logits.float()).cpu().numpy()


predictions, problems, batch, sides = {}, [], [], Counter()
for done, item in enumerate(pool.imap(work, STUDIES, chunksize=1), start=1):
    study_id, volume, meta = item
    sides[f"{meta['laterality']} ({meta.get('laterality_source', 'unknown')})"] += 1
    if meta["planes"] == 0:
        problems.append((study_id, meta["error"] or "no series found"))
    else:
        batch.append(item)
    if len(batch) == BATCH or (done == len(STUDIES) and batch):
        for (sid, _, _), row in zip(batch, predict(batch)):
            predictions[sid] = row
        batch = []
    if done % 200 == 0:
        print(f"  {done}/{len(STUDIES)}  {(time.time() - started) / 60:.1f} min")
pool.close()
pool.join()

# A study we could not read still needs a row. 0.5 is the neutral value for
# AUC: it places the study in the middle of the ranking and claims nothing.
rows = [{ID: sid, **dict(zip(LABELS, predictions.get(sid, np.full(len(LABELS), 0.5))))}
        for sid in STUDIES]
submission = pd.DataFrame(rows)[COLUMNS]
assert submission[LABELS].notna().all().all(), "a prediction is missing"
assert submission[ID].is_unique, "a study appears twice"
submission.to_csv(WORKING / "submission.csv", index=False)

print("\n" + "=" * 70)
print(f"  submission.csv: {len(submission)} rows, {len(COLUMNS)} columns,"
      f" {(time.time() - started) / 60:.1f} min")
print("  knee side:", dict(sides.most_common()))
print(f"  studies with no readable image (filled with 0.5): {len(problems)}")
for sid, why in problems[:10]:
    print(f"    {sid}  {why}")
print("=" * 70)
print(submission.head())
print("""
To submit: Save Version -> Save & Run All. When it finishes, open the saved
version -> Output -> Submit. Internet must be OFF for this notebook.
""")
