# ---------------------------------------------------------------------------
# Training on Kaggle, against the mounted data. Nothing is downloaded.
#
# Why this exists: the competition data is far too large to pull onto a laptop,
# and it does not need to be. Kaggle mounts it read-only at /kaggle/input and
# gives you a GPU next to it. The data never crosses your connection.
#
# THE CONSTRAINT THAT SHAPES THIS NOTEBOOK: a GPU session is capped at 9 hours
# and the weekly GPU quota is around 30 hours. Training therefore has to be
# resumable across sessions, so this notebook runs to a TIME BUDGET, saves
# optimiser and scheduler state alongside the weights, and picks up where the
# last session stopped.
#
# The loop, once per session:
#   1. Attach the competition data, the code dataset, and the checkpoint
#      dataset from the previous session (skip the last one on run 1).
#   2. Run. It stops itself before the cap and writes /kaggle/working/last_fold<N>.pt
#   3. Save Version (Save & Run All).
#   4. Turn this notebook's output into a Dataset, or update the existing
#      checkpoint Dataset with the new version.
#   5. Next session, attach that Dataset and run again.
# ---------------------------------------------------------------------------

# %% [markdown]
# # RSNA Knee - training on Kaggle
#
# Set the accelerator to GPU before running. Watch the quota: this notebook
# stops itself before the session cap so the work is never lost.

# %%
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# --- Settings you will actually change ------------------------------------
FOLD = 0
EPOCHS = 30                 # total across ALL sessions, not per session
TIME_BUDGET_MIN = 480       # stop before the 9h (540 min) GPU cap
N_SLICES = 32
IMAGE_SIZE = 256
BATCH_SIZE = 8
WIDTH = 32

CODE_DIR = Path("/kaggle/input/rsna-knee-code")        # this repo, as a Dataset
CKPT_DIR = Path("/kaggle/input/rsna-knee-checkpoints")  # previous session's output
WORKING = Path("/kaggle/working")

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - fix this")

# %%
if CODE_DIR.exists():
    sys.path.insert(0, str(CODE_DIR))
else:
    raise FileNotFoundError(
        f"{CODE_DIR} not attached. Upload this repo as a Kaggle Dataset named "
        f"'rsna-knee-code' and attach it, or paste src/ into a notebook utility script."
    )

from src import config, data  # noqa: E402
from src.train import train_fold  # noqa: E402

# %%
# The competition mount. Discovered, never hardcoded: Kaggle mounts some
# competitions at /kaggle/input/<slug> and others at
# /kaggle/input/competitions/<slug>, and the slug in the rules document does
# not match the one on the site either.
COMP = config.find_competition_dir()
if COMP is None:
    raise FileNotFoundError(
        "Competition data not found under /kaggle/input. Attach it via "
        "'+ Add Input', and run notebooks/explore_data.py if it is attached "
        "but still not detected - that prints the full tree."
    )
print("competition data:", COMP)
print("nothing here is downloaded - it is a read-only mount")

# %%
# --- The adapter ----------------------------------------------------------
# Fill this in from what notebooks/explore_data.py reported. It is passed into
# the trainer explicitly, so src/data.py's NotImplementedError stays as the
# reminder it is meant to be.
IMAGE_ROOT = COMP / "train_images"   # <- confirm against explore_data output


def load_volume(study_id):
    """Return one study as float32 (slices, height, width)."""
    import pydicom

    folder = IMAGE_ROOT / str(study_id)
    paths = sorted(folder.rglob("*.dcm"))
    if not paths:
        raise FileNotFoundError(f"no DICOM under {folder}")

    slices = [pydicom.dcmread(str(p)) for p in paths]
    # Anatomical order, not filename order. A shuffled z-axis costs a 3-D model
    # most of what it could learn, and it fails silently.
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except (AttributeError, IndexError, TypeError):
        slices.sort(key=lambda s: int(getattr(s, "InstanceNumber", 0)))

    return np.stack([s.pixel_array for s in slices]).astype(np.float32)


# Prove it works on one study before spending GPU quota on a full run.
train = pd.read_csv(COMP / "train.csv")
labels = config.resolve_labels(train)
print(f"{len(labels)} labels resolved: {labels}")

probe = train[config.resolve_id_column(train)].iloc[0]
volume = load_volume(probe)
print(f"probe study {probe}: {volume.shape} {volume.dtype}")
print(f"after preprocessing: {data.prepare_volume(volume, N_SLICES, IMAGE_SIZE).shape}")

# %%
# --- Resume ---------------------------------------------------------------
# Kaggle gives each session a clean /kaggle/working, so last session's
# checkpoint arrives as a read-only input. Copy it in, because training writes
# to the same filenames.
resume_from = None
if CKPT_DIR.exists():
    for src_path in CKPT_DIR.glob("*.pt"):
        shutil.copy(src_path, WORKING / src_path.name)
        print("restored", src_path.name)
    resume_from = WORKING
else:
    print("no checkpoint dataset attached - starting from scratch (expected on session 1)")

# %%
began = time.time()

best = train_fold(
    fold=FOLD,
    epochs=EPOCHS,
    output_dir=WORKING,
    volume_loader=load_volume,
    frame=train,
    n_slices=N_SLICES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    width=WIDTH,
    num_workers=2,
    resume_from=resume_from,
    time_budget_s=TIME_BUDGET_MIN * 60,
)

print(f"\nbest macro AUC so far: {best:.4f}")
print(f"session wall time: {(time.time() - began) / 60:.0f} min")

# %%
# What to carry into the next session.
state = torch.load(WORKING / f"last_fold{FOLD}.pt", map_location="cpu", weights_only=False)
print(f"stopped after epoch {state['epoch']} of {EPOCHS - 1}")

if state["epoch"] >= EPOCHS - 1:
    print("\nFold complete. Attach outputs/fold%d.pt to the submission notebook." % FOLD)
else:
    print(
        "\nNOT finished. Save Version, then update the 'rsna-knee-checkpoints' "
        "Dataset from this notebook's output and run again."
    )

for path in sorted(WORKING.glob("*.pt")):
    print(f"  {path.name}  {path.stat().st_size / 1e6:.1f} MB")
