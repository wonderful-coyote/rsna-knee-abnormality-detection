# ---------------------------------------------------------------------------
# Kaggle submission notebook (source of truth).
#
# Build the .ipynb with:  python scripts/build_notebook.py
# Then upload notebooks/submission.ipynb to Kaggle and submit from there.
#
# This file is the reviewable version. Editing the generated .ipynb directly
# means the next build silently overwrites your change, so do not.
#
# CODE COMPETITION CONSTRAINTS, all of which fail at submission rather than
# while you are testing, which is what makes them expensive:
#   * Internet is DISABLED. No pip install, no torch.hub, no pretrained=True.
#     Attach model weights as a Kaggle Dataset and read them from /kaggle/input.
#   * Max runtime is 9 hours, CPU or GPU. Budget from the FULL hidden test set,
#     not the few rows visible during an interactive run.
#   * The notebook is re-executed against the hidden test set. Anything that
#     works only because train.csv happens to be present will fail there.
#   * Output must be exactly /kaggle/working/submission.csv.
# ---------------------------------------------------------------------------

# %% [markdown]
# # RSNA Knee Abnormality Detection - inference
#
# Loads fold checkpoints from an attached Kaggle Dataset and writes
# `submission.csv`. Training happens offline; this notebook only infers.

# %%
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Attach this repo as a Kaggle Dataset (or paste src/ into a utility script)
# and point SRC_DIR at it so the modules below import.
SRC_DIR = Path("/kaggle/input/rsna-knee-code")
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

from src import config  # noqa: E402
from src.predict import align_to_sample, load_checkpoint, predict_frame, write_submission  # noqa: E402

# %%
# Discovered, not hardcoded: the mount depth varies by competition and the
# slug in the rules document disagrees with the one on the site. Getting this
# wrong fails at submission time, where it is most expensive.
COMPETITION_DIR = config.find_competition_dir()
if COMPETITION_DIR is None:
    raise FileNotFoundError(
        "Competition data not found under /kaggle/input. Attach it to this "
        "notebook before submitting."
    )
WEIGHTS_DIR = Path("/kaggle/input/rsna-knee-weights")
OUTPUT = Path("/kaggle/working/submission.csv")

print("competition data:", COMPETITION_DIR)
print("files:", sorted(os.listdir(COMPETITION_DIR))[:20])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# %%
test = pd.read_csv(COMPETITION_DIR / "test.csv")
sample_path = COMPETITION_DIR / "sample_submission.csv"
id_column = config.resolve_id_column(test)
print(f"{len(test)} test studies, id column '{id_column}'")

# %%
checkpoints = sorted(WEIGHTS_DIR.glob("fold*.pt"))
if not checkpoints:
    raise FileNotFoundError(
        f"No checkpoints in {WEIGHTS_DIR}. Attach the weights dataset to this notebook."
    )

models, labels, preprocess = [], None, None
for path in checkpoints:
    model, labels, preprocess = load_checkpoint(path, device)
    models.append(model)
print(f"loaded {len(models)} folds, {len(labels)} labels, preprocess={preprocess}")

# %%
# The adapter. Must match how the volumes were read during training.
def load_volume(study_id):
    import pydicom

    folder = COMPETITION_DIR / "test_images" / str(study_id)
    paths = sorted(folder.glob("*.dcm"))
    if not paths:
        raise FileNotFoundError(f"no DICOM files for study {study_id}")

    slices = [pydicom.dcmread(p) for p in paths]
    # Sort by anatomical position, not filename. Filename order is not reliable.
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except (AttributeError, IndexError, TypeError):
        slices.sort(key=lambda s: int(getattr(s, "InstanceNumber", 0)))

    return np.stack([s.pixel_array for s in slices]).astype(np.float32)


# %%
predictions, ids = predict_frame(
    models, test, labels, volume_loader=load_volume, preprocess=preprocess
)
frame = write_submission(predictions, ids, labels, id_column, OUTPUT)

# Reindex onto sample_submission so row order and column spelling match exactly.
if sample_path.exists():
    frame = align_to_sample(frame, sample_path, id_column)
    frame.to_csv(OUTPUT, index=False)

print(frame.shape)
frame.head()
