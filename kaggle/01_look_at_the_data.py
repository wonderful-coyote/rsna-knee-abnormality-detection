# =============================================================================
# 01 - LOOK AT THE DATA
#
# Paste this whole file into ONE cell of a new Kaggle notebook and run it.
#
# Kaggle settings before you run:
#   Accelerator : None (CPU)        <- costs no GPU quota
#   Internet    : off               <- not needed here
#   + Add Input : the competition
#
# What this does and why it is first: you cannot build a model for a problem
# you have not looked at. This loads the tables, shows you the supervision you
# actually have, prints a real report, and draws real MRI slices. Nothing is
# downloaded; Kaggle mounts the data read-only next to the CPU.
#
# Runtime: about 2 minutes.
# =============================================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


# -----------------------------------------------------------------------------
# STEP 1 - find the data
#
# Kaggle mounts competition data under /kaggle/input, but NOT always at the same
# depth: sometimes /kaggle/input/<name>, sometimes /kaggle/input/competitions/<name>.
# Hardcoding one path breaks on the other, so we search for the folder that
# holds train.csv. That is the reliable signal, not the folder's name.
# -----------------------------------------------------------------------------
def find_competition_dir(root=Path("/kaggle/input")):
    for candidate in root.rglob("train.csv"):
        return candidate.parent
    raise FileNotFoundError(
        "No train.csv under /kaggle/input. Use '+ Add Input' to attach the competition."
    )


COMP = find_competition_dir()
print(f"data root: {COMP}")
print(f"files here: {sorted(p.name for p in COMP.iterdir())}\n")


# -----------------------------------------------------------------------------
# STEP 2 - the twelve findings we must predict
#
# These names are exact, including the apostrophe in "Baker's" and the spaces.
# The submission file must use these exact column names.
# -----------------------------------------------------------------------------
LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA",
    "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture",
]
ID = "StudyInstanceUID"

train = pd.read_csv(COMP / "train.csv")
print(f"train.csv: {len(train)} studies, {len(train.columns)} columns")
print(f"columns: {list(train.columns)}\n")


# -----------------------------------------------------------------------------
# STEP 3 - THE MOST IMPORTANT NUMBER IN THIS PROJECT
#
# How many studies actually have labels?
#
# Careful here, because this is a trap that fooled me. In pandas:
#   .sum()    treats a missing value (NaN) as ZERO
#   .mean()   SKIPS missing values entirely
#
# So if a column is 98% empty, .sum() / len(df) makes it look like a very rare
# finding, when really it is a mostly-UNLABELLED column. Those two situations
# need completely different work, so always count the non-missing values.
# -----------------------------------------------------------------------------
labelled_mask = train[LABELS].notna().any(axis=1)
n_labelled = int(labelled_mask.sum())

print("=" * 70)
print(f"  {n_labelled} of {len(train)} studies have labels  ({n_labelled/len(train):.1%})")
print(f"  {len(train) - n_labelled} have NO labels, only a text report")
print("=" * 70)
print()

print("per finding, among the labelled studies only:")
print(f"  {'finding':20} {'labelled':>9} {'positive':>9} {'rate':>7}")
for label in LABELS:
    labelled = int(train[label].notna().sum())
    positive = int(train[label].sum())
    rate = positive / labelled if labelled else float("nan")
    print(f"  {label:20} {labelled:>9} {positive:>9} {rate:>6.0%}")
print()

# Why this matters for the metric: the competition scores macro-averaged
# AUC-ROC, which weights all twelve findings EQUALLY. MCL has the fewest
# positives but is worth exactly as much of the score as Effusion.


# -----------------------------------------------------------------------------
# STEP 4 - read an actual report
#
# The 4,349 unlabelled studies are not useless: each carries a radiologist's
# report. Those reports are the only supervision available for them. They are
# in many languages.
# -----------------------------------------------------------------------------
unlabelled = train[~labelled_mask]
print("=" * 70)
print("  A REPORT FROM AN UNLABELLED STUDY")
print("=" * 70)
example = unlabelled["Report"].dropna().iloc[0]
print(example[:1200])
print()
print(f"(reports present: {int(train['Report'].notna().sum())} of {len(train)})")
print("Note: test.csv has NO Report column, so reports exist only at training")
print("time. They can produce labels; they cannot be a model input.\n")


# -----------------------------------------------------------------------------
# STEP 5 - how the images are stored
#
# Three levels deep:
#   train_series / <StudyInstanceUID> / <SeriesInstanceUID> / <file>.dcm
#
# One study has several SERIES (different scan orientations and settings).
# train_series.csv tells you what each series is.
# -----------------------------------------------------------------------------
series = pd.read_csv(COMP / "train_series.csv")
print("=" * 70)
print("  SERIES METADATA")
print("=" * 70)
print(f"{len(series)} series across {series[ID].nunique()} studies "
      f"({len(series)/series[ID].nunique():.1f} per study)\n")
print(series["Anatomical_Plane"].value_counts().to_string())
print()
print(pd.crosstab(series["Fluid_Sensitive"], series["Fat_Suppression"]))
print()


# -----------------------------------------------------------------------------
# STEP 6 - load one study and LOOK at it
#
# Two traps live in this code, both of which fail silently:
#
# TRAP 1: Path.suffix is useless here. Every ID is a dotted number like
#         1.2.826.0.1.3680043.8.498.<digits>, so Python thinks the "extension"
#         is the last chunk of the ID. Test the NAME ends with .dcm instead.
#
# TRAP 2: Do NOT sort slices by ImagePositionPatient[2] (the z coordinate).
#         That only orders AXIAL scans. A sagittal scan advances along x and a
#         coronal one along y, and most of this data is sagittal or coronal.
#         Sort by position along the slice normal instead, which works for any
#         orientation. Get this wrong and the volume still loads, the model
#         still trains, it just cannot learn anything about slice order.
# -----------------------------------------------------------------------------
import pydicom


def dicom_files(folder):
    return sorted(p for p in folder.iterdir() if p.name.lower().endswith(".dcm"))


def slice_position(ds):
    """Where this slice sits along the through-plane axis."""
    try:
        orient = [float(v) for v in ds.ImageOrientationPatient]
        pos = [float(v) for v in ds.ImagePositionPatient]
        normal = np.cross(orient[:3], orient[3:])   # direction the stack runs
        return float(np.dot(pos, normal))
    except Exception:
        return float(getattr(ds, "InstanceNumber", 0) or 0)


def load_series(series_dir):
    """Return one series as an array shaped (slices, height, width)."""
    paths = dicom_files(series_dir)
    if not paths:
        raise FileNotFoundError(f"no .dcm files in {series_dir}")
    slices = [pydicom.dcmread(str(p)) for p in paths]
    slices.sort(key=slice_position)
    return np.stack([s.pixel_array.astype(np.float32) for s in slices])


# Pick a labelled study that has a sagittal fluid-sensitive series. Sagittal is
# the view where the cruciate ligaments and menisci are clearest.
labelled = train[labelled_mask]
chosen_study = chosen_series = None
for study_id in labelled[ID]:
    rows = series[(series[ID] == study_id) & (series["Anatomical_Plane"] == "Sagittal")]
    if not rows.empty and (COMP / "train_series" / study_id).exists():
        chosen_study = study_id
        chosen_series = rows.iloc[0]["SeriesInstanceUID"]
        break

print("=" * 70)
print("  ONE STUDY, LOADED")
print("=" * 70)
volume = load_series(COMP / "train_series" / chosen_study / chosen_series)
print(f"study  {chosen_study[-12:]}")
print(f"volume {volume.shape}  (slices, height, width)")
print(f"values {volume.min():.0f} to {volume.max():.0f}")

truth = labelled[labelled[ID] == chosen_study].iloc[0]
present = [lab for lab in LABELS if truth[lab] == 1]
print(f"findings recorded for this knee: {present or 'none'}\n")

# Draw nine evenly spaced slices across the stack.
picks = np.linspace(0, len(volume) - 1, 9).round().astype(int)
fig, axes = plt.subplots(3, 3, figsize=(11, 11))
for ax, index in zip(axes.ravel(), picks):
    ax.imshow(volume[index], cmap="gray")
    ax.set_title(f"slice {index}", fontsize=9)
    ax.axis("off")
fig.suptitle(
    f"Sagittal knee MRI  |  findings: {', '.join(present) if present else 'none'}",
    fontsize=12,
)
plt.tight_layout()
plt.show()


# -----------------------------------------------------------------------------
# STEP 7 - what you should now believe
# -----------------------------------------------------------------------------
print("=" * 70)
print("  WHAT THIS TELLS US")
print("=" * 70)
print(f"""
1. Only {n_labelled} studies are labelled. Training an image model directly on
   {n_labelled} examples of twelve findings will not work. The next job is
   turning the {len(train) - n_labelled} reports into labels.

2. Reports are training-only. test.csv has no Report column, so the final
   model must predict from images alone.

3. Each study has several series. Choosing which one to feed the model is a
   real decision: sagittal for ligaments and menisci, coronal for the
   collateral ligaments, axial for the kneecap and the joint lining.

4. The metric weights all twelve findings equally, so the rarest finding is
   worth as much as the commonest. Do not let a model win by only learning
   the easy ones.
""")
