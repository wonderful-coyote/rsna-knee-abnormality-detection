# =============================================================================
# 04 INSPECT SERIES  -  diagnostic, one self-contained script
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  CPU,  Internet off,  + Add Input the competition.  About a minute.
#
# WHY THIS EXISTS
# The preprocess v4/v5 preview showed, for the 4th training study, a round
# cross-section of the knee (condyles, vessels) in the CORONAL column. The v5
# plane check found no wrong labels, but it only reads the FIRST slice's
# header. So: is the series really coronal, are its orientation tags missing,
# or does the folder MIX orientations (scout images inside a coronal series)?
# This reads EVERY header of every series of one study and says, slice by
# slice, which plane it is and which slices the pipeline would keep.
# =============================================================================
SCRIPT_VERSION = "04_inspect_series.py  v1  (2026-09-26)"

STUDY_INDEX = 3        # row of train.csv (0 = first). The preview's 4th row is 3.

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
ID = "StudyInstanceUID"
AXIS_PLANE = ("Sagittal", "Coronal", "Axial")
print(SCRIPT_VERSION)


def find_competition_dir(max_depth=6):
    level = [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            if any(e.name == "train_series.csv" for e in entries):
                return Path(folder)
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    raise FileNotFoundError("Competition data not attached.")


def geometry(ds):
    """(plane or '?', normal rounded, strength of its main component)."""
    try:
        v = [float(x) for x in ds.ImageOrientationPatient]
        normal = np.cross(v[:3], v[3:])
        normal = normal / np.linalg.norm(normal)
    except Exception:
        return "no tag", None, 0.0
    axis = int(np.argmax(np.abs(normal)))
    strength = float(abs(normal[axis]))
    rounded = tuple(float(x) + 0.0 for x in np.round(normal, 2))    # + 0.0 turns -0.0 into 0.0
    return (AXIS_PLANE[axis] if strength >= 0.8 else "unclear"), rounded, strength


COMP = find_competition_dir()
SERIES = pd.read_csv(COMP / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
study = pd.read_csv(COMP / "train.csv", dtype={ID: str})[ID].iloc[STUDY_INDEX]
rows = SERIES[SERIES[ID] == study]
print(f"study {STUDY_INDEX}: {study}   {len(rows)} series\n")

for _, row in rows.iterrows():
    folder = COMP / "train_series" / study / row["SeriesInstanceUID"]
    paths = sorted(p for p in folder.iterdir() if p.name.lower().endswith(".dcm"))
    headers = [pydicom.dcmread(str(p), stop_before_pixels=True) for p in paths]
    print("=" * 100)
    print(f"CSV label: {row['Anatomical_Plane']:9}  fluid-sensitive: {row['Fluid_Sensitive']}"
          f"   files: {len(paths)}   description: {getattr(headers[0], 'SeriesDescription', '')!r}"
          if headers else f"CSV label: {row['Anatomical_Plane']}   NO FILES")
    if not headers:
        continue
    kinds = Counter()
    for h in headers:
        plane, normal, _ = geometry(h)
        image_type = "\\".join(str(x) for x in getattr(h, "ImageType", []))[:40]
        kinds[(plane, normal, (int(h.Rows), int(h.Columns)), image_type)] += 1
    print("  slices by geometry  (plane from the header / slice normal / rows x cols / ImageType):")
    for (plane, normal, shape, image_type), count in kinds.most_common():
        print(f"    {count:>4} x  {plane:9} normal {normal}  {shape[0]}x{shape[1]}  {image_type}")

    # What load_series keeps: the most common image size, sorted by position,
    # 24 evenly spaced. Which planes are the kept slices, and the middle one?
    shape = Counter((int(h.Rows), int(h.Columns)) for h in headers).most_common(1)[0][0]
    same = [h for h in headers if (int(h.Rows), int(h.Columns)) == shape]

    def position(h):
        try:
            v = [float(x) for x in h.ImageOrientationPatient]
            axis = int(np.argmax(np.abs(np.cross(v[:3], v[3:]))))
            return float(h.ImagePositionPatient[axis])
        except Exception:
            return float(getattr(h, "InstanceNumber", 0) or 0)

    same.sort(key=position)
    keep = np.linspace(0, len(same) - 1, 24).round().astype(int)
    kept = [geometry(same[i])[0] for i in keep]
    print(f"  the 24 slices the pipeline keeps: {dict(Counter(kept))}"
          f"   middle one (the preview): {kept[12]}")
    print(f"  first slice (the only one v5 checks): {geometry(same[0])[0]}")

print("""
How to read this: a coronal-labelled series whose slices are ALL coronal means
the preview image is a real (unusual) coronal slice. Mixed planes inside one
series mean scout images are getting into the stack. 'no tag' or 'unclear'
means the header cannot say. Paste the whole output back.
""")
