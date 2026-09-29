# =============================================================================
# 06 CHECK CROP  -  diagnostic, one self-contained script
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  CPU,  Internet off,
#   + Add Input -> Your Work -> preprocess_images     (the v7 cache, T6's)
#   and, to COMPARE, any other cache (e.g. a v8 trial): every attached cache is
#   checked and printed side by side. Set LIMIT = 50 to compare a 50-study trial
#   with the same 50 studies of a full cache.
# Runtime: a few minutes. It reads 3 slices per plane per study, no DICOMs.
#
# WHY THIS EXISTS
# T6 is weaker than T3 on PF OA (patellofemoral arthritis): five folds
# averaged 0.807 against 0.830, four of five folds near 0.79. PF OA needs the
# kneecap, which sits at the FRONT of the knee. The v7 crop keeps 140 mm around
# the knee (v6 kept 160), and in the trial preview the sagittal pictures
# looked tight: soft tissue reached both side edges. If the crop regularly
# cuts off the front of the knee in sagittal images, that would explain PF OA,
# and the fix is a wider or shifted sagittal crop. If it does not, the crop is
# not the problem and the next suspect is resolution.
#
# WHAT IT MEASURES
# For each plane and each edge of the picture: in what share of studies does
# knee tissue (not black background) run into that edge? Tissue at an edge
# means the knee continues beyond it: something was cut off. Measured on three
# slices per series (a quarter, half and three quarters of the way through).
#
# WHICH EDGE IS WHICH. preprocess_images turns every image so its rows and
# columns run towards the patient's positive axes (DICOM: +x = patient's left,
# +y = back, +z = head). For the usual scanner layout that makes:
#   sagittal:  left edge = FRONT of the knee, right = back,
#              top = towards the foot, bottom = towards the hip
#   coronal:   left = patient's right, right = patient's left, top = foot side
#   axial:     top = FRONT (the kneecap is at the top: the previews agree),
#              bottom = back, left = patient's right
# (A scanner that stores its sagittal images rotated a quarter turn would swap
# front/back with top/bottom; the preview of the worst studies shows which.)
# It prints counts only, and saves a picture of the most-cut sagittal slices.
# =============================================================================
SCRIPT_VERSION = "06_check_crop.py  v3  (2026-09-29)"

LIMIT = None           # None = every study in the cache; 50 = the first 50, to compare with a
                       # 50-study trial cache on exactly the same studies
EDGE_PX = 4            # the outer band checked: 4 pixels = 1.7 mm at 0.42 mm per pixel
TISSUE_LEVEL = 25      # brighter than this (of 255) counts as tissue, not background
TOUCH_SHARE = 0.30     # an edge is "touched" when this share of its band is tissue
CHUNK = 200            # studies read at a time

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
PLANES = ("Sagittal", "Coronal", "Axial")
EDGE_NAMES = {
    "Sagittal": {"left": "FRONT (kneecap side)", "right": "back", "top": "foot side", "bottom": "hip side"},
    "Coronal": {"left": "patient's right", "right": "patient's left", "top": "foot side", "bottom": "hip side"},
    "Axial": {"top": "FRONT (kneecap side)", "bottom": "back", "left": "patient's right",
              "right": "patient's left"},
}
print(SCRIPT_VERSION)


def find_file(name, max_depth=6):
    """Shallowest folders first, never into the DICOM folders."""
    level = [INPUT_ROOT]
    for _ in range(max_depth):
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
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    raise FileNotFoundError(f"{name} not found: attach preprocess_images (the v7 cache).")


def edge_bands(slices):
    """{edge: the outer EDGE_PX pixels of every slice}, for slices shaped (..., H, W)."""
    return {"left": slices[..., :, :EDGE_PX], "right": slices[..., :, -EDGE_PX:],
            "top": slices[..., :EDGE_PX, :], "bottom": slices[..., -EDGE_PX:, :]}


def find_caches(max_depth=6):
    """Every folder under the inputs holding a primary cache (cache_config.json), shallowest first."""
    hits, level = [], [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            if any(e.name == "cache_config.json" for e in entries):
                hits.append(Path(folder))
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    if not hits:
        raise FileNotFoundError("No cache_config.json found: attach preprocess_images.")
    return hits


def check(folder, number):
    """Edge report for one cache; returns (label, sagittal front, sagittal back, axial front)."""
    config = json.loads((folder / "cache_config.json").read_text())
    index = pd.read_csv(folder / "cache_index.csv")
    images = np.load(folder / "cache_images.npy", mmap_mode="r")
    n_slices, size = config["n_slices"], config["size"]
    if LIMIT:
        index = index.iloc[:LIMIT]
    positions = sorted({n_slices // 4, n_slices // 2, (3 * n_slices) // 4})
    label = (f"[{number}] {config.get('crop_mm')} mm, centred on the {config.get('crop_centre', 'knee')},"
             f" {len(index)} studies ({config.get('script_version')})")
    print("\n" + "=" * 78 + f"\n  CACHE {label}\n  in {folder}\n" + "=" * 78)
    print(f"checking slices {positions} of each series; edge band {EDGE_PX} px"
          + (f" = {EDGE_PX * config['crop_mm'] / size:.1f} mm" if config.get("crop_mm") else ""))

    planes = index["planes"].to_numpy()
    touched = {plane: {edge: [] for edge in ("left", "right", "top", "bottom")} for plane in PLANES}
    padded = {plane: {edge: [] for edge in ("left", "right", "top", "bottom")} for plane in PLANES}
    front_share = np.full(len(index), np.nan)            # sagittal front-edge tissue share per study
    for start in range(0, len(index), CHUNK):
        rows = np.arange(start, min(start + CHUNK, len(index)))
        block = np.asarray(images[rows[0]:rows[-1] + 1][:, :, positions])     # (studies, planes, 3, H, W)
        for k, plane in enumerate(PLANES):
            present = (planes[rows] >> k) & 1 == 1
            for edge, band in edge_bands(block[:, k]).items():
                tissue = (band > TISSUE_LEVEL).reshape(len(rows), -1).mean(axis=1)
                zeros = (band == 0).reshape(len(rows), -1).mean(axis=1)
                touched[plane][edge] += list((tissue > TOUCH_SHARE)[present])
                padded[plane][edge] += list((zeros > 0.9)[present])
                if plane == "Sagittal" and edge == "left":
                    front_share[rows[present]] = tissue[present]

    print("\nShare of studies where knee tissue runs into each edge (something is cut off there),")
    print("and where the edge is padding (the scanner's view was smaller than the crop):")
    for plane in PLANES:
        print(f"\n  {plane}  ({len(touched[plane]['left'])} studies)")
        for edge in ("left", "right", "top", "bottom"):
            t, p = np.mean(touched[plane][edge]), np.mean(padded[plane][edge])
            print(f"    {edge:6} = {EDGE_NAMES[plane][edge]:22}  tissue at the edge {t:6.1%}   padding {p:6.1%}")

    sag_front = np.mean(touched["Sagittal"]["left"])
    sag_back = np.mean(touched["Sagittal"]["right"])
    ax_front = np.mean(touched["Axial"]["top"])
    print(f"\nSAGITTAL FRONT cut in {sag_front:.1%} of studies (back {sag_back:.1%});"
          f" AXIAL FRONT cut in {ax_front:.1%}.")
    if sag_front >= 0.25:
        print("VERDICT: the sagittal crop often cuts the front of the knee. A wider or front-shifted"
              " sagittal crop is worth a cache and one fold.")
    elif sag_front >= 0.10:
        print("VERDICT: the front is cut in a minority of studies. Possibly part of PF OA; look at the"
              " picture before deciding.")
    else:
        print("VERDICT: the crop rarely cuts the front of the knee. It is not the reason PF OA is weaker;"
              " look at resolution next.")

    # Numbers say how often; a picture says whether "tissue at the edge" really is
    # the kneecap being cut. The 8 sagittal middle slices with the most tissue at
    # the front edge, 2 rows of 4.
    worst = [int(i) for i in np.argsort(-np.nan_to_num(front_share, nan=-1))[:8]
             if front_share[i] == front_share[i]]
    if worst:
        import cv2
        middle = n_slices // 2
        tiles = ([np.asarray(images[i, 0, middle]) for i in worst]
                 + [np.zeros((size, size), np.uint8)] * (8 - len(worst)))
        picture = np.concatenate([np.concatenate(tiles[:4], axis=1), np.concatenate(tiles[4:], axis=1)], axis=0)
        name = f"crop_check_{number}_worst_front.png"
        cv2.imwrite(str(WORKING / name), picture)
        print(f"\npicture: {name}  (the 8 sagittal slices with the most tissue at the LEFT = front"
              f" edge; their front shares: {', '.join(f'{front_share[i]:.0%}' for i in worst)})")
        try:
            from IPython.display import Image, display
            display(Image(filename=str(WORKING / name)))
        except Exception:
            pass
    return label, sag_front, sag_back, ax_front


results = [check(folder, number) for number, folder in enumerate(find_caches())]
if len(results) > 1:
    print("\n" + "=" * 78 + "\n  SIDE BY SIDE" + (f" (the first {LIMIT} studies of each)" if LIMIT else ""))
    print(f"  {'sagittal front':>15} {'sagittal back':>14} {'axial front':>12}   cache")
    for label, sag_front, sag_back, ax_front in results:
        print(f"  {sag_front:>15.1%} {sag_back:>14.1%} {ax_front:>12.1%}   {label}")
print("""
How to read this: the top and bottom edges of sagittal and coronal pictures
cut through the thigh and shin bones, so tissue there is expected. The number
that matters is the FRONT edge: sagittal left, axial top. Paste the output and
the picture back.
""")
