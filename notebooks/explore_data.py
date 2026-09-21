# ---------------------------------------------------------------------------
# Data reconnaissance. Run this FIRST, on Kaggle, on CPU.
#
# Purpose: answer the two questions this repo cannot answer offline - what the
# real label columns are, and how the image files are laid out - without
# downloading anything. The competition data is already mounted read-only at
# /kaggle/input, so this costs no bandwidth and no local disk.
#
# Deliberately SELF-CONTAINED: no `src` import, nothing to upload first. Paste
# it into a fresh Kaggle notebook attached to the competition and run it.
#
# Every section is wrapped so one surprise does not kill the run. The point is
# to come back with a full report, not to stop at the first unexpected thing.
#
# The last cell prints a JSON summary. Copy that out - it is what turns
# load_study_volume from a guess into an implementation.
# ---------------------------------------------------------------------------

# %% [markdown]
# # RSNA Knee - data reconnaissance
#
# Read-only inspection of the mounted competition data. Writes nothing, trains
# nothing, costs no GPU quota. Run on CPU.

# %%
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)

findings = {}


def section(name):
    """Run a block, record what it found, never let it abort the notebook."""

    def wrap(fn):
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        try:
            result = fn()
            findings[name] = result
            return result
        except Exception:
            print(traceback.format_exc())
            findings[name] = {"error": traceback.format_exc(limit=2)}
            return None

    return wrap


# %%
# Where the competition data actually is. Kaggle does NOT always mount it at
# /kaggle/input/<slug>: it can also land at /kaggle/input/competitions/<slug>.
# So search one level deep and RANK the candidates, because a notebook usually
# has several inputs attached and picking the wrong one fails later and more
# confusingly than picking none.
EXCLUDE_HINTS = ("code", "checkpoint", "weight", "model", "output", "src")


def find_competition_dir(root=Path("/kaggle/input"), keyword="knee"):
    if not root.exists():
        return None

    candidates = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        candidates.append(entry)
        try:
            candidates.extend(child for child in entry.iterdir() if child.is_dir())
        except (PermissionError, OSError):
            pass

    def rank(path):
        name = path.name.lower()
        score = 0
        if any(hint in name for hint in EXCLUDE_HINTS):
            score -= 10
        if keyword in name:
            score += 2
        if (path / "train.csv").exists():   # the decisive signal
            score += 4
        elif any(path.glob("*.csv")):
            score += 1
        return score

    if not candidates:
        return None
    best = max(candidates, key=rank)
    return best if rank(best) > 0 else None


@section("mount")
def _():
    root = Path("/kaggle/input")
    if not root.exists():
        raise FileNotFoundError("/kaggle/input does not exist - are you on Kaggle?")

    # Print the tree two levels down regardless, so a failure here is
    # diagnosable from the output rather than needing another run.
    print("tree under /kaggle/input:")
    for entry in sorted(root.iterdir()):
        print(f"  {entry.name}{'/' if entry.is_dir() else ''}")
        if entry.is_dir():
            try:
                for child in sorted(entry.iterdir())[:10]:
                    print(f"      {child.name}{'/' if child.is_dir() else ''}")
            except (PermissionError, OSError) as exc:
                print(f"      (unreadable: {exc})")

    found = find_competition_dir()
    if found is None:
        raise FileNotFoundError(
            "Could not identify the competition directory in the tree above. "
            "Add the competition via '+ Add Input' if it is missing. If it IS "
            "there, paste this tree back and the detection can be widened."
        )

    print(f"\nusing: {found}")
    return {"competition_dir": str(found), "name": found.name}


# Fail with the reason rather than a KeyError three lines later.
if "competition_dir" not in (findings.get("mount") or {}):
    raise SystemExit(
        "Competition data was not located - see the tree printed above. "
        "Everything below depends on it, so stopping here."
    )

COMP = Path(findings["mount"]["competition_dir"])


# %%
@section("file_tree")
def _():
    """Top two levels plus file counts. A full walk of 5,000 studies is slow."""
    tree = {}
    for entry in sorted(COMP.iterdir()):
        if entry.is_file():
            tree[entry.name] = {"type": "file", "size_mb": round(entry.stat().st_size / 1e6, 2)}
            print(f"{entry.name:40} file  {tree[entry.name]['size_mb']:>10} MB")
        else:
            children = list(entry.iterdir())
            sample = sorted(c.name for c in children[:5])
            tree[entry.name] = {
                "type": "dir",
                "n_children": len(children),
                "sample_children": sample,
                "child_is_dir": children[0].is_dir() if children else None,
            }
            print(f"{entry.name:40} dir   {len(children):>10} children")
            print(f"{'':40}       sample: {sample}")
            # One level deeper, to see whether a study is a folder of slices.
            if children and children[0].is_dir():
                grand = list(children[0].iterdir())
                exts = sorted({Path(g.name).suffix for g in grand})
                tree[entry.name]["grandchild_count"] = len(grand)
                tree[entry.name]["grandchild_extensions"] = exts
                tree[entry.name]["grandchild_sample"] = sorted(g.name for g in grand[:5])
                print(f"{'':40}       {children[0].name}/ has {len(grand)} files, ext {exts}")
    return tree


# %%
@section("csv_files")
def _():
    """Every CSV: shape, columns, dtypes, head."""
    out = {}
    for path in sorted(COMP.glob("*.csv")):
        # Read fully rather than counting newlines: a report field containing a
        # newline makes a line count wrong, and reports are the whole point here.
        frame = pd.read_csv(path)
        total = len(frame)
        out[path.name] = {
            "rows": total,
            "columns": list(frame.columns),
            "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
        }
        print(f"\n--- {path.name}  ({total} rows) ---")
        print("columns:", list(frame.columns))
        print(frame.head(3).to_string())
    return out


# %%
# The label question. Any column that is not an identifier and holds only
# 0/1/NaN is a candidate target. Twelve is the expected count.
@section("labels")
def _():
    train_path = COMP / "train.csv"
    if not train_path.exists():
        candidates = [p for p in COMP.glob("*.csv") if "train" in p.name.lower()]
        if not candidates:
            raise FileNotFoundError(f"no train csv among {[p.name for p in COMP.glob('*.csv')]}")
        train_path = candidates[0]

    frame = pd.read_csv(train_path)
    print(f"{train_path.name}: {frame.shape[0]} rows x {frame.shape[1]} columns")

    known_ids = {
        "study_id", "StudyInstanceUID", "studyinstanceuid", "series_id",
        "SeriesInstanceUID", "patient_id", "PatientID", "id", "site_id",
        "laterality", "report", "report_text", "language", "fold",
    }

    binary, other = [], []
    for col in frame.columns:
        values = set(frame[col].dropna().unique().tolist())
        if values and values.issubset({0, 1, 0.0, 1.0, True, False}):
            binary.append(col)
        elif col not in known_ids:
            other.append(col)

    print(f"\nbinary columns ({len(binary)}):")
    print(f"  {'label':32} {'labelled':>9} {'positive':>9} {'prevalence':>11}")
    for col in binary:
        labelled = int(frame[col].notna().sum())
        positives = int(frame[col].sum())
        rate = positives / labelled if labelled else float("nan")
        print(f"  {col:32} {labelled:>9} {positives:>9} {rate:>10.1%}")

    # THE question. A column that is mostly NaN is not a rare finding, it is an
    # unlabelled study, and the two demand completely different approaches.
    labelled_any = int(frame[binary].notna().any(axis=1).sum())
    print(f"\n  rows with ANY label: {labelled_any} of {len(frame)} "
          f"({labelled_any / len(frame):.2%})")
    if labelled_any < len(frame) * 0.5:
        print(
            f"\n  >>> ONLY {labelled_any} STUDIES ARE LABELLED. The other "
            f"{len(frame) - labelled_any} carry no ground truth.\n"
            f"  >>> This is a WEAKLY SUPERVISED problem. The supervision for the\n"
            f"  >>> rest has to come from somewhere else - almost certainly the\n"
            f"  >>> free-text reports."
        )

    print(f"\nnon-binary, non-identifier columns: {other}")
    print(f"\nEXPECTED 12 binary labels, FOUND {len(binary)}")

    # Multi-label structure matters: co-occurrence rules out a softmax head.
    if binary:
        per_study = frame[binary].fillna(0).sum(axis=1)
        print(f"\nfindings per study: mean {per_study.mean():.2f}, max {int(per_study.max())}")
        print(f"studies with zero findings: {(per_study == 0).sum()} ({(per_study == 0).mean():.1%})")

    return {
        "source": train_path.name,
        "n_rows": int(frame.shape[0]),
        "binary_columns": binary,
        "n_binary": len(binary),
        "other_columns": other,
        "all_columns": list(frame.columns),
        "n_labelled_rows": labelled_any,
        "labelled_per_column": {c: int(frame[c].notna().sum()) for c in binary},
        "positives": {c: int(frame[c].sum()) for c in binary},
        "prevalence_among_labelled": {c: float(frame[c].mean()) for c in binary},
    }


# %%
# The reports. The single biggest architecture question is whether they exist
# at TEST time. If they are train-only, a report branch cannot be a test-time
# input and is only usable for distillation or pseudo-labelling.
@section("reports")
def _():
    report_frames = {}
    for path in sorted(COMP.glob("*.csv")):
        frame = pd.read_csv(path, nrows=200)
        # Test "not numeric", never `dtype == object`: pandas 3 gives string
        # columns a `str` dtype, so the object test silently finds no reports
        # and the notebook confidently reports that none exist.
        text_cols = []
        for c in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[c]):
                continue
            values = frame[c].dropna().astype(str)
            if values.empty:
                continue
            # Length alone is not enough: a DICOM UID is 64 characters and
            # matched, so every table with a StudyInstanceUID looked like it
            # carried reports. Prose has spaces; identifiers do not.
            if values.str.len().mean() > 40 and values.str.count(r"\s").mean() > 3:
                text_cols.append(c)
        if text_cols:
            report_frames[path.name] = text_cols
            print(f"\n{path.name} has long-text columns: {text_cols}")
            for col in text_cols[:1]:
                sample = frame[col].dropna().iloc[0]
                print(f"  sample from '{col}':\n  {str(sample)[:400]}")

    train_has = any("train" in n.lower() for n in report_frames)
    test_has = any("test" in n.lower() for n in report_frames)
    print(f"\ntables carrying long text: {list(report_frames) or 'NONE'}")
    print(f"\nreports present in a TRAIN table: {train_has}")
    print(f"reports present in a TEST table:  {test_has}")
    if train_has and not test_has:
        print(
            "\n>>> Reports look TRAIN-ONLY. A report branch cannot be a test-time\n"
            ">>> input. Use them for distillation or pseudo-labels instead."
        )
    return {"tables_with_text": report_frames, "train_has": train_has, "test_has": test_has}


# %%
# One study, end to end. This is what load_study_volume has to reproduce.
@section("one_study")
def _():
    image_dirs = [
        p for p in COMP.iterdir()
        if p.is_dir() and any(k in p.name.lower() for k in ("image", "train", "dicom", "series"))
    ]
    if not image_dirs:
        image_dirs = [p for p in COMP.iterdir() if p.is_dir()]
    if not image_dirs:
        raise FileNotFoundError("no image directories found")

    root = image_dirs[0]
    print("image root:", root.name)

    study_dirs = [p for p in list(root.iterdir())[:50] if p.is_dir()]
    if not study_dirs:
        files = sorted(root.iterdir())[:10]
        print("root holds files directly, not study folders:", [f.name for f in files])
        return {"image_root": root.name, "layout": "flat", "sample_files": [f.name for f in files]}

    study = study_dirs[0]
    contents = sorted(study.iterdir())
    print(f"study '{study.name}': {len(contents)} entries")
    print("  first few:", [c.name for c in contents[:6]])

    nested = contents[0].is_dir() if contents else False
    if nested:
        print("  >>> NESTED: study/ contains SERIES folders, not slices directly.")
        series = sorted(contents[0].iterdir())
        print(f"  series '{contents[0].name}': {len(series)} files, e.g. {[s.name for s in series[:4]]}")
        slice_paths = series
    else:
        slice_paths = contents

    info = {
        "image_root": root.name,
        "layout": "study/series/slices" if nested else "study/slices",
        "n_studies_sampled": len(study_dirs),
        "example_study": study.name,
        "slices_in_example": len(slice_paths),
        "extensions": sorted({p.suffix for p in slice_paths}),
    }

    # Read one slice and report the tags that drive ordering and normalisation.
    try:
        import pydicom

        dcm = pydicom.dcmread(str(slice_paths[0]))
        pixels = dcm.pixel_array
        tags = {
            "shape": list(pixels.shape),
            "dtype": str(pixels.dtype),
            "min": float(pixels.min()),
            "max": float(pixels.max()),
        }
        for tag in (
            "Modality", "SeriesDescription", "ImagePositionPatient", "InstanceNumber",
            "SliceLocation", "PixelSpacing", "SliceThickness", "Rows", "Columns",
            "PhotometricInterpretation", "BodyPartExamined", "Laterality",
            "MagneticFieldStrength", "Manufacturer",
        ):
            value = getattr(dcm, tag, None)
            if value is not None:
                tags[tag] = str(value)
                print(f"  {tag:28} {value}")
        info["dicom"] = tags
        print(f"  pixel array {pixels.shape} {pixels.dtype}, range [{pixels.min()}, {pixels.max()}]")
    except Exception as exc:
        print(f"  (not DICOM, or pydicom failed: {exc})")
        info["dicom"] = None

    return info


# %%
# How much do series lengths and in-plane sizes vary? Drives SLICES_PER_SERIES
# and IMAGE_SIZE, and warns if a fixed-shape assumption is wrong.
@section("series_variability")
def _():
    root_name = findings.get("one_study", {}).get("image_root")
    if not root_name:
        return {"skipped": "no image root"}
    root = COMP / root_name

    lengths = []
    for study in list(root.iterdir())[:30]:
        if not study.is_dir():
            continue
        entries = list(study.iterdir())
        if entries and entries[0].is_dir():
            lengths.extend(len(list(s.iterdir())) for s in entries)
        else:
            lengths.append(len(entries))

    if not lengths:
        return {"skipped": "no studies"}

    lengths = np.array(lengths)
    stats = {
        "n_sampled": len(lengths),
        "min": int(lengths.min()),
        "p25": int(np.percentile(lengths, 25)),
        "median": int(np.median(lengths)),
        "p75": int(np.percentile(lengths, 75)),
        "max": int(lengths.max()),
    }
    print("slices per series across", len(lengths), "sampled series:")
    print(" ", stats)
    return stats


# %%
# Total size on the mount, so the training budget is grounded in a real number.
@section("dataset_size")
def _():
    total = 0
    count = 0
    for dirpath, _, filenames in os.walk(COMP):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
                count += 1
            except OSError:
                pass
    print(f"{count} files, {total / 1e9:.1f} GB on the mount")
    print("(mounted read-only - none of this is downloaded or counted against your disk)")
    return {"n_files": count, "total_gb": round(total / 1e9, 2)}


# %% [markdown]
# ## Summary
#
# Copy the JSON below. It contains everything needed to implement
# `load_study_volume` and replace the inferred label names.

# %%
print(json.dumps(findings, indent=2, default=str))
