# =============================================================================
# 03 - WHICH KNEE?  A diagnostic, not part of the pipeline
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator None (CPU),  Internet off,  + Add Input the competition
# Runtime: about 5 minutes.
#
# -----------------------------------------------------------------------------
# WHY THIS EXISTS
#
# The preprocess trial found the knee's side (left or right) for only 52% of
# studies, all from one DICOM tag. Side matters: the medial meniscus is on the
# LEFT of the image for one knee and the RIGHT for the other, and "Medial
# Meniscus" vs "Lateral Meniscus" are two separate findings we are scored on.
# Mirroring left knees onto right ones lets the model learn each finding once.
#
# This looks for the side in three other places, and checks each against the
# others, because a source we have not checked is a guess:
#
#   A  every text field in the DICOM header, not just the four we read now
#   B  the slice coordinates (does the scanner place left and right knees
#      on opposite sides of its centre?)
#   C  the radiology reports, which usually say "right knee". Train only -
#      test has no reports - but they are the best available answer key for
#      checking A and B.
# =============================================================================
SCRIPT_VERSION = "03_which_knee.py  v2  (2026-09-24)"

SAMPLE_N = 300      # training studies to inspect. Every public test study is added.

import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
ID = "StudyInstanceUID"
print(SCRIPT_VERSION)


def fold(text):
    """Lowercase, strip accents, and fix the Greek micro-sign / final-sigma traps."""
    decomposed = unicodedata.normalize("NFD", str(text).lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    stripped = stripped.replace("ı", "i").replace("İ", "i")
    return stripped.replace("µ", "μ").replace("ς", "σ")


def find_competition_dir(max_depth=4):
    # Shallowest first, never into the DICOM folders: on Kaggle's network
    # storage, walking their 29,000 folders costs minutes.
    level = [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            if any(e.name == "train_series.csv" and e.is_file() for e in entries):
                return Path(folder)
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    raise FileNotFoundError("Competition data not attached. + Add Input -> the competition.")


# -----------------------------------------------------------------------------
# What the pipeline does today (copied from the volume block): tags, then text.
# -----------------------------------------------------------------------------
CURRENT_WORDS = {
    "R": ("right", "rechts", "derecha", "derecho", "droit", "droite", "destro", "rt"),
    "L": ("left", "links", "izquierda", "izquierdo", "gauche", "sinistro", "lt"),
}


def current_detector(ds):
    for tag in ("Laterality", "ImageLaterality", "FrameLaterality"):
        value = str(getattr(ds, tag, "") or "").strip().upper()
        if value in ("R", "L"):
            return value
    text = " ".join(str(getattr(ds, t, "") or "") for t in
                    ("StudyDescription", "SeriesDescription", "ProtocolName", "BodyPartExamined")).lower()
    found = {s for s, words in CURRENT_WORDS.items()
             if re.search(r"(?<![a-z])(?:" + "|".join(words) + r")(?![a-z])", text)}
    return found.pop() if len(found) == 1 else "U"


# -----------------------------------------------------------------------------
# A wider net for header text. Deliberately generous: this is a search, and
# anything it finds is shown with examples so a false match is visible.
# "sag" (Turkish right) is left out: it is also the abbreviation for sagittal.
# -----------------------------------------------------------------------------
WIDE_WORDS = {
    "R": ["right", "rechts?", "rechter?", "derech[oa]", "droite?", "destr[oa]", "direit[oa]",
          "desn[oia]", "rt", "dx", "dcha"],
    "L": ["left", "links?", "linker?", "izquierd[oa]", "gauche", "sinistr[oa]", "esquerd[oa]",
          "lijev[oia]", "lt", "sx", "izq", "sol"],
}
WIDE = {s: re.compile(r"(?<![a-z])(?:" + "|".join(w) + r")(?![a-z])") for s, w in WIDE_WORDS.items()}
TEXT_VRS = {"LO", "SH", "CS", "ST", "LT", "UT"}


def header_hits(ds):
    """{tag keyword: (side, value)} for every text field naming exactly one side."""
    hits = {}
    for element in ds.iterall():
        if element.VR not in TEXT_VRS or element.keyword in ("", "PatientName"):
            continue
        value = str(element.value)
        folded = fold(value)
        if element.VR == "CS" and folded.strip() in ("r", "l"):
            hits[element.keyword] = (folded.strip().upper(), value)
            continue
        sides = {s for s, pattern in WIDE.items() if pattern.search(folded)}
        if len(sides) == 1:
            hits[element.keyword] = (sides.pop(), value)
    return hits


# -----------------------------------------------------------------------------
# Side from the report: "<side> knee" or "knee <side>", per language.
# -----------------------------------------------------------------------------
REPORT_PATTERNS = {
    "R": [r"(right|rt\.?)\s+knee", r"knee\s*[,:(-]?\s*right", r"rechte[sn]?\s+knie",
          r"knie(gelenk)?\s*[,:(-]?\s*rechts", r"rechter?\s*knie", r"rodilla\s+derecha",
          r"sag\s+diz", r"genou\s+droit", r"ginocchio\s+destro", r"joelho\s+direito",
          r"desn\w*\s+koljen", r"koljen\w*\s+desn", r"δεξι\w*\s+γονατ", r"γονατ\w*\s+δεξι"],
    "L": [r"(left|lt\.?)\s+knee", r"knee\s*[,:(-]?\s*left", r"linke[sn]?\s+knie",
          r"knie(gelenk)?\s*[,:(-]?\s*links", r"linker?\s*knie", r"rodilla\s+izquierda",
          r"sol\s+diz", r"genou\s+gauche", r"ginocchio\s+sinistro", r"joelho\s+esquerdo",
          r"lijev\w*\s+koljen", r"koljen\w*\s+lijev", r"αριστερ\w*\s+γονατ", r"γονατ\w*\s+αριστερ"],
}
REPORT = {s: re.compile("|".join(p)) for s, p in REPORT_PATTERNS.items()}


def report_side(text):
    if not isinstance(text, str) or not text.strip():
        return "no report"
    folded = fold(text)
    sides = {s for s, pattern in REPORT.items() if pattern.search(folded)}
    return sides.pop() if len(sides) == 1 else ("both" if sides else "not stated")


# =============================================================================
# RUN
# =============================================================================
COMP = find_competition_dir()
series = pd.read_csv(COMP / "train_series.csv", dtype=str)
test_series = pd.read_csv(COMP / "test_series.csv", dtype=str)
train = pd.read_csv(COMP / "train.csv", dtype={ID: str})

picked = train.sample(n=min(SAMPLE_N, len(train)), random_state=0)[ID].tolist()
jobs = [("train", s) for s in picked] + [("test", s) for s in test_series[ID].unique()]
tables = {"train": series, "test": test_series}

records, tag_examples = [], defaultdict(list)
tag_counts = {"known": Counter(), "unknown": Counter()}
for n, (split, study) in enumerate(jobs, start=1):
    rows = tables[split][tables[split][ID] == study]
    record = {"split": split, ID: study}
    hits_all = {}
    for _, row in rows.iterrows():
        folder = COMP / f"{split}_series" / study / row["SeriesInstanceUID"]
        files = sorted(p for p in folder.iterdir() if p.name.lower().endswith(".dcm")) if folder.exists() else []
        if not files:
            continue
        ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
        if record.get("current", "U") == "U":        # first series that yields a side
            record["current"] = current_detector(ds)
        hits_all.update(header_hits(ds))
        # B: the sagittal stack's position on the patient's left-right axis
        # (DICOM x runs towards the patient's LEFT).
        if row["Anatomical_Plane"] == "Sagittal" and "x" not in record:
            xs = []
            for path in files:
                try:
                    xs.append(float(pydicom.dcmread(str(path), stop_before_pixels=True)
                                    .ImagePositionPatient[0]))
                except Exception:
                    pass
            if xs:
                record["x"] = float(np.median(xs))
    record.setdefault("current", "U")
    group = "known" if record["current"] != "U" else "unknown"
    for keyword, (side, value) in hits_all.items():
        tag_counts[group][keyword] += 1
        if len(tag_examples[keyword]) < 4 and value not in tag_examples[keyword]:
            tag_examples[keyword].append(value)
    header_sides = {side for side, _ in hits_all.values()}
    record["header"] = header_sides.pop() if len(header_sides) == 1 else (
        "conflict" if header_sides else "U")
    records.append(record)
    if n % 100 == 0:
        print(f"  {n}/{len(jobs)} studies read")

frame = pd.DataFrame(records)
frame = frame.merge(train[[ID, "Report"]], on=ID, how="left")
frame["report"] = [report_side(r) if s == "train" else "no report"
                   for r, s in zip(frame["Report"], frame["split"])]
tr = frame[frame["split"] == "train"]
known, unknown = tr[tr["current"] != "U"], tr[tr["current"] == "U"]

print("\n" + "=" * 78)
print(f"  {len(tr)} training studies sampled + {len(frame) - len(tr)} public test studies")
print(f"  side found by the CURRENT pipeline: {len(known)} of {len(tr)} ({len(known) / len(tr):.0%})")
print("=" * 78)

# A ---------------------------------------------------------------------------
print("\nA. HEADER FIELDS THAT NAME A SIDE")
print("   'known'   = studies where the pipeline already finds the side")
print("   'unknown' = studies where it does not - a field that fires HERE is what we want\n")
keywords = sorted(set(tag_counts["known"]) | set(tag_counts["unknown"]),
                  key=lambda k: -(tag_counts["unknown"][k] * 1000 + tag_counts["known"][k]))
if not keywords:
    print("   none - no header text field names a side")
for keyword in keywords[:25]:
    examples = " | ".join(repr(str(v)[:40]) for v in tag_examples[keyword])
    print(f"   {keyword:34} known {tag_counts['known'][keyword]:>4}   unknown"
          f" {tag_counts['unknown'][keyword]:>4}   e.g. {examples}")

# C (before B, because B is judged against it) ---------------------------------
print("\nC. SIDE STATED IN THE REPORT (train only)")
print("   " + "   ".join(f"{k}: {v}" for k, v in tr["report"].value_counts().items()))
both = tr[tr["report"].isin(["R", "L"])]
print("\n   Does each source AGREE with the report? (the report is our answer key)")
for name, column in (("current pipeline", "current"), ("wider header search", "header")):
    decided = both[both[column].isin(["R", "L"])]
    agree = int((decided[column] == decided["report"]).sum())
    shown = f"{agree}/{len(decided)} agree ({agree / len(decided):.0%})" if len(decided) else "no overlap"
    print(f"     {name:22} {shown}")
print(f"\n   Unknown-side studies whose report states the side:"
      f" {int(unknown['report'].isin(['R', 'L']).sum())} of {len(unknown)}")

# B ---------------------------------------------------------------------------
print("\nB. SAGITTAL POSITION ON THE LEFT-RIGHT AXIS (x, mm; + is towards patient's left)")
side_truth = np.where(tr["report"].isin(["R", "L"]), tr["report"], tr["current"])
for side in ("R", "L"):
    xs = tr.loc[(side_truth == side) & tr["x"].notna(), "x"] if "x" in tr else pd.Series(dtype=float)
    if len(xs):
        print(f"   {side} knees (n={len(xs):>3}): median x {xs.median():7.1f}   "
              f"x > 0 in {(xs > 0).mean():.0%}   middle half {xs.quantile(.25):6.1f} to {xs.quantile(.75):6.1f}")
print("   If R and L sit on opposite sides of 0 with little overlap, the scanner")
print("   coordinate alone tells the side, and it exists for every study, test included.")

tst = frame[frame["split"] == "test"]
if len(tst):
    print("\nPUBLIC TEST STUDIES")
    print(tst[[ID, "current", "header"] + (["x"] if "x" in tst else [])].to_string(index=False))

print("""
Paste all of this back. What each outcome would mean:
  A finds a field for the unknown studies     -> read it in the pipeline; cheap fix
  B separates R and L cleanly                 -> use the coordinate; works for test too
  neither                                     -> teach a small model to tell the side
                                                 from the anatomy (the fibula is always
                                                 on the outer side), using the report
                                                 sides from C as its answer key
""")
