# =============================================================================
# 09 COHORT AND ERRORS  -  for the paper (CLAIM items 36, 38, 39 and 30)
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  Accelerator None (CPU),  Internet off,
#   + Add Input -> the competition
#   + Add Input -> Your Work -> labels_llm                 (v6: the labels T9 trained on)
#   + Add Input -> Your Work -> knee-model-t9-fold0        (T9 fold 0: oof_fold0 + real_fold0)
#   + Add Input -> Your Work -> knee-model-t9-folds1-4     (T9 folds 1-4)
#   Optional: + Add Input -> Your Work -> 08_meta_and_stack (its meta.csv; saves reading headers)
#   Attach ONE run's datasets only: two oof_fold0.csv files would make fold 0
#   ambiguous, and the script stops rather than guess.
# Runtime: a few minutes (most of it one DICOM header per study, skipped if
# 08's meta.csv is attached). Uses no GPU quota.
#
# WHAT IT ANSWERS (each one a gap the CLAIM 2024 checklist found)
#
# PART 1 (item 36) Who is in each partition? For each of T9's five folds and
#        the 58 expert-labelled studies: sex, field strength, scanner vendor,
#        and how often each finding is labelled positive.
# PART 2 (item 38) Per-finding AUC on the 58 for the submitted model (T9's
#        five folds averaged), each with a bootstrap 95% interval.
# PART 3 (item 39) Where does the model fail on the 58? Threshold-free: an
#        expert-positive case counts as MISSED when the model scores it below
#        the median expert-negative case for that finding; a negative counts as
#        a FALSE ALARM when it scores above the median positive. Misses are then
#        broken down by what the REPORT said about that finding (present,
#        uncertain, absent, not mentioned): is the model failing exactly where
#        the reports it learned from were silent or wrong?
# PART 4 (items 30 and 37) Subgroups on the 4,349 held-out studies: macro AUC
#        against the report labels by sex, field strength and vendor, scored
#        fold by fold, with bootstrap 95% intervals. T9 was taught by T6, so its
#        held-out AUC is flattered; compare subgroups with each other, not with
#        other models.
#
# It prints and saves AGGREGATES ONLY: counts, percentages and AUCs. No study
# ID, report text, label row or prediction is printed or saved.
# =============================================================================
SCRIPT_VERSION = "09_cohort_and_errors.py  v1  (2026-10-15)"

LABELS_FILE = "labels_llm.csv"
BOOTSTRAP = 2000        # redraws of the 58 for per-finding intervals
SUBGROUP_BOOTSTRAP = 500
MIN_SUBGROUP = 100      # subgroups smaller than this (held-out studies) are not scored
TOP_VENDORS = 4         # vendors listed by name; the rest are grouped as "other"
READ_LIMIT = None       # read headers of only this many studies (None: all)
SEED = 0

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
ID = "StudyInstanceUID"
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
# How training turned a report's wording into a validation label (train_windows' HARD).
HARD = {"asserted": 1.0, "hedged": 1.0, "implied_by_effusion": 1.0,
        "denied": 0.0, "suppressed": 0.0, "absent": 0.0, "mentioned_only": 0.0}
# What the report said, in plain words (labels_llm writes "absent" for NOT MENTIONED
# and "denied" for an explicit no).
REPORT_SAID = {"asserted": "present", "hedged": "uncertain", "implied_by_effusion": "uncertain",
               "denied": "absent", "suppressed": "absent", "absent": "not mentioned",
               "mentioned_only": "not mentioned", "no_text": "no usable text"}
print(SCRIPT_VERSION)


def find_all(pattern, max_depth=6):
    """Every file whose name matches, shallowest first, never into the DICOM folders."""
    regex = re.compile(pattern)
    hits, level = [], [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            hits += [Path(e.path) for e in entries if regex.fullmatch(e.name) and e.is_file()]
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    return hits


def auc(truth, score):
    """Area under the ROC curve from ranks (ties share their average rank); NaN if one class."""
    truth, score = np.asarray(truth, float), np.asarray(score, float)
    positives = truth == 1
    n1, n0 = int(positives.sum()), int((~positives).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends - counts + ends + 1) / 2.0)[inverse]
    return (ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(truth, scores, rows=None):
    """Mean AUC over the findings that have both classes; per-finding values too."""
    values = []
    for j in range(truth.shape[1]):
        t, s = truth[:, j], scores[:, j]
        if rows is not None:
            t, s = t[rows], s[rows]
        keep = ~np.isnan(t)
        values.append(auc(t[keep], s[keep]))
    values = np.array(values, float)
    return (float(np.nanmean(values)) if np.isfinite(values).any() else np.nan), values


def by_fold(truth, scores, folds, rows):
    """Macro AUC within each fold, averaged: each fold was scored by its own model."""
    values = [macro_auc(truth[rows[folds[rows] == f]], scores[rows[folds[rows] == f]])[0]
              for f in np.unique(folds[rows])]
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else np.nan


def interval(draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    if len(draws) < 10:
        return np.nan, np.nan
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def read_headers(comp, studies, series, limit=None):
    """Sex, field strength and vendor from one header per study (first listed series, first file)."""
    import pydicom

    first = series.drop_duplicates(ID).set_index(ID)["SeriesInstanceUID"]
    rows, failed, started = [], 0, time.time()
    for n, study in enumerate(studies[:limit] if limit else studies):
        folder = comp / "train_series" / study / str(first.get(study, ""))
        try:
            name = min(e.name for e in os.scandir(folder) if e.name.endswith(".dcm"))
            ds = pydicom.dcmread(folder / name, stop_before_pixels=True)
        except Exception:            # a missing folder or an unreadable file: counted, not fatal
            failed += 1
            rows.append({ID: study})
            continue
        rows.append({ID: study,
                     "sex": str(getattr(ds, "PatientSex", "") or "").strip().upper()[:1],
                     "field_t": to_float(getattr(ds, "MagneticFieldStrength", None)),
                     "manufacturer": str(getattr(ds, "Manufacturer", "") or "").strip().upper()[:20]})
        if n and n % 1000 == 0:
            print(f"  {n} headers read ({time.time() - started:.0f} s)")
    return pd.DataFrame(rows), failed


def sex_group(value):
    return {"F": "female", "M": "male"}.get(str(value or "").strip().upper()[:1], "unknown")


def field_group(value):
    if value != value:
        return "missing"
    if abs(value - 1.5) < 0.05:
        return "1.5 T"
    if abs(value - 3.0) < 0.05:
        return "3 T"
    return "other"


def vendor_groups(values, top):
    """Each study's vendor name, keeping the `top` most common and grouping the rest."""
    clean = pd.Series(values).fillna("").astype(str).str.strip().str.upper()
    clean = clean.where(clean != "", "missing")
    named = [v for v in clean[clean != "missing"].value_counts().index[:top]]
    return clean.where(clean.isin(named + ["missing"]), "other")


def one_run(found, kind):
    """{fold: [paths]} -> one path per fold, or a clear error."""
    twice = {fold: [str(p) for p in paths] for fold, paths in found.items() if len(paths) > 1}
    if twice:
        raise ValueError(f"More than one {kind}_fold<k>.csv for the same fold: {twice}."
                         " Attach one run's datasets only (T9's).")
    if not found:
        raise FileNotFoundError(f"No {kind}_fold<k>.csv found. Attach T9's datasets"
                                " (knee-model-t9-fold0 and knee-model-t9-folds1-4).")
    return {fold: paths[0] for fold, paths in sorted(found.items())}


def pct(n, d):
    return f"{n} ({100.0 * n / d:.0f}%)" if d else "0"


def missed_and_false_alarms(truth, score):
    """Threshold-free errors for one finding on the 58.

    missed: a positive scored below the median negative.
    false alarm: a negative scored above the median positive.
    Returns boolean masks over the cases (all False where the class is absent).
    """
    truth, score = np.asarray(truth, float), np.asarray(score, float)
    pos, neg = truth == 1, truth == 0
    missed, alarm = np.zeros(len(truth), bool), np.zeros(len(truth), bool)
    if pos.any() and neg.any():
        missed = pos & (score < np.median(score[neg]))
        alarm = neg & (score > np.median(score[pos]))
    return missed, alarm


# -----------------------------------------------------------------------------
# INPUTS
# -----------------------------------------------------------------------------
comp_hits = find_all(r"train_series\.csv")
labels_hits = find_all(re.escape(LABELS_FILE))
if not comp_hits or not labels_hits:
    raise FileNotFoundError("Attach the competition and " + LABELS_FILE)
COMP = comp_hits[0].parent
train = pd.read_csv(COMP / "train.csv", dtype={ID: str})
series = pd.read_csv(COMP / "train_series.csv", dtype={ID: str, "SeriesInstanceUID": str})
reports = pd.read_csv(labels_hits[0], dtype={ID: str}).set_index(ID)
gold = train[train[LABELS].notna().any(axis=1)].set_index(ID)[LABELS].astype(float)
rng = np.random.default_rng(SEED)

oof_found, real_found = {}, {}
for path in find_all(r"oof_fold(\d+)\.csv"):
    oof_found.setdefault(int(re.fullmatch(r"oof_fold(\d+)\.csv", path.name).group(1)), []).append(path)
for path in find_all(r"real_fold(\d+)\.csv"):
    real_found.setdefault(int(re.fullmatch(r"real_fold(\d+)\.csv", path.name).group(1)), []).append(path)
oof_paths, real_paths = one_run(oof_found, "oof"), one_run(real_found, "real")
print(f"predictions: folds {sorted(oof_paths)} held out, folds {sorted(real_paths)} on the 58,"
      f" from {', '.join(sorted({p.parent.name for p in oof_paths.values()}))}")

oof = pd.concat([pd.read_csv(p, dtype={ID: str}).assign(fold=f) for f, p in oof_paths.items()])
if oof[ID].duplicated().any():
    raise ValueError("A study appears in two folds' held-out predictions: these are not one run's folds.")
oof = oof.set_index(ID)
real = [pd.read_csv(p, dtype={ID: str}).set_index(ID)[LABELS] for p in real_paths.values()]
real_mean = sum(r.reindex(gold.index) for r in real) / len(real)       # the submission: folds averaged

meta_hits = find_all(r"meta\.csv")
if meta_hits:
    meta = pd.read_csv(meta_hits[0], dtype={ID: str})
    print(f"header facts: from {meta_hits[0].parent.name}/meta.csv ({len(meta)} studies)")
else:
    print("header facts: reading one DICOM header per study (attach 08's output to skip this)")
    meta, failed = read_headers(COMP, list(train[ID]), series, READ_LIMIT)
    print(f"  {len(meta) - failed} headers read, {failed} unreadable")
meta = meta.drop_duplicates(ID).set_index(ID).reindex(train[ID])
facts = pd.DataFrame(index=meta.index)
facts["sex"] = meta.get("sex", pd.Series(index=meta.index, dtype=object)).map(sex_group)
facts["field"] = meta.get("field_t", pd.Series(index=meta.index, dtype=float)).astype(float).map(field_group)
facts["vendor"] = vendor_groups(meta.get("manufacturer", pd.Series(index=meta.index, dtype=object)).values,
                                TOP_VENDORS).values


def report_basis(index, label):
    column = f"{label}__basis"
    if column not in reports:
        return pd.Series("no_text", index=index)
    return reports[column].reindex(index).fillna("no_text").astype(str)


def report_truth(index):
    out = np.full((len(index), len(LABELS)), np.nan)
    for j, label in enumerate(LABELS):
        out[:, j] = report_basis(index, label).map(HARD).to_numpy(float)
    return out


saved = {}

# -----------------------------------------------------------------------------
# PART 1: who is in each partition (CLAIM item 36)
# -----------------------------------------------------------------------------
print("\n" + "=" * 96 + "\n  PART 1: CHARACTERISTICS OF EACH PARTITION (CLAIM item 36)\n" + "=" * 96)
partitions = {f"fold {f}": oof.index[oof["fold"] == f] for f in sorted(oof_paths)}
partitions["58 expert"] = gold.index
partitions["all held-out"] = oof.index
names = list(partitions)
rows = []


def add_row(group, value, counts):
    rows.append({"characteristic": group, "value": value, **counts})


sizes = {name: len(ids) for name, ids in partitions.items()}
add_row("studies", "n", {name: str(sizes[name]) for name in names})
for column, title in (("sex", "sex"), ("field", "field strength"), ("vendor", "vendor")):
    levels = list(facts[column].value_counts().index)
    for level in levels:
        add_row(title, level, {name: pct(int((facts.loc[ids, column] == level).sum()), sizes[name])
                               for name, ids in partitions.items()})
for label in LABELS:
    counts = {}
    for name, ids in partitions.items():
        hard = report_basis(ids, label).map(HARD)
        counts[name] = pct(int((hard == 1).sum()), int(hard.notna().sum()))
    add_row("report says positive", label, counts)
for label in LABELS:
    add_row("expert positive", label,
            {name: (pct(int((gold[label] == 1).sum()), int(gold[label].notna().sum()))
                    if name == "58 expert" else "") for name in names})
table = pd.DataFrame(rows)
with pd.option_context("display.max_rows", 200, "display.width", 200, "display.max_colwidth", 30):
    print(table.to_string(index=False))
print("  report says positive = present or uncertain, among studies whose report gave usable text")
saved["cohort_table.csv"] = table

# -----------------------------------------------------------------------------
# PART 2: per-finding AUC on the 58, with 95% intervals (CLAIM item 38)
# -----------------------------------------------------------------------------
print("\n" + "=" * 96 + "\n  PART 2: THE SUBMITTED MODEL ON THE 58 (five folds averaged), 95% BOOTSTRAP INTERVALS\n"
      + "=" * 96)
g_truth, g_score = gold[LABELS].to_numpy(float), real_mean[LABELS].to_numpy(float)
point_macro, point = macro_auc(g_truth, g_score)
draws = []
for _ in range(BOOTSTRAP):
    rows_ = rng.choice(len(g_truth), len(g_truth))
    draws.append(macro_auc(g_truth, g_score, rows_))
macro_low, macro_high = interval([d[0] for d in draws])
per = np.array([d[1] for d in draws])
part2 = []
print(f"  {'finding':17} {'pos':>4} {'neg':>4}  {'AUC':>6}  95% interval")
for j, label in enumerate(LABELS):
    low, high = interval(per[:, j])
    n_pos, n_neg = int((g_truth[:, j] == 1).sum()), int((g_truth[:, j] == 0).sum())
    print(f"  {label:17} {n_pos:4d} {n_neg:4d}  {point[j]:6.3f}  [{low:.3f}, {high:.3f}]")
    part2.append({"finding": label, "positives": n_pos, "negatives": n_neg, "auc": point[j],
                  "ci_low": low, "ci_high": high})
print(f"  {'MACRO':17} {'':4} {'':4}  {point_macro:6.3f}  [{macro_low:.3f}, {macro_high:.3f}]")
part2.append({"finding": "macro", "positives": "", "negatives": "", "auc": point_macro,
              "ci_low": macro_low, "ci_high": macro_high})
order = np.argsort(point)
print(f"  weakest: {', '.join(LABELS[j] + f' {point[j]:.3f}' for j in order[:3])}")
saved["per_finding_auc_58.csv"] = pd.DataFrame(part2)

# -----------------------------------------------------------------------------
# PART 3: failure analysis on the 58 (CLAIM item 39)
# -----------------------------------------------------------------------------
print("\n" + "=" * 96 + "\n  PART 3: WHERE THE MODEL FAILS ON THE 58 (threshold-free; counts, never cases)\n" + "=" * 96)
print("  missed = an expert-positive scored below the median expert-negative for that finding")
print("  false alarm = an expert-negative scored above the median expert-positive")
said_levels = ["present", "uncertain", "absent", "not mentioned", "no usable text"]
missed_by_said = {s: [0, 0] for s in said_levels}          # [missed, positives]
alarm_by_said = {s: [0, 0] for s in said_levels}           # [false alarms, negatives]
by_group_counts = {(c, v): [0, 0] for c in ("sex", "field") for v in facts[c].unique()}
part3 = []
print(f"  {'finding':17} {'missed':>12} {'false alarms':>14}")
for j, label in enumerate(LABELS):
    truth, score = g_truth[:, j], g_score[:, j]
    missed, alarm = missed_and_false_alarms(truth, score)
    n_pos, n_neg = int((truth == 1).sum()), int((truth == 0).sum())
    print(f"  {label:17} {f'{int(missed.sum())} of {n_pos}':>12} {f'{int(alarm.sum())} of {n_neg}':>14}")
    part3.append({"finding": label, "missed": int(missed.sum()), "positives": n_pos,
                  "false_alarms": int(alarm.sum()), "negatives": n_neg})
    said = report_basis(gold.index, label).map(REPORT_SAID).fillna("no usable text").to_numpy()
    for s in said_levels:
        here = said == s
        missed_by_said[s][0] += int((missed & here).sum())
        missed_by_said[s][1] += int(((truth == 1) & here).sum())
        alarm_by_said[s][0] += int((alarm & here).sum())
        alarm_by_said[s][1] += int(((truth == 0) & here).sum())
    for c in ("sex", "field"):
        values = facts.loc[gold.index, c].to_numpy()
        for v in np.unique(values):
            here = values == v
            by_group_counts[(c, v)][0] += int((missed & here).sum())
            by_group_counts[(c, v)][1] += int(((truth == 1) & here).sum())
total_missed = sum(r["missed"] for r in part3)
total_pos = sum(r["positives"] for r in part3)
print(f"  {'ALL FINDINGS':17} {f'{total_missed} of {total_pos}':>12}")

print("\n  Misses by what the REPORT said about that finding (all findings pooled):")
print(f"    {'report said':16} {'expert positives':>17} {'missed':>8} {'miss rate':>10}")
for s in said_levels:
    m, n = missed_by_said[s]
    if n:
        print(f"    {s:16} {n:17d} {m:8d} {m / n:10.0%}")
print("  False alarms by what the report said (expert-negatives):")
for s in said_levels:
    m, n = alarm_by_said[s]
    if n:
        print(f"    {s:16} {n:17d} {m:8d} {m / n:10.0%}")
print("\n  Misses by sex and field strength (positives pooled over findings; small numbers):")
for (c, v), (m, n) in sorted(by_group_counts.items()):
    if n:
        print(f"    {c:6} {v:10} {n:5d} positives, {m:4d} missed ({m / n:.0%})")
saved["failures_58.csv"] = pd.DataFrame(part3)
saved["failures_58_by_report.csv"] = pd.DataFrame(
    [{"report_said": s, "expert_positives": missed_by_said[s][1], "missed": missed_by_said[s][0],
      "expert_negatives": alarm_by_said[s][1], "false_alarms": alarm_by_said[s][0]} for s in said_levels])

# -----------------------------------------------------------------------------
# PART 4: subgroups on the held-out studies (CLAIM items 30 and 37)
# -----------------------------------------------------------------------------
print("\n" + "=" * 96 + "\n  PART 4: SUBGROUPS ON THE HELD-OUT STUDIES (report labels; fold by fold; 95% intervals)\n"
      + "=" * 96)
print("  T9 was taught by T6, so these AUCs are flattered: compare the subgroups with EACH OTHER.")
h_truth = report_truth(oof.index)
h_score = oof[LABELS].to_numpy(float)
h_folds = oof["fold"].to_numpy()
everyone = np.arange(len(oof))
overall = by_fold(h_truth, h_score, h_folds, everyone)
print(f"  all {len(oof)} held-out studies: macro AUC {overall:.3f}")
part4 = [{"subgroup": "all", "value": "all", "n": len(oof), "auc": overall, "ci_low": np.nan, "ci_high": np.nan}]
for c, title in (("sex", "sex"), ("field", "field strength"), ("vendor", "vendor")):
    values = facts.loc[oof.index, c].to_numpy()
    for v in pd.Series(values).value_counts().index:
        rows_ = np.where(values == v)[0]
        if len(rows_) < MIN_SUBGROUP:
            print(f"  {title:15} {v:12} n={len(rows_):5d}  (fewer than {MIN_SUBGROUP}: not scored)")
            continue
        point_ = by_fold(h_truth, h_score, h_folds, rows_)
        draws_ = [by_fold(h_truth, h_score, h_folds, rng.choice(rows_, len(rows_)))
                  for _ in range(SUBGROUP_BOOTSTRAP)]
        low, high = interval(draws_)
        print(f"  {title:15} {v:12} n={len(rows_):5d}  macro AUC {point_:.3f} [{low:.3f}, {high:.3f}]")
        part4.append({"subgroup": title, "value": v, "n": len(rows_), "auc": point_, "ci_low": low, "ci_high": high})
saved["subgroups_heldout.csv"] = pd.DataFrame(part4)

for name, frame in saved.items():
    frame.to_csv(WORKING / name, index=False)
print("\nsaved (aggregates only): " + ", ".join(saved))
print("""
Next:
  Paste back the whole output. Parts 1-3 fill CLAIM items 36, 38 and 39 in the
  manuscript; Part 4 answers the subgroup question (items 30 and 37).
""")
