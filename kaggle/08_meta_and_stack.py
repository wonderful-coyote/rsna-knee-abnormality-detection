# =============================================================================
# 08 META AND STACK  -  diagnostic, one self-contained script
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  CPU,  Internet off,
#   + Add Input -> the competition
#   + Add Input -> Your Work -> labels_llm                  (the labels T6 trained on)
#   + Add Input -> Your Work -> knee-model-t6-fold0         (dataset: T6 fold 0's output)
#   + Add Input -> Your Work -> the T6 folds 1-4 dataset    (its oof_fold1..4.csv)
#   Attach T6 ONLY: another run's oof_fold0.csv would make fold 0 ambiguous, and
#   the script stops rather than guess.
# Runtime: a few minutes, most of it reading one DICOM header per study.
#
# WHY THIS EXISTS: two free ideas, tested before any GPU is spent on them
#
# 1. PATIENT FACTS IN THE HEADERS. Each DICOM keeps 86 allowlisted metadata
#    tags (the competition's data page). If age and sex are among them, age is
#    a strong prior for osteoarthritis, and our weakest findings are PF OA and
#    Lateral OA. Part 1 lists which tags survive and how often, and Part 2
#    scores age ALONE as a predictor of each finding.
#
# 2. A SECOND STAGE ACROSS THE TWELVE FINDINGS ("stacking"). T6 predicts each
#    finding with its own head. Findings travel together (effusion with
#    synovitis, OA across compartments, ACL tears with contusions), so a small
#    model that sees all twelve predictions at once may rank each one better.
#    Part 3 fits one logistic regression per finding on T6's held-out
#    predictions: for fold k it learns from the other four folds' rows and
#    predicts fold k's, so every study is scored by a stacker that never saw
#    its label.
#
# THE RULE, set before running it: a stacker variant goes into the submission
# only if (a) on all 4,349 held-out studies its macro derived AUC beats T6's by
# at least MIN_GAIN with the bootstrap's 95% interval above zero, and (b) on
# the 58 it does not score below T6. (a) is the steady yardstick; (b) guards
# against learning the REPORTS' habits instead of the experts' judgement,
# because the stacker learns from report labels.
#
# It prints counts, tag names and scores only; no labels or predictions are
# shown. meta.csv (per-study age, sex, field strength) is saved to the
# notebook's output for later use; it never leaves Kaggle.
# =============================================================================
SCRIPT_VERSION = "08_meta_and_stack.py  v2  (2026-09-30)"
# v2: also reads PatientID and checks whether one patient has several studies,
# and whether any of the 58 share a patient with the report-labelled studies
# (which would flatter every REAL AUC so far) or folds share patients (which
# would flatter every derived AUC). v1 found age stripped from every header.

LABELS_FILE = "labels_llm.csv"
BOOTSTRAP = 1000       # redraws of the studies
MIN_GAIN = 0.005       # the rule: derived gain needed on the 4,349
READ_LIMIT = None      # read headers of only this many studies (None: all)
C = 0.1                # strength of the stacker's pull towards simple answers (smaller = simpler)
OWN_BOOST = 5.0        # each finding's OWN prediction is scaled up by this before fitting, so the
                       # penalty barely touches it: trust your own head, borrow from the others only
                       # when the data insists (v1's synthetic run lost 0.01-0.03 on every finding
                       # whose own head was already right, without this)
SEED = 0

import os
import re
import time
import warnings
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
# Header fields worth a look. Anything else that survives is listed by name.
WANTED = ["PatientAge", "PatientSex", "PatientSize", "PatientWeight", "MagneticFieldStrength",
          "Manufacturer", "ManufacturerModelName", "BodyPartExamined", "Laterality"]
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
    positives = truth == 1
    n1, n0 = int(positives.sum()), int((~positives).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = ((ends - counts + ends + 1) / 2.0)[inverse]
    return (ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(truth, scores, rows=None):
    values = []
    for j in range(truth.shape[1]):
        t, s = truth[:, j], scores[:, j]
        if rows is not None:
            t, s = t[rows], s[rows]
        keep = ~np.isnan(t)
        values.append(auc(t[keep], s[keep]))
    values = np.array(values, float)
    return (float(np.nanmean(values)) if np.isfinite(values).any() else np.nan), values


def by_group(truth, scores, groups, rows=None):
    """Macro AUC within each group (fold), averaged over the groups.

    Each fold is scored by its OWN stacker, whose outputs have their own offset
    and scale. Pooling five folds into one ranking mixes those scales and costs
    AUC that the real submission (one stacker) would never lose: on synthetic
    data a stacker given nothing but a finding's own prediction lost 0.004
    pooled and nothing per fold. So the comparison is made fold by fold.
    """
    rows = np.arange(len(truth)) if rows is None else rows
    values = [macro_auc(truth[rows[groups[rows] == g]], scores[rows[groups[rows] == g]])[0]
              for g in np.unique(groups)]
    return float(np.nanmean(values))


def paired(truth, new, old, n_boot, rng, groups=None):
    """new minus old macro AUC, with a paired bootstrap 95% interval (one-class redraws dropped).

    With groups, studies are redrawn within each group and scored group by group.
    """
    groups = np.zeros(len(truth), int) if groups is None else np.asarray(groups)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    gain = by_group(truth, new, groups) - by_group(truth, old, groups)
    draws = []
    for _ in range(n_boot):
        rows = np.concatenate([rng.choice(m, len(m)) for m in members])
        draws.append(by_group(truth, new, groups, rows) - by_group(truth, old, groups, rows))
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return gain, float(low), float(high)


def parse_age(value):
    """DICOM age strings: '045Y', '006M', '010W', '003D' -> years; anything else -> NaN."""
    match = re.fullmatch(r"\s*(\d{1,3})\s*([YMWD])\s*", str(value or "").upper())
    if not match:
        return np.nan
    number, unit = int(match.group(1)), match.group(2)
    return number / {"Y": 1, "M": 12, "W": 52.18, "D": 365.25}[unit]


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def read_headers(comp, studies, series, limit=None):
    """One header per study (its first listed series, first file): every tag name, plus WANTED values."""
    import pydicom

    first = series.drop_duplicates(ID).set_index(ID)["SeriesInstanceUID"]
    rows, tag_counts, failed = [], {}, 0
    started = time.time()
    for n, study in enumerate(studies[:limit] if limit else studies):
        folder = comp / "train_series" / study / str(first.get(study, ""))
        try:
            name = min(e.name for e in os.scandir(folder) if e.name.endswith(".dcm"))
            ds = pydicom.dcmread(folder / name, stop_before_pixels=True)
        except Exception:            # a missing folder or an unreadable file: counted, not fatal
            failed += 1
            rows.append({ID: study})
            continue
        for keyword in (element.keyword for element in ds if element.keyword):
            tag_counts[keyword] = tag_counts.get(keyword, 0) + 1
        values = {key: getattr(ds, key, None) for key in WANTED}
        rows.append({ID: study,
                     "patient_id": str(getattr(ds, "PatientID", "") or "").strip(),
                     "age": parse_age(values["PatientAge"]),
                     "sex": str(values["PatientSex"] or "").strip().upper()[:1],
                     "height_m": to_float(values["PatientSize"]),
                     "weight_kg": to_float(values["PatientWeight"]),
                     "field_t": to_float(values["MagneticFieldStrength"]),
                     "manufacturer": str(values["Manufacturer"] or "").strip().upper()[:20]})
        if n and n % 1000 == 0:
            print(f"  {n} headers read ({time.time() - started:.0f} s)")
    return pd.DataFrame(rows), tag_counts, failed


def patient_links(meta, gold_ids):
    """How studies group by PatientID. Counts only: no ID is printed.

    Returns printable lines and the study -> patient map for the fold check.
    A PatientID that equals the StudyInstanceUID, or is blank, links nothing.
    """
    ids = meta.set_index(ID)["patient_id"].fillna("").astype(str)
    usable = ids[(ids != "") & (ids != ids.index.to_series())]
    lines = [f"PatientID usable in {len(usable)} of {len(ids)} studies"]
    if usable.empty:
        return {"lines": lines + ["nothing to link"], "patient": usable}
    sizes = usable.value_counts()
    shared = sizes[sizes > 1]
    lines.append(f"{usable.nunique()} distinct patients; {len(shared)} have 2+ studies"
                 f" ({int(shared.sum())} studies); largest group {int(sizes.max())}")
    gold = usable[usable.index.isin(gold_ids)]
    others = set(usable[~usable.index.isin(gold_ids)])
    linked = int(gold.isin(others).sum())
    lines.append(f"of the 58 expert-labelled studies, {linked} share a patient with a report-labelled study"
                 + ("   <- every REAL AUC so far may be flattered" if linked else ""))
    return {"lines": lines, "patient": usable}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def meta_features(frame, reference):
    """Age (with a 'missing' flag), sex, field strength: filled so every row has numbers.

    Gaps are filled with the mean over ALL studies (reference), so the 58 and the
    held-out studies are filled with the same number.
    """
    out = pd.DataFrame(index=frame.index)
    for column in ("age", "field_t"):
        values = frame[column].astype(float)
        fill = reference[column].astype(float).mean()
        out[column] = values.fillna(fill if fill == fill else 0.0)
        out[f"{column}_missing"] = values.isna().astype(float)
    out["sex_f"] = (frame["sex"] == "F").astype(float)
    out["sex_m"] = (frame["sex"] == "M").astype(float)
    return out


def boost_column(j, factor):
    """A step that multiplies column j by factor (after standardising): see OWN_BOOST."""
    from sklearn.preprocessing import FunctionTransformer

    def scale(x):
        x = np.array(x, float, copy=True)
        x[:, j] *= factor
        return x
    return FunctionTransformer(scale)


def fit_stacker(features, truth):
    """One logistic regression per finding; rows without a derived label are skipped.

    Columns 0-11 are the twelve findings' own predictions in LABELS order, so
    finding j's own prediction is column j.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = []
    for j in range(truth.shape[1]):
        keep = ~np.isnan(truth[:, j])
        y = truth[keep, j]
        if len(np.unique(y)) < 2:
            models.append(None)
            continue
        model = make_pipeline(StandardScaler(), boost_column(j, OWN_BOOST),
                              LogisticRegression(C=C, max_iter=2000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(features[keep], y)
        models.append(model)
    return models


def apply_stacker(models, features, fallback):
    out = fallback.copy()
    for j, model in enumerate(models):
        if model is not None:
            out[:, j] = model.predict_proba(features)[:, 1]
    return out


def cross_fitted(features, truth, folds, fallback):
    """Stacked predictions where each fold is scored by a stacker fitted on the OTHER folds only."""
    out = fallback.copy()
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        models = fit_stacker(features[train], truth[train])
        out[test] = apply_stacker(models, features[test], fallback[test])
    return out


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

# -----------------------------------------------------------------------------
# PART 1: which header tags survive, and how often
# -----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n  PART 1: DICOM HEADER TAGS (one file per study)\n" + "=" * 78)
meta, tag_counts, failed = read_headers(COMP, list(train[ID]), series, READ_LIMIT)
read = len(meta) - failed
print(f"  {read} headers read, {failed} unreadable")
print(f"  {len(tag_counts)} distinct tags seen. Present in at least half the studies:")
common = sorted(k for k, v in tag_counts.items() if v >= read / 2)
for start in range(0, len(common), 5):
    print("    " + ", ".join(common[start:start + 5]))
print("\n  the tags that could carry patient facts:")
for key in WANTED:
    print(f"    {key:24} in {tag_counts.get(key, 0) / max(read, 1):6.1%} of studies")
for column in ("patient_id", "age", "sex", "height_m", "weight_kg", "field_t", "manufacturer"):
    if column not in meta:
        meta[column] = np.nan if column not in ("sex", "patient_id") else ""
meta["sex"] = meta["sex"].fillna("")
meta["patient_id"] = meta["patient_id"].fillna("").astype(str)
coverage = {"age": float(meta["age"].notna().mean()), "sex": float(meta["sex"].isin(["F", "M"]).mean()),
            "field_t": float(meta["field_t"].notna().mean())}
print(f"\n  usable values: age {coverage['age']:.1%}, sex {coverage['sex']:.1%},"
      f" field strength {coverage['field_t']:.1%}")
if coverage["age"] > 0:
    ages = meta["age"].dropna()
    print(f"  age: median {ages.median():.0f}, 10th-90th percentile {ages.quantile(0.1):.0f}-"
          f"{ages.quantile(0.9):.0f} years")
if "field_t" in meta and meta["field_t"].notna().any():
    print("  field strength (tesla):", {f"{k:g}": int(v) for k, v in
                                        meta["field_t"].round(1).value_counts().head(5).items()})
meta.to_csv(WORKING / "meta.csv", index=False)
print("  saved meta.csv")

# -----------------------------------------------------------------------------
# PART 1b: does one patient appear in several studies?
# -----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n  PART 1b: PATIENTS WITH MORE THAN ONE STUDY\n" + "=" * 78)
linkage = patient_links(meta, set(train.loc[train[LABELS].notna().any(axis=1), ID]))
for line in linkage["lines"]:
    print("  " + line)

# -----------------------------------------------------------------------------
# PART 2: does age alone predict the findings?
# -----------------------------------------------------------------------------
meta = meta.set_index(ID)
derived_all = pd.DataFrame({label: reports[f"{label}__basis"].fillna("no_text").map(HARD)
                            for label in LABELS}, index=reports.index)
if coverage["age"] >= 0.5:
    print("\n" + "=" * 78 + "\n  PART 2: AGE ALONE AS A PREDICTOR (0.5 = no information)\n" + "=" * 78)
    print(f"  {'finding':17} {'derived (reports)':>18} {'REAL (the 58)':>15}")
    report_ids = [i for i in derived_all.index if i not in gold.index and i in meta.index]
    for label in LABELS:
        d_truth = derived_all.loc[report_ids, label].to_numpy(float)
        d_age = meta.loc[report_ids, "age"].to_numpy(float)
        keep = ~np.isnan(d_truth) & ~np.isnan(d_age)
        g_age = meta.reindex(gold.index)["age"].to_numpy(float)
        g_truth = gold[label].to_numpy(float)
        g_keep = ~np.isnan(g_truth) & ~np.isnan(g_age)
        print(f"  {label:17} {auc(d_truth[keep], d_age[keep]):>18.3f}"
              f" {auc(g_truth[g_keep], g_age[g_keep]):>15.3f}")
    print("  (below 0.5: the finding is commoner in YOUNGER patients, e.g. ACL tears)")
else:
    print("\n  PART 2 skipped: age is in fewer than half the headers.")

# -----------------------------------------------------------------------------
# PART 3: the stacker, on T6's held-out predictions
# -----------------------------------------------------------------------------
print("\n" + "=" * 78 + "\n  PART 3: A SECOND STAGE ACROSS THE TWELVE FINDINGS\n" + "=" * 78)
oof_paths = {}
for path in find_all(r"oof_fold(\d+)\.csv"):
    fold = int(re.fullmatch(r"oof_fold(\d+)\.csv", path.name).group(1))
    oof_paths.setdefault(fold, []).append(path)
twice = {fold: [str(p.parent.relative_to(INPUT_ROOT)) for p in paths]
         for fold, paths in oof_paths.items() if len(paths) > 1}
if twice:
    raise ValueError(f"More than one run's predictions for the same fold: {twice}. Attach only T6's.")
if len(oof_paths) < 2:
    raise FileNotFoundError("Attach T6's datasets (fold 0 and folds 1-4): need oof_fold<k>.csv"
                            f" for at least two folds (found folds {sorted(oof_paths)}).")
oof = pd.concat([pd.read_csv(paths[0], dtype={ID: str}).assign(fold=fold)
                 for fold, paths in sorted(oof_paths.items())]).set_index(ID)
real_paths = [paths[0].parent / f"real_fold{fold}.csv" for fold, paths in sorted(oof_paths.items())]
real = [pd.read_csv(p, dtype={ID: str}).set_index(ID).reindex(gold.index)[LABELS].to_numpy(float)
        for p in real_paths if p.exists()]
patient = linkage["patient"].reindex(oof.index).dropna()
folds_of = oof.loc[patient.index, "fold"]
crossing = [pid for pid, group in folds_of.groupby(patient.to_numpy()) if group.nunique() > 1]
print(f"  patients whose studies sit in DIFFERENT folds: {len(crossing)}"
      + ("   <- derived AUC is flattered for those studies" if len(crossing) else ""))
print(f"  T6 held-out predictions: {len(oof)} studies in folds {sorted(oof_paths)};"
      f" predictions on the 58 from {len(real)} fold model(s), averaged as the submission does")

truth = derived_all.reindex(oof.index).to_numpy(float)
base = oof[LABELS].to_numpy(float)
folds = oof["fold"].to_numpy()
variants = {"cross-finding": logit(base)}
if coverage["age"] >= 0.5 or coverage["sex"] >= 0.5:
    variants["cross-finding + patient facts"] = np.hstack(
        [logit(base), meta_features(meta.reindex(oof.index), meta).to_numpy(float)])
real_base = np.mean(real, axis=0) if real else None
real_meta = meta_features(meta.reindex(gold.index), meta).to_numpy(float) if real else None

verdicts = {}
for name, features in variants.items():
    stacked = cross_fitted(features, truth, folds, base)
    gain, low, high = paired(truth, stacked, base, BOOTSTRAP, rng, folds)
    per_fold = [(macro_auc(truth[folds == g], base[folds == g])[1],
                 macro_auc(truth[folds == g], stacked[folds == g])[1]) for g in np.unique(folds)]
    base_per = np.nanmean([b for b, _ in per_fold], axis=0)
    new_per = np.nanmean([s for _, s in per_fold], axis=0)
    print(f"\n  {name}")
    print(f"    derived, {len(truth)} held-out studies, fold by fold: T6 {by_group(truth, base, folds):.4f}"
          f"  stacked {by_group(truth, stacked, folds):.4f}"
          f"   gain {gain:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]")
    real_gain = np.nan
    if real_base is not None:
        models = fit_stacker(features, truth)
        real_features = logit(real_base)
        if features.shape[1] > len(LABELS):
            real_features = np.hstack([real_features, real_meta])
        real_stacked = apply_stacker(models, real_features, real_base)
        gold_truth = gold.to_numpy(float)
        real_gain, r_low, r_high = paired(gold_truth, real_stacked, real_base, BOOTSTRAP, rng)
        print(f"    REAL, the 58: T6 {macro_auc(gold_truth, real_base)[0]:.4f}"
              f"  stacked {macro_auc(gold_truth, real_stacked)[0]:.4f}   gain {real_gain:+.4f}"
              f"   95% interval [{r_low:+.4f}, {r_high:+.4f}]")
    print("    per finding (derived):  " + "  ".join(f"{label[:8]} {n - b:+.3f}"
                                                    for label, n, b in zip(LABELS, new_per, base_per)))
    passed = gain >= MIN_GAIN and low > 0 and not (real_gain < 0)
    verdicts[name] = passed
    print(f"    VERDICT: {'PASS' if passed else 'FAIL'}  (rule: derived gain >= {MIN_GAIN} with the interval"
          " above zero, and no loss on the 58)")

print("\n" + "-" * 78)
if any(verdicts.values()):
    print("Stacking earned its place: " + ", ".join(k for k, v in verdicts.items() if v)
          + ". It will be built into the submission.")
else:
    print("No stacker variant met the rule: the submission stays as it is.")
print("\nPaste the whole output back.")
