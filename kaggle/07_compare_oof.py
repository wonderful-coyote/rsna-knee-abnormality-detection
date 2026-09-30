# =============================================================================
# 07 COMPARE OOF  -  diagnostic, one self-contained script
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  CPU,  Internet off,
#   + Add Input -> the competition
#   + Add Input -> Your Work -> labels_llm                 (the labels training used)
#   + Add Input -> Your Work -> knee-model-t6-fold0        (dataset: T6 fold 0's output)
#   + Add Input -> Your Work -> knee-model-t7-fold0        (dataset: T7 fold 0's output)
# Runtime: a minute or two. It reads CSV files only: no images, no models.
#
# WHY THIS EXISTS
# T7 (18 slices per series) was not clearly better than T6 (12) on its own:
# fold 0's derived AUC 0.849 against 0.846. But a model that looks at the
# data differently can still help an AVERAGE, because its mistakes differ.
# Both runs saved their predictions for the same 870 held-out studies of fold
# 0 (oof_fold0.csv) and for the 58 (real_fold0.csv). This scores each run, and
# their average, on exactly the same studies, and asks with a PAIRED
# BOOTSTRAP whether the average's gain is bigger than chance: redraw the 870
# studies with replacement 2,000 times, recompute every score on each redraw,
# and see how often the average still wins. Paired, because both models are
# always scored on the same redrawn studies, which cancels most of the noise
# a single score has.
#
# THE RULE, set before running it: T7's other four folds are trained as
# ensemble members only if the average beats the better single run on the
# 870 by at least MIN_GAIN AND the bootstrap's 95% interval for that gain
# stays above zero. Otherwise T7 is closed.
#
# It prints scores only; no labels or predictions are shown or saved.
#
# v2: a second question, "does run B beat run A?". Set BASELINE to part of the
# baseline run's folder name, and JUDGE to the yardstick the rule names:
#   JUDGE = "derived"  when both runs learned the same labels (then the 870 are fair)
#   JUDGE = "real"     when the challenger learned different targets, e.g. a taught
#                      model (T9): its derived AUC is flattered, so only the 58 judge
# T9's rule (guide 15.7): BASELINE = "knee-model-t6-fold0", JUDGE = "real", MIN_GAIN = 0.01.
# Attach: the competition, labels_llm, knee-model-t6-fold0, and the T9 notebook.
# =============================================================================
# v3: CHALLENGER = "average" judges the AVERAGE of the baseline and the other run
# against the baseline alone: the question for a model meant to JOIN the entry,
# as B1 would join T9 (guide 15.7). B1's rule: BASELINE = "knee-model-t9-fold0",
# JUDGE = "real", CHALLENGER = "average", MIN_GAIN = 0.01.
# =============================================================================
SCRIPT_VERSION = "07_compare_oof.py  v3  (2026-09-30)"

LABELS_FILE = "labels_llm.csv"
BOOTSTRAP = 2000       # redraws of the studies
MIN_GAIN = 0.01        # the gain the rule asks for (E4, the averaging question, used 0.005)
SEED = 0
BASELINE = "knee-model-t6-fold0"   # "" = v1's question: does averaging the runs help?
JUDGE = "real"         # "real" (the 58) or "derived" (the fold's held-out studies)
CHALLENGER = "run"     # "run": the other run alone. "average": the other run averaged with the baseline

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
ID = "StudyInstanceUID"
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
# How training turned a report's wording into a validation label (train_windows' HARD).
HARD = {"asserted": 1.0, "hedged": 1.0, "implied_by_effusion": 1.0,
        "denied": 0.0, "suppressed": 0.0, "absent": 0.0, "mentioned_only": 0.0}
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
    ranks = ((ends - counts + ends + 1) / 2.0)[inverse]  # equal scores share their average rank
    return (ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(truth, scores, rows=None):
    """Mean over the findings that can be scored (both classes present), on the given rows."""
    values = []
    for j in range(truth.shape[1]):
        t, s = truth[:, j], scores[:, j]
        if rows is not None:
            t, s = t[rows], s[rows]
        keep = ~np.isnan(t)
        values.append(auc(t[keep], s[keep]))
    values = np.array(values)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan, values


def paired_gain(truth, new, old, rng):
    """new minus old macro AUC on the same studies, with a paired bootstrap 95% interval."""
    gain = macro_auc(truth, new)[0] - macro_auc(truth, old)[0]
    draws = []
    for _ in range(BOOTSTRAP):
        rows = rng.integers(0, len(truth), len(truth))
        draws.append(macro_auc(truth, new, rows)[0] - macro_auc(truth, old, rows)[0])
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]            # a redraw with nothing scoreable has no answer
    low, high = np.percentile(draws, [2.5, 97.5])
    return gain, float(low), float(high), float(np.mean(draws > 0))


def compare(title, truth, runs, rng):
    """Score each run and their average on the same studies, with a paired bootstrap."""
    names = list(runs)
    scores = {name: runs[name] for name in names}
    scores["average"] = np.mean([runs[name] for name in names], axis=0)
    base = {name: macro_auc(truth, s) for name, s in scores.items()}
    best = max(names, key=lambda name: base[name][0])
    print(f"\n{title}: {len(truth)} studies")
    for name, (value, _) in base.items():
        print(f"  {name:32} {value:.4f}" + ("   <- better single run" if name == best else ""))

    gains, second = [], []
    others = [name for name in names if name != best]
    for _ in range(BOOTSTRAP):
        rows = rng.integers(0, len(truth), len(truth))
        a = macro_auc(truth, scores[best], rows)[0]
        gains.append(macro_auc(truth, scores["average"], rows)[0] - a)
        if others:
            second.append(macro_auc(truth, scores[others[0]], rows)[0] - a)
    gains = np.array(gains)
    low, high = np.nanpercentile(gains, [2.5, 97.5])
    gain = base["average"][0] - base[best][0]
    print(f"  average minus {best}: {gain:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]"
          f"   average wins in {np.mean(gains > 0):.0%} of redraws")
    if others:
        second = np.array(second)
        lo2, hi2 = np.nanpercentile(second, [2.5, 97.5])
        print(f"  {others[0]} minus {best}: {base[others[0]][0] - base[best][0]:+.4f}"
              f"   95% interval [{lo2:+.4f}, {hi2:+.4f}]")

    # How alike the two runs' opinions are: an average only helps where they differ.
    if len(names) == 2:
        a, b = runs[names[0]], runs[names[1]]
        rank = lambda x: pd.Series(x).rank().to_numpy()
        rho = np.mean([np.corrcoef(rank(a[:, j]), rank(b[:, j]))[0, 1] for j in range(a.shape[1])])
        print(f"  how alike the two runs rank the studies (Spearman, mean over findings): {rho:.3f}")

    print("\n  per finding:      " + "".join(f"{name[:12]:>13}" for name in scores))
    for j, label in enumerate(LABELS):
        print(f"  {label:17}" + "".join("          n/a" if np.isnan(base[name][1][j])
                                        else f"{base[name][1][j]:13.3f}" for name in scores))
    return gain, low


# -----------------------------------------------------------------------------
# THE RUNS: every folder holding oof_fold<k>.csv is one run.
# -----------------------------------------------------------------------------
runs = {}
for path in find_all(r"oof_fold(\d+)\.csv"):
    fold = int(re.fullmatch(r"oof_fold(\d+)\.csv", path.name).group(1))
    # Named by the folder's path under the inputs, so two datasets whose files sit
    # in same-named sub-folders (a re-uploaded zip) still count as two runs.
    name = str(path.parent.relative_to(INPUT_ROOT))
    runs.setdefault(fold, {})[name] = path
comp = find_all(r"train_series\.csv")
labels_path = find_all(re.escape(LABELS_FILE))
if not comp or not labels_path:
    raise FileNotFoundError("Attach the competition and " + LABELS_FILE)
folds = {fold: found for fold, found in runs.items() if len(found) >= 2}
if not folds:
    raise FileNotFoundError("Need the same fold from at least two runs: attach the datasets holding"
                            f" their oof_fold<k>.csv (found: {dict((k, list(v)) for k, v in runs.items())})")

reports = pd.read_csv(labels_path[0], dtype={ID: str}).set_index(ID)
truth_real = pd.read_csv(comp[0].parent / "train.csv", dtype={ID: str}).set_index(ID)
truth_real = truth_real[truth_real[LABELS].notna().any(axis=1)][LABELS].astype(float)
rng = np.random.default_rng(SEED)

for fold, found in sorted(folds.items()):
    print("\n" + "=" * 78 + f"\n  FOLD {fold}: " + ", ".join(found) + "\n" + "=" * 78)
    frames = {name: pd.read_csv(path, dtype={ID: str}).set_index(ID) for name, path in found.items()}
    studies = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    if len(studies) < min(len(f) for f in frames.values()):
        print(f"  note: the runs share {len(studies)} held-out studies; only those are compared")
    derived = np.full((len(studies), len(LABELS)), np.nan)
    for j, label in enumerate(LABELS):
        basis = reports.reindex(studies)[f"{label}__basis"].fillna("no_text")
        derived[:, j] = basis.map(HARD).to_numpy(dtype=float)      # no_text -> NaN: not scored
    if BASELINE and JUDGE == "real":
        print("  (the derived section is shown for information only: a taught model's derived AUC is"
              " flattered, so the verdict uses the 58)")
    gain, low = compare("DERIVED AUC on fold %d's held-out studies (the steadier yardstick)" % fold,
                        derived, {name: f.loc[studies, LABELS].to_numpy(float) for name, f in frames.items()},
                        rng)

    yardsticks = {"derived": (derived, {name: f.loc[studies, LABELS].to_numpy(float)
                                         for name, f in frames.items()})}
    real = {}
    for name, path in found.items():
        real_path = path.parent / f"real_fold{fold}.csv"
        if real_path.exists():
            real[name] = pd.read_csv(real_path, dtype={ID: str}).set_index(ID).reindex(truth_real.index)
    if len(real) == len(found):
        yardsticks["real"] = (truth_real.to_numpy(), {name: f[LABELS].to_numpy(float) for name, f in real.items()})
        compare("REAL AUC on the 58 expert-labelled studies (noisy: about 0.02)", *yardsticks["real"], rng)

    print("\n" + "-" * 78)
    if BASELINE:
        base = [name for name in found if BASELINE in name]
        if len(base) != 1:
            raise ValueError(f"BASELINE {BASELINE!r} must match exactly one attached run; matches {base}"
                             f" among {list(found)}")
        if JUDGE not in yardsticks:
            raise FileNotFoundError(f"JUDGE = {JUDGE!r} needs real_fold{fold}.csv beside every run's oof file")
        truth, scores = yardsticks[JUDGE]
        if CHALLENGER not in ("run", "average"):
            raise ValueError(f"CHALLENGER must be 'run' or 'average', not {CHALLENGER!r}")
        for name in scores:
            if name == base[0]:
                continue
            challenger = scores[name] if CHALLENGER == "run" else (scores[name] + scores[base[0]]) / 2
            label = name if CHALLENGER == "run" else f"the average of {name} and {base[0]}"
            gain, low, high, wins = paired_gain(truth, challenger, scores[base[0]], rng)
            passed = gain >= MIN_GAIN and low > 0
            print(f"VERDICT (fold {fold}, judged on {'the 58' if JUDGE == 'real' else 'the held-out fold'}):"
                  f" {label} minus {base[0]} = {gain:+.4f}, 95% interval [{low:+.4f}, {high:+.4f}],"
                  f" ahead in {wins:.0%} of redraws.\n  {'PASS' if passed else 'FAIL'}: the rule asks for at"
                  f" least {MIN_GAIN} with the interval above zero.")
    elif gain >= MIN_GAIN and low > 0:
        print(f"VERDICT (fold {fold}): the average beats the better run by {gain:+.4f}, and the bootstrap"
              " keeps the gain above zero. Worth training the other folds as ensemble members.")
    elif gain > 0:
        print(f"VERDICT (fold {fold}): the average is ahead by {gain:+.4f}, but "
              + ("below the pre-set margin" if gain < MIN_GAIN else "the interval reaches zero")
              + f" ({MIN_GAIN}, interval above zero). Not enough to spend GPU hours on: close it.")
    else:
        print(f"VERDICT (fold {fold}): the average does not beat the better run ({gain:+.4f}). Close it.")
print("\nPaste the whole output back.")
