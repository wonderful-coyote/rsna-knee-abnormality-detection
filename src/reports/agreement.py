"""Agreement scoring and the disagreement review queue.

Three jobs:

1. Score either extractor against the 58 labelled studies. This is the only
   ground truth there is, and it is also the only window into how RSNA DEFINED
   each label - whether partial-thickness chondral loss counts as OA, and so
   on. Read the disagreements here as definition mismatches first and bugs
   second.

2. Find where rules and model disagree. That set is small relative to 4,349 and
   is where hand review actually buys something, as opposed to spot-checking at
   random and learning nothing.

3. Cluster the disagreements, because the shape matters more than the count. A
   few hundred scattered disagreements is noise to review one by one. Four
   hundred disagreements concentrated in one language on one finding is a
   missing lexicon entry, fixable in a line.

On sample size: 58 studies, and MCL carries 9 positives. Any per-label rate
computed here has a confidence interval wide enough to drive through. Every
summary therefore reports the raw counts beside the rate, so nobody reads
"recall 0.67" as anything other than "2 of 3".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def _align(derived: pd.DataFrame, truth: pd.DataFrame, id_column: str) -> pd.DataFrame:
    return truth.merge(derived, on=id_column, how="inner", suffixes=("__true", "__derived"))


def agreement_vs_truth(
    derived: pd.DataFrame,
    truth: pd.DataFrame,
    id_column: str | None = None,
    labels: tuple[str, ...] = config.LABELS,
) -> pd.DataFrame:
    """Per-label agreement against the labelled studies.

    Rows where truth is NaN are skipped, so passing the whole of train.csv is
    fine: only the 58 contribute.
    """
    id_column = id_column or config.ID_COLUMN
    merged = _align(derived, truth, id_column)
    rows = []

    for label in labels:
        true_col, derived_col = f"{label}__true", f"{label}__derived"
        if true_col not in merged or derived_col not in merged:
            continue

        pair = merged[[true_col, derived_col]].dropna()
        if pair.empty:
            rows.append({"label": label, "n": 0})
            continue

        y_true = pair[true_col].astype(int).to_numpy()
        y_pred = pair[derived_col].astype(int).to_numpy()

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())

        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (
            2 * precision * recall / (precision + recall)
            if (tp + fp) and (tp + fn) and (precision + recall)
            else float("nan")
        )

        rows.append(
            {
                "label": label,
                "n": len(pair),
                "n_true_pos": int((y_true == 1).sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": (tp + tn) / len(pair),
                # How often the extractor had no opinion. High coverage_loss
                # means the reports are not being read, not that they disagree.
                "n_unscored": int(merged[derived_col].isna().sum()),
            }
        )

    return pd.DataFrame(rows)


def summarise(report: pd.DataFrame) -> str:
    lines = ["label                     n   pos   tp  fp  fn   prec   rec    f1"]
    for _, row in report.iterrows():
        if not row.get("n"):
            lines.append(f"{row['label']:22} {'-- no overlap --':>30}")
            continue
        lines.append(
            f"{row['label']:22} {row['n']:>3} {row['n_true_pos']:>5} "
            f"{row['tp']:>4} {row['fp']:>3} {row['fn']:>3} "
            f"{row['precision']:>6.2f} {row['recall']:>5.2f} {row['f1']:>5.2f}"
        )
    scored = report[report["n"] > 0]
    if not scored.empty:
        total_fp = int(scored["fp"].sum())
        total_fn = int(scored["fn"].sum())
        n_f1 = int(scored["f1"].notna().sum())

        lines.append("")
        lines.append(
            f"macro F1 {np.nanmean(scored['f1']):.3f} (over {n_f1}/{len(scored)} labels)  "
            f"precision {np.nanmean(scored['precision']):.3f}  "
            f"recall {np.nanmean(scored['recall']):.3f}"
        )
        lines.append(f"TOTAL false positives {total_fp}, false negatives {total_fn}")

        # A label with false positives but no true positives has undefined
        # recall, so its F1 is NaN and it drops out of the macro mean - which
        # can read as a perfect score while the extractor invents findings.
        # Name those labels rather than letting the mean hide them.
        hidden = scored[scored["f1"].isna() & ((scored["fp"] > 0) | (scored["fn"] > 0))]
        if not hidden.empty:
            lines.append("")
            lines.append("EXCLUDED FROM MACRO F1 (undefined) BUT MAKING ERRORS:")
            for _, row in hidden.iterrows():
                lines.append(
                    f"  {row['label']:22} fp={int(row['fp'])} fn={int(row['fn'])} "
                    f"(no true positives among {int(row['n'])} labelled)"
                )

        lines.append("")
        lines.append("Counts, not rates, are the honest reading at n=58.")
    return "\n".join(lines)


# --- The queue -------------------------------------------------------------
# A hard disagreement (1 vs 0) is worth more review time than a coverage gap
# (1 vs unknown), because a coverage gap usually means one extractor simply did
# not look, while a hard disagreement means they read the same words oppositely.
PRIORITY = {"hard": 0, "coverage": 1}


def disagreements(
    rules: pd.DataFrame,
    model: pd.DataFrame,
    id_column: str | None = None,
    labels: tuple[str, ...] = config.LABELS,
) -> pd.DataFrame:
    """Long-format table: one row per (study, finding) where the two differ."""
    id_column = id_column or config.ID_COLUMN
    merged = rules.merge(model, on=id_column, how="inner", suffixes=("__rules", "__model"))
    rows = []

    for label in labels:
        rules_col, model_col = f"{label}__rules", f"{label}__model"
        if rules_col not in merged or model_col not in merged:
            continue

        left, right = merged[rules_col], merged[model_col]
        both_known = left.notna() & right.notna()
        differ = both_known & (left != right)
        one_missing = left.isna() ^ right.isna()

        for mask, kind in ((differ, "hard"), (one_missing, "coverage")):
            subset = merged[mask]
            for _, row in subset.iterrows():
                rows.append(
                    {
                        id_column: row[id_column],
                        "finding": label,
                        "rules": row[rules_col],
                        "model": row[model_col],
                        "kind": kind,
                        "priority": PRIORITY[kind],
                        "language": row.get("language"),
                        "rules_basis": row.get(f"{label}__basis"),
                        "model_verdict": row.get(f"{label}__verdict"),
                    }
                )

    queue = pd.DataFrame(rows)
    if queue.empty:
        return queue
    return queue.sort_values(["priority", "finding"]).reset_index(drop=True)


def cluster_disagreements(queue: pd.DataFrame) -> pd.DataFrame:
    """Group the queue by language, finding and direction.

    This is the output to read FIRST. A cluster of 400 rows where rules say 0
    and the model says 1, all in one language, is a missing lexicon entry, not
    four hundred judgement calls. Fixing the lexicon and re-running collapses
    the queue before anyone reviews a single study by hand.
    """
    if queue.empty:
        return queue

    working = queue.copy()
    working["direction"] = np.where(
        working["rules"].fillna(-1) < working["model"].fillna(-1),
        "model_says_more",
        "rules_say_more",
    )

    grouped = (
        working.groupby(["language", "finding", "direction", "kind"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def build_review_queue(
    rules: pd.DataFrame,
    model: pd.DataFrame,
    reports: pd.DataFrame,
    id_column: str | None = None,
    report_column: str = "Report",
    limit: int | None = None,
) -> pd.DataFrame:
    """The queue with report text attached, ready to review.

    A blank `decision` column is deliberate: fill it with 0 or 1 and feed the
    file back through `apply_reviews`.
    """
    id_column = id_column or config.ID_COLUMN
    queue = disagreements(rules, model, id_column)
    if queue.empty:
        return queue

    queue = queue.merge(reports[[id_column, report_column]], on=id_column, how="left")
    queue["decision"] = ""
    queue["note"] = ""
    if limit:
        queue = queue.head(limit)
    return queue


def consensus_labels(
    rules: pd.DataFrame,
    model: pd.DataFrame,
    reviews: pd.DataFrame | None = None,
    id_column: str | None = None,
    labels: tuple[str, ...] = config.LABELS,
    on_disagreement: str = "model",
) -> pd.DataFrame:
    """Final training targets.

    Where the two agree, take the agreed value. Where they disagree, take the
    human review if one exists, otherwise fall back per `on_disagreement`:

      "model" - trust the model (best coverage, the pragmatic default)
      "drop"  - leave NaN so the study is excluded for that label

    "drop" is the honest choice for a first training run: it keeps label noise
    out of the targets at the cost of coverage, and the gap between the two
    runs tells you what the disagreements were actually worth.
    """
    id_column = id_column or config.ID_COLUMN
    merged = rules.merge(model, on=id_column, how="outer", suffixes=("__rules", "__model"))

    review_lookup: dict[tuple, float] = {}
    if reviews is not None and not reviews.empty:
        decided = reviews[reviews["decision"].astype(str).str.strip() != ""]
        for _, row in decided.iterrows():
            review_lookup[(row[id_column], row["finding"])] = float(row["decision"])

    out = pd.DataFrame({id_column: merged[id_column]})

    for label in labels:
        rules_col, model_col = f"{label}__rules", f"{label}__model"
        if rules_col not in merged or model_col not in merged:
            continue

        left, right = merged[rules_col], merged[model_col]
        agreed = left.where(left == right)

        if on_disagreement == "model":
            fallback = right.where(right.notna(), left)
        elif on_disagreement == "drop":
            fallback = pd.Series(np.nan, index=merged.index)
        else:
            raise ValueError(f"unknown on_disagreement: {on_disagreement!r}")

        values = agreed.where(left == right, fallback)

        if review_lookup:
            for index, study_id in merged[id_column].items():
                decision = review_lookup.get((study_id, label))
                if decision is not None:
                    values.at[index] = decision

        out[label] = values

    return out
