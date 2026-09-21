"""Competition metric: macro-averaged AUC-ROC over the twelve labels.

All twelve labels are weighted equally, so a rare finding moves the score exactly
as much as a common one. That is the single most important fact for modelling:
optimising overall accuracy or a prevalence-weighted loss will underperform here,
because the rare labels carry a twelfth of the score each regardless of how few
positive studies they have.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


class UndefinedAUC(ValueError):
    """Raised when a label has only one class present, so AUC is undefined."""


def per_label_auc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    on_single_class: str = "nan",
) -> np.ndarray:
    """AUC-ROC for each label column.

    `on_single_class` controls what happens when a column of `y_true` contains
    only positives or only negatives, which makes AUC undefined:
      - "nan"   -> that column becomes NaN (default; lets you see which label it was)
      - "raise" -> raise UndefinedAUC
      - "skip"  -> same as "nan"; the mean helper ignores NaNs either way

    Local CV folds hit this constantly on rare labels. Silently substituting 0.5
    would flatter a model that cannot rank the label at all, so it is never done.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.ndim != 2:
        raise ValueError(f"expected 2-D (n_studies, n_labels), got {y_true.ndim}-D")

    n_labels = y_true.shape[1]
    out = np.full(n_labels, np.nan, dtype=float)

    for j in range(n_labels):
        column = y_true[:, j]
        mask = ~np.isnan(column.astype(float))
        column = column[mask]
        if len(np.unique(column)) < 2:
            if on_single_class == "raise":
                raise UndefinedAUC(f"label index {j} has one class only")
            continue
        out[j] = roc_auc_score(column, y_pred[mask, j])

    return out


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of the per-label AUCs, ignoring labels that are undefined.

    This mirrors the leaderboard metric on a full evaluation set, where every
    label has both classes present. On a small local fold it is an approximation,
    and `per_label_auc` is what you should actually read.
    """
    aucs = per_label_auc(y_true, y_pred)
    if np.all(np.isnan(aucs)):
        raise UndefinedAUC("no label had both classes present")
    return float(np.nanmean(aucs))


def score_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> str:
    """Human-readable per-label breakdown, weakest label first.

    The weakest label is where the next point of macro AUC is, by definition.
    """
    aucs = per_label_auc(y_true, y_pred)
    prevalence = np.nanmean(np.asarray(y_true, dtype=float), axis=0)

    rows = sorted(
        zip(labels, aucs, prevalence),
        key=lambda r: (np.isnan(r[1]), r[1]),
    )
    width = max(len(name) for name in labels)
    lines = [f"macro AUC: {np.nanmean(aucs):.4f}", ""]
    lines.append(f"{'label'.ljust(width)}  {'auc':>6}  {'prev':>6}  n_pos")
    for name, auc, prev in rows:
        shown = "  n/a " if np.isnan(auc) else f"{auc:6.4f}"
        n_pos = int(np.nansum(np.asarray(y_true, dtype=float)[:, labels.index(name)]))
        lines.append(f"{name.ljust(width)}  {shown}  {prev:6.3f}  {n_pos}")
    return "\n".join(lines)
