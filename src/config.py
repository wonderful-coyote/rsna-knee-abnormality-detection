"""Central configuration.

The label list below is INFERRED, not confirmed. It is derived from RSNA's public
description of the challenge ("ligaments, menisci, three compartments of
osteoarthritis, effusion, synovitis, Baker's cyst, contusion, and fracture"),
which decomposes to exactly twelve binary findings. The exact column spelling in
train.csv is almost certainly different.

Do not hand-correct this list from guesswork. Call `resolve_labels(train_df)`,
which reads the real columns off the downloaded CSV and only falls back to the
inferred list when it cannot. See docs/COMPETITION.md.
"""

from __future__ import annotations

from pathlib import Path

COMPETITION = "rsna-knee-abnormality-detection"

# --- Paths -----------------------------------------------------------------
# On Kaggle the data is mounted read-only at /kaggle/input/<competition>.
KAGGLE_INPUT = Path("/kaggle/input") / COMPETITION
LOCAL_INPUT = Path(__file__).resolve().parent.parent / "data" / COMPETITION


# Kaggle does not mount every competition at the same depth. Some land at
# /kaggle/input/<slug>, others at /kaggle/input/competitions/<slug>. Hardcoding
# either one fails on the other, so the directory is discovered instead.
_EXCLUDE_HINTS = ("code", "checkpoint", "weight", "model", "output", "src")


def find_competition_dir(
    root: Path = Path("/kaggle/input"),
    keyword: str = "knee",
) -> Path | None:
    """Locate the mounted competition directory, searching one level deep.

    Ranks candidates rather than taking the first match, because a notebook
    typically has several inputs attached (the data, the code dataset, the
    checkpoint dataset) and picking the wrong one fails much later and much
    more confusingly than picking none.
    """
    if not root.exists():
        return None

    candidates: list[Path] = []
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        candidates.append(entry)
        try:
            candidates.extend(child for child in entry.iterdir() if child.is_dir())
        except (PermissionError, OSError):
            pass

    def rank(path: Path) -> int:
        name = path.name.lower()
        score = 0
        if any(hint in name for hint in _EXCLUDE_HINTS):
            score -= 10
        if keyword in name:
            score += 2
        # The decisive signal: the competition directory is the one holding
        # the training table.
        if (path / "train.csv").exists():
            score += 4
        elif any(path.glob("*.csv")):
            score += 1
        return score

    if not candidates:
        return None

    best = max(candidates, key=rank)
    return best if rank(best) > 0 else None


def data_dir() -> Path:
    """Competition data root, whichever environment we are running in."""
    found = find_competition_dir()
    if found is not None:
        return found
    if KAGGLE_INPUT.exists():
        return KAGGLE_INPUT
    return LOCAL_INPUT


# --- Labels ----------------------------------------------------------------
# INFERRED. Verify against train.csv before trusting.
INFERRED_LABELS: tuple[str, ...] = (
    "acl_tear",
    "pcl_tear",
    "medial_meniscus_tear",
    "lateral_meniscus_tear",
    "medial_compartment_oa",
    "lateral_compartment_oa",
    "patellofemoral_oa",
    "joint_effusion",
    "synovitis",
    "bakers_cyst",
    "bone_contusion",
    "fracture",
)

N_LABELS = 12

# Columns that are identifiers or metadata rather than prediction targets.
NON_LABEL_COLUMNS: frozenset[str] = frozenset(
    {
        "study_id",
        "studyinstanceuid",
        "StudyInstanceUID",
        "series_id",
        "SeriesInstanceUID",
        "patient_id",
        "PatientID",
        "site_id",
        "laterality",
        "report",
        "report_text",
        "language",
        "fold",
    }
)


def resolve_labels(train_df) -> list[str]:
    """Return the label columns actually present in train.csv.

    Every column that is not a known identifier and that holds only 0/1/NaN is
    treated as a label. Raises if the count is not `N_LABELS`, because silently
    training on the wrong number of targets is the expensive failure here.
    """
    candidates = []
    for col in train_df.columns:
        if col in NON_LABEL_COLUMNS:
            continue
        values = set(train_df[col].dropna().unique().tolist())
        if values and values.issubset({0, 1, 0.0, 1.0, True, False}):
            candidates.append(col)

    if len(candidates) != N_LABELS:
        raise ValueError(
            f"Expected {N_LABELS} binary label columns, found {len(candidates)}: "
            f"{candidates}. Inspect train.csv and update NON_LABEL_COLUMNS."
        )
    return candidates


# --- Identifier ------------------------------------------------------------
def resolve_id_column(df) -> str:
    """Name of the per-study identifier column, whatever RSNA called it."""
    for candidate in ("study_id", "StudyInstanceUID", "studyinstanceuid", "id"):
        if candidate in df.columns:
            return candidate
    raise ValueError(f"No recognised id column in {list(df.columns)}")


# --- Training defaults -----------------------------------------------------
SEED = 42
N_FOLDS = 5
IMAGE_SIZE = 256
SLICES_PER_SERIES = 32
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 3e-4
