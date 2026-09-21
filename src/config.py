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
# CONFIRMED against the real train.csv on 21 Sep 2026. Exact spelling, exact
# order, including the apostrophe in "Baker's" and the spaces. These are the
# submission column names too, so they are matched literally.
LABELS: tuple[str, ...] = (
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
)

# Kept only so older references do not break. The earlier guess had PCL where
# the data has MCL: the ligament pair scored is the anterior cruciate and the
# MEDIAL COLLATERAL, not the posterior cruciate.
INFERRED_LABELS = LABELS

ID_COLUMN = "StudyInstanceUID"
SERIES_COLUMN = "SeriesInstanceUID"

# --- The shape of the supervision -----------------------------------------
# train.csv has 4,407 studies and only 58 of them carry labels. The remaining
# 4,349 have a free-text `Report` and twelve NaNs.
#
# That makes this a WEAKLY SUPERVISED problem, not an ordinary supervised one.
# 58 studies is far too few to train twelve binary heads on directly; the
# reports are where the other 4,349 studies' supervision has to come from.
# See docs/DATA.md.
N_LABELLED_STUDIES = 58
N_TRAIN_STUDIES = 4407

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
        "Report",
        "report",
        "report_text",
        "language",
        "fold",
        "Fluid_Sensitive",
        "Fat_Suppression",
        "Anatomical_Plane",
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
    for candidate in ("StudyInstanceUID", "study_id", "studyinstanceuid", "id"):
        if candidate in df.columns:
            return candidate
    raise ValueError(f"No recognised id column in {list(df.columns)}")


# --- Training defaults -----------------------------------------------------
SEED = 42
N_FOLDS = 5
# Source images are 640x640 with 0.28mm in-plane spacing. 256 keeps most of the
# detail at a quarter of the compute; revisit once something is training.
IMAGE_SIZE = 256
# Observed series lengths: min 24, median 30, p75 31, max 160.
SLICES_PER_SERIES = 32
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 3e-4
