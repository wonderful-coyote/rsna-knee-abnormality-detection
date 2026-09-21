"""Generate a small synthetic dataset shaped like the competition's.

Purpose: prove the training and inference path runs end to end before the real
data is available, and keep doing so in CI afterwards. The signal is deliberately
learnable but weak, so a working pipeline lands above chance and a broken one
does not.

This is NOT a substitute for the real data and the numbers it produces mean
nothing about leaderboard performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402


def make_table(n_studies: int, labels: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Prevalences spanning common to rare, mirroring the real problem where the
    # macro metric weights a 2% finding the same as a 40% one.
    prevalences = np.linspace(0.40, 0.03, num=len(labels))
    columns = {"study_id": [f"SYN{i:05d}" for i in range(n_studies)]}
    for label, prevalence in zip(labels, prevalences):
        columns[label] = rng.binomial(1, prevalence, size=n_studies)
    return pd.DataFrame(columns)


def synthetic_volume(study_id: str, table: pd.DataFrame, labels: list[str],
                     depth: int = 40, size: int = 64) -> np.ndarray:
    """Noise plus one bright blob per positive label, at a label-specific place.

    Each label puts its blob on its own slice and its own (row, col), so the
    attention pooling has something real to find. A model that averages slices
    instead of attending will score measurably worse on this data, which is the
    point of having it.
    """
    row = table.loc[table["study_id"] == study_id].iloc[0]
    rng = np.random.default_rng(abs(hash(study_id)) % (2**32))
    volume = rng.normal(0.0, 1.0, size=(depth, size, size)).astype(np.float32)

    for index, label in enumerate(labels):
        if row[label] != 1:
            continue
        z = (index * 3 + 4) % depth
        r = (index * 7 + 10) % (size - 12)
        c = (index * 11 + 10) % (size - 12)
        volume[z:z + 2, r:r + 8, c:c + 8] += 3.0

    return volume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    labels = list(config.INFERRED_LABELS)
    table = make_table(args.studies, labels, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "train.csv", index=False)

    volumes = args.out / "volumes"
    volumes.mkdir(exist_ok=True)
    for study_id in table["study_id"]:
        np.save(volumes / f"{study_id}.npy", synthetic_volume(study_id, table, labels))

    print(f"wrote {len(table)} synthetic studies to {args.out}")
    print(table[labels].mean().round(3).to_string())


if __name__ == "__main__":
    main()
