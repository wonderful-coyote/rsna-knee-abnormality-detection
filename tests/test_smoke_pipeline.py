"""End-to-end smoke test on synthetic data.

What this proves: the dataset, model, loss, training loop, metric and submission
writer fit together and the model can learn a signal that is present. What it
does NOT prove: anything at all about leaderboard performance. The synthetic
signal is a bright blob at a fixed location, which is far easier than a meniscal
tear.

Kept fast enough to run on CPU in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import assign_folds
from src.predict import align_to_sample, write_submission
from src.train import train_fold

torch = pytest.importorskip("torch")

SYNTHETIC = Path("data/synthetic")


def _loader(study_id):
    return np.load(SYNTHETIC / "volumes" / f"{study_id}.npy")


@pytest.fixture(scope="module")
def synthetic_frame():
    if not (SYNTHETIC / "train.csv").exists():
        pytest.skip("run scripts/make_synthetic_data.py first")
    frame = pd.read_csv(SYNTHETIC / "train.csv")
    labels = config.resolve_labels(frame)
    return assign_folds(frame, labels, n_folds=4)


@pytest.mark.slow
def test_training_learns_a_present_signal(synthetic_frame, tmp_path):
    """A working pipeline beats chance. A broken one sits at 0.5.

    The bar is deliberately low. This catches wiring faults - labels misaligned
    with volumes, the loss detached from the graph, slices collapsed - not
    modelling quality.
    """
    score = train_fold(
        fold=0,
        epochs=4,
        output_dir=tmp_path,
        volume_loader=_loader,
        frame=synthetic_frame,
        n_slices=12,
        image_size=32,
        batch_size=8,
        width=8,
        num_workers=0,
    )
    assert score > 0.60, f"pipeline failed to learn a planted signal (macro AUC {score:.3f})"
    assert (tmp_path / "fold0.pt").exists()


@pytest.mark.slow
def test_checkpoint_roundtrips_and_writes_a_valid_submission(synthetic_frame, tmp_path):
    from src.predict import load_checkpoint, predict_frame

    train_fold(
        fold=0,
        epochs=1,
        output_dir=tmp_path,
        volume_loader=_loader,
        frame=synthetic_frame,
        n_slices=12,
        image_size=32,
        batch_size=8,
        width=8,
        num_workers=0,
    )

    device = torch.device("cpu")
    model, labels, preprocess = load_checkpoint(tmp_path / "fold0.pt", device)
    assert preprocess == {"n_slices": 12, "image_size": 32}, preprocess

    holdout = synthetic_frame[synthetic_frame["fold"] == 1].head(16)
    predictions, ids = predict_frame(
        [model], holdout, labels, _loader, batch_size=8, preprocess=preprocess
    )

    assert predictions.shape == (len(holdout), len(labels))
    assert np.all((predictions >= 0) & (predictions <= 1)), "submission must be probabilities"
    assert not np.isnan(predictions).any()

    out = tmp_path / "submission.csv"
    frame = write_submission(predictions, ids, labels, "study_id", out)
    assert out.exists()
    assert list(frame.columns) == ["study_id"] + labels
    assert len(frame) == len(holdout)


def test_align_to_sample_fills_missing_studies(tmp_path):
    """A study the model skipped must still get a row, or the submission is rejected."""
    labels = list(config.INFERRED_LABELS)
    sample = pd.DataFrame({"study_id": ["A", "B", "C"]})
    for label in labels:
        sample[label] = 0.5
    sample_path = tmp_path / "sample_submission.csv"
    sample.to_csv(sample_path, index=False)

    partial = pd.DataFrame({"study_id": ["A", "C"]})
    for label in labels:
        partial[label] = 0.9

    aligned = align_to_sample(partial, sample_path, "study_id")
    assert list(aligned["study_id"]) == ["A", "B", "C"]
    assert list(aligned.columns) == list(sample.columns)
    assert aligned.loc[aligned["study_id"] == "B", labels[0]].iloc[0] == 0.5
    assert not aligned.isna().any().any()
