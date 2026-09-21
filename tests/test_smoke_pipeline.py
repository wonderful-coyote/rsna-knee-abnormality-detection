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


@pytest.mark.slow
def test_resume_continues_instead_of_restarting(synthetic_frame, tmp_path, capsys):
    """Kaggle kills a GPU session at 9h, so resume has to actually resume.

    Checks the two things that break silently: that the second run picks up at
    the right epoch rather than restarting from zero, and that optimiser and
    scheduler state travel with the weights. Restoring weights alone resets
    Adam's moments and the LR schedule, which costs real score and looks like a
    modelling problem rather than a bug.
    """
    common = dict(
        volume_loader=_loader,
        frame=synthetic_frame,
        n_slices=12,
        image_size=32,
        batch_size=8,
        width=8,
        num_workers=0,
    )

    train_fold(fold=0, epochs=2, output_dir=tmp_path, **common)
    last = tmp_path / "last_fold0.pt"
    assert last.exists(), "no resumable checkpoint written"

    state = torch.load(last, map_location="cpu", weights_only=False)
    assert state["epoch"] == 1
    assert "optimiser" in state and "scheduler" in state
    assert state["optimiser"]["state"], "optimiser moments were not saved"

    capsys.readouterr()
    train_fold(fold=0, epochs=4, output_dir=tmp_path, resume_from=tmp_path, **common)
    out = capsys.readouterr().out

    assert "resumed from" in out
    assert "at epoch 2" in out
    assert "epoch  0" not in out, "resume restarted from scratch"

    assert torch.load(last, map_location="cpu", weights_only=False)["epoch"] == 3


@pytest.mark.slow
def test_time_budget_stops_early_and_leaves_a_resume_point(synthetic_frame, tmp_path, capsys):
    """A budget of zero must stop after one epoch, not run all of them."""
    train_fold(
        fold=0,
        epochs=20,
        output_dir=tmp_path,
        volume_loader=_loader,
        frame=synthetic_frame,
        n_slices=12,
        image_size=32,
        batch_size=8,
        width=8,
        num_workers=0,
        time_budget_s=0.001,
    )
    out = capsys.readouterr().out
    assert "stopping at epoch 0" in out
    assert torch.load(tmp_path / "last_fold0.pt", map_location="cpu", weights_only=False)["epoch"] == 0
