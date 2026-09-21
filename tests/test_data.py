import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import assign_folds, normalise_volume, prepare_volume, sample_slices


def test_normalise_handles_constant_volume():
    """A blank series must not produce NaNs that poison the whole batch."""
    out = normalise_volume(np.full((4, 8, 8), 7.0, dtype=np.float32))
    assert np.all(out == 0.0)
    assert not np.isnan(out).any()


def test_sample_slices_spans_the_stack():
    volume = np.arange(50, dtype=np.float32).reshape(50, 1, 1)
    out = sample_slices(volume, n_slices=10)
    assert out.shape[0] == 10
    # First and last slices retained: a centre crop would lose posterior findings.
    assert out[0, 0, 0] == 0.0
    assert out[-1, 0, 0] == 49.0


def test_sample_slices_upsamples_short_series():
    volume = np.arange(5, dtype=np.float32).reshape(5, 1, 1)
    assert sample_slices(volume, n_slices=16).shape[0] == 16


def test_prepare_volume_returns_fixed_shape_from_ragged_input():
    for depth, height, width in [(12, 100, 90), (60, 320, 320), (33, 51, 77)]:
        volume = np.random.default_rng(0).normal(size=(depth, height, width))
        out = prepare_volume(volume, n_slices=16, size=32)
        assert out.shape == (16, 32, 32)


def test_empty_volume_rejected():
    with pytest.raises(ValueError):
        sample_slices(np.zeros((0, 4, 4)))


def test_folds_are_disjoint_and_cover_everything():
    labels = list(config.INFERRED_LABELS)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"study_id": [f"S{i}" for i in range(200)]})
    for i, label in enumerate(labels):
        frame[label] = rng.binomial(1, 0.35 - i * 0.02, size=200)

    out = assign_folds(frame, labels, n_folds=5)
    assert set(out["fold"].unique()) == {0, 1, 2, 3, 4}
    assert len(out) == 200


def test_grouped_folds_never_split_a_patient():
    """A patient in both train and validation makes CV lie. Guard it."""
    labels = list(config.INFERRED_LABELS)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "study_id": [f"S{i}" for i in range(200)],
            "patient_id": [f"P{i // 2}" for i in range(200)],  # two studies each
        }
    )
    for i, label in enumerate(labels):
        frame[label] = rng.binomial(1, 0.35 - i * 0.02, size=200)

    out = assign_folds(frame, labels, n_folds=5, group_column="patient_id")
    folds_per_patient = out.groupby("patient_id")["fold"].nunique()
    assert (folds_per_patient == 1).all()


def test_resolve_labels_rejects_wrong_count():
    frame = pd.DataFrame({"study_id": ["a", "b"], "acl_tear": [0, 1]})
    with pytest.raises(ValueError, match="Expected 12"):
        config.resolve_labels(frame)
