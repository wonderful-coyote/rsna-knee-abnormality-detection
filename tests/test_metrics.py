import numpy as np
import pytest

from src.metrics import UndefinedAUC, macro_auc, per_label_auc, score_report


def test_perfect_ranking_scores_one():
    y_true = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    y_pred = y_true.astype(float)
    assert macro_auc(y_true, y_pred) == pytest.approx(1.0)


def test_inverted_ranking_scores_zero():
    y_true = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    assert macro_auc(y_true, 1.0 - y_true.astype(float)) == pytest.approx(0.0)


def test_labels_are_weighted_equally_regardless_of_prevalence():
    """The rare label must move the score as much as the common one.

    Guards the property the whole modelling strategy rests on: a model perfect
    on eleven labels and useless on a rare twelfth cannot score near 1.0.
    """
    rng = np.random.default_rng(0)
    n = 400
    y_true = np.zeros((n, 12), dtype=int)
    y_true[:, :11] = rng.binomial(1, 0.4, size=(n, 11))
    y_true[:20, 11] = 1  # 5% prevalence

    y_pred = y_true.astype(float).copy()
    y_pred[:, 11] = rng.random(n)  # chance on the rare label only

    score = macro_auc(y_true, y_pred)
    assert 0.94 < score < 0.97, score


def test_single_class_label_is_nan_not_half():
    y_true = np.array([[0, 0], [1, 0], [1, 0], [0, 0]])
    y_pred = np.random.default_rng(0).random((4, 2))
    aucs = per_label_auc(y_true, y_pred)
    assert not np.isnan(aucs[0])
    assert np.isnan(aucs[1])


def test_single_class_can_raise():
    y_true = np.array([[0, 0], [1, 0]])
    y_pred = np.array([[0.1, 0.2], [0.9, 0.8]])
    with pytest.raises(UndefinedAUC):
        per_label_auc(y_true, y_pred, on_single_class="raise")


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        per_label_auc(np.zeros((4, 2)), np.zeros((4, 3)))


def test_score_report_lists_weakest_label_first():
    y_true = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    y_pred = np.array([[0.9, 1.0], [0.1, 0.0], [0.2, 1.0], [0.8, 0.0]])
    report = score_report(y_true, y_pred, ["bad", "good"])
    lines = [line for line in report.splitlines() if line.startswith(("bad", "good"))]
    assert lines[0].startswith("bad")
