"""Competition-directory discovery.

This exists because a real run failed on it: Kaggle mounted the data at
/kaggle/input/competitions/<slug>, not /kaggle/input/<slug>, and the notebook
reported the competition as missing when it was attached all along.

The ranking matters as much as the search. A notebook normally has several
inputs attached at once - the data, the code dataset, the checkpoint dataset -
and selecting the wrong one fails much later and much less legibly than
selecting none.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import find_competition_dir


def _make_competition(path, name="rsna-knee-abnormality-detection"):
    comp = path / name
    comp.mkdir(parents=True)
    pd.DataFrame({"study_id": ["A"], "acl_tear": [1]}).to_csv(comp / "train.csv", index=False)
    (comp / "train_images").mkdir()
    return comp


def test_finds_flat_layout(tmp_path):
    comp = _make_competition(tmp_path)
    assert find_competition_dir(tmp_path) == comp


def test_finds_nested_competitions_layout(tmp_path):
    """The layout that actually broke: /kaggle/input/competitions/<slug>."""
    comp = _make_competition(tmp_path / "competitions")
    assert find_competition_dir(tmp_path) == comp


def test_ignores_code_and_checkpoint_datasets(tmp_path):
    comp = _make_competition(tmp_path)

    code = tmp_path / "rsna-knee-code"
    (code / "src").mkdir(parents=True)
    (code / "src" / "config.py").write_text("")

    ckpt = tmp_path / "rsna-knee-checkpoints"
    ckpt.mkdir()
    (ckpt / "last_fold0.pt").write_bytes(b"x")

    assert find_competition_dir(tmp_path) == comp


def test_prefers_the_directory_holding_train_csv(tmp_path):
    """Name similarity must not beat the decisive signal.

    A decoy whose name matches better but has no train.csv must lose to the
    real data directory.
    """
    comp = _make_competition(tmp_path, name="competition-data")
    decoy = tmp_path / "knee-knee-knee"
    decoy.mkdir()
    assert find_competition_dir(tmp_path) == comp


def test_returns_none_when_nothing_is_attached(tmp_path):
    (tmp_path / "some-unrelated-dataset").mkdir()
    assert find_competition_dir(tmp_path) is None


def test_returns_none_for_missing_root(tmp_path):
    assert find_competition_dir(tmp_path / "does-not-exist") is None


def test_survives_an_unreadable_subdirectory(tmp_path):
    """A permission error on one input must not abort the search."""
    comp = _make_competition(tmp_path)
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        assert find_competition_dir(tmp_path) == comp
    finally:
        locked.chmod(0o755)
