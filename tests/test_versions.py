"""10_versions.py: the version lookup and the sentence it writes for the paper."""
import importlib.util
from importlib import metadata
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle" / "10_versions.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("versions10", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_lookup(installed):
    def lookup(dist):
        if dist in installed:
            return installed[dist]
        raise metadata.PackageNotFoundError(dist)
    return lookup


def test_tries_each_distribution_name_in_order(mod):
    packages = [("OpenCV", ["opencv-python", "opencv-python-headless"])]
    found = mod.find_versions(packages, fake_lookup({"opencv-python-headless": "4.10.0"}))
    assert found == {"OpenCV": "4.10.0"}


def test_missing_package_is_none(mod):
    found = mod.find_versions([("bitsandbytes", ["bitsandbytes"])], fake_lookup({}))
    assert found == {"bitsandbytes": None}


def test_paper_line_skips_missing_and_adds_cuda(mod):
    versions = {"PyTorch": "2.5.1", "timm": "1.0.11", "Transformers": None, "NumPy": "1.26.4"}
    line = mod.paper_line("3.11.10", versions, cuda="12.4", names=["PyTorch", "timm", "Transformers", "NumPy"])
    assert line == "Python 3.11.10, PyTorch 2.5.1 (CUDA 12.4), timm 1.0.11, NumPy 1.26.4"


def test_paper_line_without_cuda(mod):
    line = mod.paper_line("3.11.10", {"PyTorch": "2.5.1"}, cuda=None, names=["PyTorch"])
    assert line == "Python 3.11.10, PyTorch 2.5.1"


def test_main_prints_no_environment_values(mod, capsys, monkeypatch):
    monkeypatch.setenv("KAGGLE_USER_SECRETS_TOKEN", "do-not-print-me")
    mod.main()
    assert "do-not-print-me" not in capsys.readouterr().out
