"""kaggle/09_cohort_and_errors.py: partition table, per-finding intervals, failure analysis, subgroups.

A synthetic mount where the answers are planted:
- male studies get pure-noise predictions, so the male subgroup must score
  near 0.5 and the female one far higher (Part 4);
- on the 58, half of each finding's positives are NOT MENTIONED in their
  report, and exactly those are given low scores, so every miss must fall
  under "not mentioned" and none under "present" (Part 3).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "09_cohort_and_errors.py"
ID = "StudyInstanceUID"
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def write_header(path, sex, field, vendor):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.PatientSex = sex
    ds.MagneticFieldStrength = field
    ds.Manufacturer = vendor
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def make_mount(root, n=500, n_gold=58, duplicate_fold=False, meta_csv=False):
    rng = np.random.default_rng(1)
    comp = root / "competitions" / "rsna"
    ids = [f"s{i}" for i in range(n)]
    gold_ids = [f"g{i}" for i in range(n_gold)]
    everyone = ids + gold_ids
    truth = (rng.random((len(everyone), len(LABELS))) < 0.4).astype(float)
    male = np.arange(len(everyone)) % 2 == 1
    scores = truth * 2.0 + rng.normal(0, 0.5, truth.shape)
    scores[male] = rng.normal(0, 1, (int(male.sum()), len(LABELS)))       # males: no signal at all
    basis = np.where(truth == 1, "asserted", "denied").astype(object)
    gold_rows = np.arange(n, n + n_gold)
    for j in range(len(LABELS)):
        positives = gold_rows[truth[gold_rows, j] == 1]
        silent = positives[: len(positives) // 2]
        basis[silent, j] = "absent"                                        # not mentioned in the report
        scores[gold_rows, j] = np.where(truth[gold_rows, j] == 1, 3.0, rng.normal(0, 0.3, n_gold))
        scores[silent, j] = -3.0                                           # ...and exactly those are missed
    probs = 1 / (1 + np.exp(-scores))
    rows, series, meta = [], [], []
    for k, study in enumerate(everyone):
        is_gold = study.startswith("g")
        rows.append({ID: study, "Report": "text",
                     **{label: truth[k, j] if is_gold else np.nan for j, label in enumerate(LABELS)}})
        series.append({ID: study, "SeriesInstanceUID": f"{study}.1", "Anatomical_Plane": "Sagittal"})
        sex, field, vendor = ("M" if male[k] else "F"), (3.0 if k % 3 == 0 else 1.5), ("ACME" if k % 4 else "BETA")
        meta.append({ID: study, "sex": sex, "field_t": field, "manufacturer": vendor})
        if not meta_csv:
            write_header(comp / "train_series" / study / f"{study}.1" / "1.dcm", sex, field, vendor)
    comp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(comp / "train.csv", index=False)
    pd.DataFrame(series).to_csv(comp / "train_series.csv", index=False)
    if meta_csv:
        (root / "08-meta").mkdir()
        pd.DataFrame(meta).to_csv(root / "08-meta" / "meta.csv", index=False)
    labels = root / "labels_llm"
    labels.mkdir()
    frame = pd.DataFrame({ID: everyone})
    for j, label in enumerate(LABELS):
        frame[f"{label}__basis"] = basis[:, j]
    frame.to_csv(labels / "labels_llm.csv", index=False)
    fold_of = np.arange(n) % 5
    for fold in range(5):
        folder = root / ("knee-model-t9-fold0" if fold == 0 else "knee-model-t9-folds1-4")
        folder.mkdir(exist_ok=True)
        pick = np.where(fold_of == fold)[0]
        pd.DataFrame({ID: [ids[i] for i in pick], **{label: probs[pick, j] for j, label in enumerate(LABELS)},
                      "fold": fold}).to_csv(folder / f"oof_fold{fold}.csv", index=False)
        pd.DataFrame({ID: gold_ids, **{label: probs[n:, j] for j, label in enumerate(LABELS)},
                      "fold": fold}).to_csv(folder / f"real_fold{fold}.csv", index=False)
    if duplicate_fold:
        other = root / "knee-model-g1-fold0"
        other.mkdir()
        pd.read_csv(root / "knee-model-t9-fold0" / "oof_fold0.csv").to_csv(other / "oof_fold0.csv", index=False)


def run(root, working):
    return subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=600,
                          env={**os.environ, "KNEE_INPUT_ROOT": str(root), "KNEE_WORKING": str(working)})


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root, working = tmp_path_factory.mktemp("mount"), tmp_path_factory.mktemp("working")
    make_mount(root)
    result = run(root, working)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout, working


def test_prints_its_version_first_and_never_an_id(output):
    out, working = output
    assert out.startswith("09_cohort_and_errors.py  v1")
    assert not re.search(r"\b[sg]\d+\b", out)                      # no study ID printed
    for csv in working.glob("*.csv"):
        assert not re.search(r"\b[sg]\d+\b", csv.read_text()), csv.name   # nor saved


def test_partition_table_counts_each_fold_and_the_58(output):
    out, working = output
    table = pd.read_csv(working / "cohort_table.csv", dtype=str).fillna("")
    sizes = table[table["characteristic"] == "studies"].iloc[0]
    assert [sizes[f"fold {f}"] for f in range(5)] == ["100"] * 5
    assert sizes["58 expert"] == "58" and sizes["all held-out"] == "500"
    female = table[(table["characteristic"] == "sex") & (table["value"] == "female")].iloc[0]
    assert female["all held-out"] == "250 (50%)"
    assert set(table[table["characteristic"] == "field strength"]["value"]) == {"1.5 T", "3 T"}
    assert "expert positive" in set(table["characteristic"])


def test_per_finding_intervals_contain_their_estimates(output):
    _, working = output
    per = pd.read_csv(working / "per_finding_auc_58.csv")
    assert len(per) == 13 and per["finding"].iloc[-1] == "macro"
    assert ((per["ci_low"] <= per["auc"]) & (per["auc"] <= per["ci_high"])).all()


def test_failures_fall_where_the_report_was_silent(output):
    out, working = output
    by_report = pd.read_csv(working / "failures_58_by_report.csv").set_index("report_said")
    silent, present = by_report.loc["not mentioned"], by_report.loc["present"]
    assert silent["expert_positives"] > 0 and silent["missed"] == silent["expert_positives"]
    assert present["expert_positives"] > 0 and present["missed"] == 0
    assert "Misses by what the REPORT said" in out


def test_subgroups_find_the_planted_weak_group(output):
    out, working = output
    sub = pd.read_csv(working / "subgroups_heldout.csv")
    sex = sub[sub["subgroup"] == "sex"].set_index("value")["auc"]
    assert sex["female"] > 0.9 and abs(sex["male"] - 0.5) < 0.1
    assert "compare the subgroups with EACH OTHER" in out


def test_meta_csv_from_08_replaces_reading_headers(tmp_path):
    root, working = tmp_path / "mount", tmp_path / "working"
    root.mkdir(); working.mkdir()
    make_mount(root, n=100, meta_csv=True)                         # no DICOM files at all
    result = run(root, working)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "header facts: from 08-meta/meta.csv" in result.stdout


def test_two_runs_for_one_fold_are_refused(tmp_path):
    root, working = tmp_path / "mount", tmp_path / "working"
    root.mkdir(); working.mkdir()
    make_mount(root, n=100, meta_csv=True, duplicate_fold=True)
    result = run(root, working)
    assert result.returncode != 0 and "More than one oof_fold<k>.csv for the same fold" in result.stderr
