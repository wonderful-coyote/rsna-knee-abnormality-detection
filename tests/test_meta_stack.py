"""kaggle/08_meta_and_stack.py: header facts and the second-stage (stacking) check.

A synthetic mount with one DICOM header per study, report labels, and T6-style
held-out predictions built so that the answer is known: age predicts Medial OA,
and the Synovitis predictions carry no signal while the Effusion predictions
carry Synovitis' signal (the two findings travel together here), so a stacker
that sees all twelve findings must rank Synovitis better than T6's own head.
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

SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "08_meta_and_stack.py"
ID = "StudyInstanceUID"
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def write_header(path, age, sex, patient=""):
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
    ds.PatientAge = age
    if patient:
        ds.PatientID = patient
    ds.PatientSex = sex
    ds.MagneticFieldStrength = 1.5
    ds.Manufacturer = "ACME"
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def make_mount(root, n=400, n_gold=58, duplicate_fold=False):
    rng = np.random.default_rng(0)
    comp = root / "competitions" / "rsna"
    ids = [f"s{i}" for i in range(n)]
    gold_ids = [f"g{i}" for i in range(n_gold)]
    everyone = ids + gold_ids
    age = rng.uniform(20, 80, len(everyone))
    latent = rng.random((len(everyone), len(LABELS)))
    truth = (latent < 0.4).astype(float)
    truth[:, LABELS.index("Medial OA")] = (age + rng.normal(0, 8, len(everyone)) > 55).astype(float)
    truth[:, LABELS.index("Synovitis")] = truth[:, LABELS.index("Effusion")]      # they travel together
    rows, series = [], []
    for k, study in enumerate(everyone):
        gold = study.startswith("g")
        rows.append({ID: study, "Report": "text",
                     **{label: truth[k, j] if gold else np.nan for j, label in enumerate(LABELS)}})
        series.append({ID: study, "SeriesInstanceUID": f"{study}.1", "Fluid_Sensitive": 1,
                       "Fat_Suppression": 1, "Anatomical_Plane": "Sagittal"})
        # One patient per study, except: s0 and s1 are one patient (folds 0 and 1),
        # and the first expert-labelled study shares a patient with s2.
        patient = {"s1": "P0", "g0": "P2"}.get(study, "P" + study[1:] if study.startswith("s") else "G" + study[1:])
        write_header(comp / "train_series" / study / f"{study}.1" / "1.dcm",
                     f"{int(age[k]):03d}Y", "F" if k % 2 else "M", patient)
    comp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(comp / "train.csv", index=False)
    pd.DataFrame(series).to_csv(comp / "train_series.csv", index=False)
    labels = root / "labels_llm"
    labels.mkdir()
    frame = pd.DataFrame({ID: everyone})
    for j, label in enumerate(LABELS):
        frame[f"{label}__basis"] = np.where(truth[:, j] == 1, "asserted", "denied")
    frame.to_csv(labels / "labels_llm.csv", index=False)
    # T6-like predictions: signal plus noise, except Synovitis' own head, which is pure noise.
    scores = truth + rng.normal(0, 0.6, truth.shape)
    scores[:, LABELS.index("Synovitis")] = rng.normal(0, 1, len(everyone))
    probs = 1 / (1 + np.exp(-scores))
    fold_of = np.arange(n) % 5
    for fold in range(5):
        folder = root / ("knee-model-t6-fold0" if fold == 0 else "knee-model-t6-folds1-4")
        folder.mkdir(exist_ok=True)
        pick = np.where(fold_of == fold)[0]
        pd.DataFrame({ID: [ids[i] for i in pick], **{label: probs[pick, j] for j, label in enumerate(LABELS)},
                      "fold": fold}).to_csv(folder / f"oof_fold{fold}.csv", index=False)
        pd.DataFrame({ID: gold_ids, **{label: probs[n:, j] for j, label in enumerate(LABELS)},
                      "fold": fold}).to_csv(folder / f"real_fold{fold}.csv", index=False)
    if duplicate_fold:
        other = root / "knee-model-t7-fold0"
        other.mkdir()
        (root / "knee-model-t6-fold0" / "oof_fold0.csv").rename(other / "oof_fold0.csv")
        pd.read_csv(other / "oof_fold0.csv").to_csv(root / "knee-model-t6-fold0" / "oof_fold0.csv", index=False)


def run(root, working):
    return subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=600,
                          env={**os.environ, "KNEE_INPUT_ROOT": str(root), "KNEE_WORKING": str(working)})


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    root = tmp_path_factory.mktemp("mount")
    working = tmp_path_factory.mktemp("working")
    make_mount(root)
    result = run(root, working)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout, working


def test_prints_its_version_first(output):
    assert output[0].startswith("08_meta_and_stack.py  v2")


def test_patients_with_several_studies_are_counted_without_printing_ids(output):
    out, working = output
    assert "PatientID usable in 458 of 458 studies" in out
    assert "456 distinct patients; 2 have 2+ studies (4 studies); largest group 2" in out
    assert "of the 58 expert-labelled studies, 1 share a patient with a report-labelled study" in out
    assert "patients whose studies sit in DIFFERENT folds: 1" in out
    assert "P0" not in out and "P2" not in out
    assert "patient_id" in pd.read_csv(working / "meta.csv").columns


def test_lists_the_surviving_tags_and_reads_age_and_sex(output):
    out, working = output
    assert "458 headers read, 0 unreadable" in out
    assert re.search(r"PatientAge\s+in\s+100\.0% of studies", out)
    assert re.search(r"BodyPartExamined\s+in\s+0\.0% of studies", out)
    assert "usable values: age 100.0%, sex 100.0%, field strength 100.0%" in out
    meta = pd.read_csv(working / "meta.csv")
    assert len(meta) == 458 and meta["age"].between(20, 80).all() and set(meta["sex"]) == {"F", "M"}


def test_age_alone_is_scored_and_finds_the_planted_signal(output):
    out, _ = output
    line = next(l for l in out.splitlines() if l.strip().startswith("Medial OA") and "PART" not in l)
    derived, real = map(float, line.split()[-2:])
    assert derived > 0.8 and real > 0.7                    # age was planted as the OA signal
    acl = next(l for l in out.splitlines() if l.strip().startswith("ACL "))
    assert abs(float(acl.split()[-2]) - 0.5) < 0.1          # and nothing else


def test_the_stacker_recovers_a_finding_its_own_head_missed(output):
    out, _ = output
    assert "T6 held-out predictions: 400 studies in folds [0, 1, 2, 3, 4]" in out
    assert "predictions on the 58 from 5 fold model(s)" in out
    block = out.split("  cross-finding\n")[1].split("VERDICT")[0]
    gain = float(re.search(r"stacked [\d.]+\s+gain ([+-][\d.]+)", block).group(1))
    assert gain > 0.02                                      # Synovitis read off Effusion
    synovitis = float(re.search(r"Synoviti ([+-][\d.]+)", block).group(1))
    assert synovitis > 0.2
    assert "VERDICT: PASS" in out.split("  cross-finding\n")[1]


def test_parse_age_reads_dicom_age_strings():
    namespace = {"re": re, "np": np}
    exec(re.search(r"def parse_age\(.*?\n\n\n", SCRIPT.read_text(), re.S).group(0), namespace)
    parse = namespace["parse_age"]
    assert parse("045Y") == 45 and parse("006M") == 0.5 and parse(" 52Y ") == 52
    assert np.isnan(parse("")) and np.isnan(parse(None)) and np.isnan(parse("45"))


def test_two_runs_for_one_fold_are_refused(tmp_path):
    root = tmp_path / "mount"
    make_mount(root, n=60, n_gold=10, duplicate_fold=True)
    result = run(root, tmp_path)
    assert result.returncode != 0
    assert "More than one run's predictions for the same fold" in result.stderr


def test_folds_are_scored_separately_so_scale_differences_between_stackers_cost_nothing():
    # Two folds whose stackers ranked perfectly but on different scales: pooled
    # they interleave and lose AUC, fold by fold they are perfect.
    source = SCRIPT.read_text()
    namespace = {"np": np}
    for name in ("auc", "macro_auc", "by_group"):
        exec(re.search(rf"def {name}\(.*?\n\n\n", source, re.S).group(0), namespace)
    truth = np.array([[0], [1], [0], [1]], float)
    scores = np.array([[0.0], [1.0], [10.0], [11.0]])       # fold 1 sits on a higher scale
    groups = np.array([0, 0, 1, 1])
    assert namespace["macro_auc"](truth, scores)[0] == 0.75
    assert namespace["by_group"](truth, scores, groups) == 1.0
