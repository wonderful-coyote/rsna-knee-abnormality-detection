# RSNA Knee Abnormality Detection

Solo entry to the RSNA 2026 Knee Abnormality Detection AI Challenge on Kaggle:
twelve findings predicted from knee MRI, learned almost entirely from
multilingual radiology reports. **The competition ended in October 2026.**

## Final result

| | |
|---|---|
| **Private leaderboard** | **0.901** macro AUC-ROC |
| Public leaderboard | 0.919 |
| Final rank | 4,035 of 6,425 |
| Team | Solo, Kaggle user `wizisaakakins` |
| Submissions | 9 |

- **Kaggle write-up:** [Private 0.901, public 0.919](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/writeups/private-0-901-public-0-919-report-labels-2-5-d).
  A copy is in [`docs/SOLUTION_WRITEUP.md`](docs/SOLUTION_WRITEUP.md).
- **Every experiment, failures included:** [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## The problem

`train.csv` has 4,407 studies, and **only 58 carry the twelve labels**. The
other 4,349 have a free-text report instead, in roughly a dozen languages. The
test set has no reports, so they can teach the model but the submission must
work from images alone. That makes this weakly supervised learning. The 58 were
never trained on; they served only as a held-out yardstick.

## The solution

1. **Soft labels from reports.** Qwen3-8B, run inside Kaggle, read every
   training report and marked each finding *present*, *uncertain*, *absent* or
   *not mentioned*. Those four statuses became soft training targets (0.95,
   0.75, 0.02 and 0.10).
2. **2.5-D WindowNet.** Windows of three neighbouring slices, from two series in
   each of three planes, pass through a shared ConvNeXt-Tiny (ImageNet-22k) at
   336 px. Each finding has its own attention over the windows. Trained with
   five folds.
3. **Self-teaching (T9, the final entry).** The same network, retrained on half
   report label and half the first generation's (T6) held-out prediction. The
   submission averages its five folds.

| Model | AUC on the 58 | Public | Private |
|---|---|---|---|
| ResNet18 baseline, rule-based labels | 0.749 | 0.754 | 0.745 |
| The same model, Qwen3-8B labels | 0.874 | 0.886 | 0.874 |
| T6: WindowNet, five folds | 0.901 | 0.916 | 0.897 |
| **T9: T6 + self-teaching, five folds** | **0.904** | **0.919** | **0.901** |

Changing only the labels, from rules to the language model, was the largest
single gain in the project. The 58 are a small development panel with a standard
error of about 0.02, not an independent test set.

## Running it

The pipeline runs on Kaggle, where the 569 GB of competition data is mounted
read-only, so nothing is downloaded. Each script in `kaggle/` is self-contained:
paste it into a single notebook cell. The header of each script lists the inputs
to attach and the accelerator and internet settings.

| Step | Script | Does |
|---|---|---|
| 1 | `kaggle/labels_llm.py` | Reads the reports with Qwen3 and writes the label statuses |
| 2 | `kaggle/preprocess_images.py` | Selects series, orders and crops slices, writes image caches |
| 3 | `kaggle/train_windows.py` | Trains WindowNet, with optional self-teaching |
| 4 | `kaggle/make_submission.py` | Averages the folds and writes `submission.csv`, internet off |

The scripts hold their last-used settings, not the final entry's. For example,
`labels_llm.py` is set to Qwen3-14B and `train_windows.py` to `TEACHER_WEIGHT = 0`;
the T9 entry used Qwen3-8B labels and `TEACHER_WEIGHT = 0.5`.
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) records the version and settings
behind each result. Trained weights are not included in this repo.

To run the tests locally, with synthetic data only (Python 3.10 or newer, because
the tests need pydicom 3):

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt pytest "pydicom>=3" \
    opencv-python-headless torchvision
./.venv/bin/python scripts/make_synthetic_data.py   # for the end-to-end tests
./.venv/bin/python -m pytest tests/ -q
```

## Layout

```
kaggle/         the pipeline behind the results
  labels_llm.py           report reader (Qwen3)
  labels_from_reports.py  earlier rule-based report reader
  preprocess_images.py    DICOM series to cached arrays
  train_windows.py        WindowNet training (T6, T9)
  train_image_model.py    earlier ResNet18 / DINOv2 training
  make_submission.py      inference and ensembling
  01_ to 10_*.py          data exploration, diagnostics and paper analyses
src/            an earlier library version of the pipeline, not used for the entry
notebooks/      sources for that library's Kaggle notebooks (.ipynb are generated)
resources/      multilingual finding lexicon for the library's rule-based reader
scripts/        synthetic data generator, lexicon and notebook builders
tests/          tests for both pipelines, on synthetic images
docs/           data notes, experiment ledger, write-up and full build guide
```

Start with [`docs/DATA.md`](docs/DATA.md) for what the data looks like and
[`docs/UNDERSTANDING_THE_BUILD.md`](docs/UNDERSTANDING_THE_BUILD.md) for every
decision and the alternative it beat.

## Design notes

**Silence is not absence.** A report that never mentions a finding is weaker
evidence than one that denies it, so the two get different targets.

**Attention per finding, not averaging.** A finding may be visible on only a few
slices. Mean pooling dilutes that evidence, and a single shared attention makes
findings compete for the same windows.

**The metric weights all twelve findings equally.** Prevalence does not, so the
loss uses a per-finding positive weight, clamped to 1-10.

**Slice order comes from the slice geometry.** Sorting by the z coordinate only
works for axial series; most of this data is sagittal or coronal.

**Checkpoints carry their own architecture settings,** and the submission
recomputes each model's score on the 58 to check that inference matches
training.

**No internet at submission time.** Weights come from attached Kaggle datasets.

## Data and copyright

Competition data is not distributed here; get it from Kaggle under the
competition's rules. Third-party components keep their own licences. The code
and documentation are all rights reserved: see [`COPYRIGHT.md`](COPYRIGHT.md).
