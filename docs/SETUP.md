# Setup

## Local environment

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

`requirements.txt` carries lower bounds rather than pins. Before a winning
submission you will need an exact environment (see Winner's obligations in
`docs/COMPETITION.md`), so freeze it then:

```bash
./.venv/bin/pip freeze > requirements-lock.txt
```

## Getting the data

Join the competition first, accept the rules, then:

```bash
pip install kaggle          # credentials in ~/.kaggle/kaggle.json
mkdir -p data
kaggle competitions download -c rsna-knee-abnormality-detection -p data/
unzip data/rsna-knee-abnormality-detection.zip -d data/rsna-knee-abnormality-detection/
```

`src/config.data_dir()` resolves to `/kaggle/input/<competition>` when running on
Kaggle and `data/<competition>` locally, so nothing needs changing between them.

Expect this to be large. Check free disk before starting, and do not put it
anywhere that syncs to a cloud drive: rule 2.4.b prohibits making the data
available to anyone not participating.

## Working without the data

The synthetic generator exists so the pipeline can be developed and tested
before the download finishes, and regression-tested afterwards:

```bash
./.venv/bin/python scripts/make_synthetic_data.py --studies 120
./.venv/bin/python -m pytest tests/ -q
```

It plants a bright blob per positive label at a label-specific slice and
position. A correctly wired pipeline learns it; a broken one sits at chance. The
scores mean nothing about the real task.

## Submitting

1. Train folds locally, producing `outputs/fold*.pt`.
2. Upload `outputs/` as a private Kaggle Dataset named `rsna-knee-weights`.
3. Upload `src/` as a Kaggle Dataset named `rsna-knee-code` (or paste it into a
   notebook utility script).
4. `./.venv/bin/python scripts/build_notebook.py`, then upload
   `notebooks/submission.ipynb`.
5. Attach both datasets to the notebook, disable internet, run, submit.

Submit a trivial version of this path early. The failures it exposes - wrong
slug, wrong id column spelling, a runtime that does not fit in nine hours - all
happen at submission, not while testing locally.
