# Setup

There are two ways to work on this. **Read the first one.** The second is only
worth it if you have both the bandwidth and the disk to spare.

---

# 1. Kaggle-native (recommended, and what this repo is built for)

**You never download the data.** Kaggle mounts it read-only inside the notebook
container at `/kaggle/input/<competition-slug>`, on the same machine as the GPU
it lends you. The bytes never cross your connection and never touch your disk.
This is how most competitors work, not a workaround for a slow link.

What you get, free:

| | |
|---|---|
| Competition data | Mounted read-only, no download, no local storage |
| GPU | Roughly 30 hours per week, resets Saturday 00:00 UTC |
| GPU session cap | **9 hours**, then the session ends |
| CPU session cap | 12 hours |
| Idle timeout | ~60 minutes on an interactive session |
| `/kaggle/working` | Writable, persisted as the notebook's output |

The 9-hour cap is the thing that shapes the workflow. Training has to be
resumable, which is why `train_fold` takes `resume_from` and `time_budget_s`
and writes `last_fold<N>.pt` with optimiser and scheduler state every epoch.

## The loop

**Step 1 - reconnaissance.** New notebook, CPU, attach the competition data,
paste `notebooks/explore_data.py` (or upload the built `.ipynb`). Run it.

It is self-contained, so nothing needs uploading first. It reports the file
tree, every CSV's columns, the real label names and their prevalence, whether
reports exist at test time, one study's DICOM tags, and how much series length
varies. It writes nothing and costs no GPU quota.

The JSON it prints at the end is what turns `load_study_volume` from a guess
into an implementation.

**Step 2 - upload this repo as a Dataset.** Datasets > New Dataset, upload
`src/`, name it `rsna-knee-code`. It was kept **private** during the
competition, because rule 3.6 restricted code sharing. This repo is now public,
but a public Kaggle Dataset would still be a separate decision to publish there.

Re-upload a new version whenever `src/` changes.

**Step 3 - train.** New notebook, **GPU**, attach the competition data and
`rsna-knee-code`. Paste `notebooks/train_kaggle.py`. Fill in `IMAGE_ROOT` and
`load_volume` from what step 1 told you.

It probes one study first and prints the shapes, which is the cheap way to
catch a wrong path before spending quota on it. Then it trains to
`TIME_BUDGET_MIN` (480 by default, under the 540-minute cap) and stops cleanly.

**Step 4 - carry the checkpoint forward.** Save Version (Save & Run All). When
it finishes, its output holds `last_fold<N>.pt`. Create a Dataset from that
output called `rsna-knee-checkpoints`.

Next session, attach that Dataset too. The notebook copies it into
`/kaggle/working` and resumes at the right epoch with optimiser state intact.
Repeat until the fold finishes.

> Resuming from weights alone would reset Adam's moments and the LR schedule.
> That shows up as a loss spike and a worse final model, and looks like a
> modelling problem rather than the bug it is. `last_fold<N>.pt` carries all
> three, and `tests/test_smoke_pipeline.py` checks that it does.

**Step 5 - submit.** New notebook, attach the competition data,
`rsna-knee-code`, and your weights Dataset. Paste `notebooks/submission.py`.
**Internet off.** Run, then Submit.

## Quota arithmetic

Five folds at 8 hours each is 40 GPU-hours: more than one week's quota. Plan
for it rather than discovering it in October:

- Train **fewer folds**. Three is usually enough to see whether an idea works,
  and a single fold is enough to compare two ideas against each other.
- Train **smaller first**. Settle `IMAGE_SIZE` and `N_SLICES` on a subset
  before committing a full run. Most ideas die at low resolution just as
  clearly as at high.
- Remember the **efficiency track**: $18,000 for performance combined with
  practical runtime. A model you can afford to train is closer to that prize
  than to the main leaderboard, and you are optimising for it either way.

---

# 2. Local, with the data downloaded

Only if you have the bandwidth and the disk.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

pip install kaggle          # credentials in ~/.kaggle/kaggle.json
kaggle competitions download -c rsna-knee-abnormality-detection -p data/
unzip data/*.zip -d data/rsna-knee-abnormality-detection/

./.venv/bin/python -m src.train --fold 0 --time-budget-min 480
./.venv/bin/python -m src.predict
```

`src/config.data_dir()` resolves to `/kaggle/input/<competition>` on Kaggle and
`data/<competition>` locally, so no code changes between the two.

Do not put the data anywhere that syncs to a cloud drive. Rule 2.4.b prohibits
making it available to anyone not participating, and a shared Drive folder does
exactly that.

---

# Working with no data at all

The synthetic generator exists so the pipeline can be developed and tested
before you have touched the real thing, and regression-tested afterwards:

```bash
./.venv/bin/python scripts/make_synthetic_data.py --studies 120
./.venv/bin/python -m pytest tests/ -q
```

It plants a bright blob per positive label at a label-specific slice and
position. A correctly wired pipeline learns it; a broken one sits at chance.
The scores say nothing about the real task.

# Rebuilding the notebooks

```bash
./.venv/bin/python scripts/build_notebook.py              # all
./.venv/bin/python scripts/build_notebook.py explore_data # one
```

The `.py` files are the source of truth and the `.ipynb` are generated and
gitignored. Edit the `.py`.
