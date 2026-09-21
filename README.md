# RSNA Knee Abnormality Detection

Working repo for the RSNA 2026 Knee Abnormality Detection AI Challenge on Kaggle.
$77,000 across a main leaderboard and a separate efficiency track.
**Entry deadline 15 October 2026, final submission 22 October 2026.**

Competition facts, rules and constraints: [`docs/COMPETITION.md`](docs/COMPETITION.md).

**Private by design.** Competition rule 3.6 prohibits sharing competition code
outside your Kaggle team; public sharing is allowed only on Kaggle's own forums.
Keep this repo private and limit collaborators to your registered team.

## Status

The pipeline is a scaffold, not a model. It runs end to end and is tested, but
it has never seen the real data.

| Piece | State |
|---|---|
| Macro AUC-ROC metric | Done, unit tested |
| Fold assignment (grouped, stratified) | Done, unit tested |
| Volume preprocessing | Done, unit tested |
| Model, training loop, inference, submission writer | Runs end to end on synthetic data |
| Checkpoint resume across sessions | Done, tested |
| Volume loading, real layout + series selection | Done, tested |
| Label names | Confirmed against the real train.csv |
| Recon notebook | Run on Kaggle; findings in [`docs/DATA.md`](docs/DATA.md) |
| Train / submit notebooks | Written, never executed on Kaggle |
| Report label derivation (rules + model + queue) | Built and tested; not yet run on the real reports |
| **Consensus targets for 4,349 studies** | **Open - run `notebooks/extract_labels.py`** |

**Read [`docs/DATA.md`](docs/DATA.md) before doing anything else.** The
reconnaissance run found that `train.csv` has 4,407 studies and **only 58 carry
labels**; the rest have a free-text multilingual `Report` and twelve NaNs. That
makes this a weakly supervised problem, and deriving targets from those reports
is the actual task, not a refinement of it.

## You do not need to download the data

Kaggle mounts the competition data read-only at `/kaggle/input/<slug>`, on the
same machine as the free GPU. The bytes never cross your connection and never
touch your disk. This repo is built for that workflow, not around it.

The cost is the **9-hour GPU session cap** (weekly quota around 30 hours), so
training is resumable by design: `train_fold` takes `resume_from` and
`time_budget_s`, stops cleanly before the cap, and writes `last_fold<N>.pt`
carrying optimiser and scheduler state. Full loop in
[`docs/SETUP.md`](docs/SETUP.md).

| Notebook | Where | Does |
|---|---|---|
| `notebooks/explore_data.py` | Kaggle, CPU | Reports the real layout, labels and prevalences. Self-contained - nothing to upload first |
| `notebooks/extract_labels.py` | Kaggle, CPU | Derives targets from the reports; review queue of disagreements only |
| `notebooks/train_kaggle.py` | Kaggle, GPU | Trains against the mount, resumes across sessions |
| `notebooks/submission.py` | Kaggle, internet off | Loads checkpoints, writes `submission.csv` |

## Quickstart (local, no data needed)

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# Prove the pipeline runs on synthetic data - no competition data required
./.venv/bin/python scripts/make_synthetic_data.py
./.venv/bin/python -m pytest tests/ -q

# Rebuild the Kaggle notebooks after editing their .py sources
./.venv/bin/python scripts/build_notebook.py
```

## First four things to do

1. **Join the competition and accept the rules** before 15 October. Verify your
   phone number: code competitions will not accept notebook submissions without
   it. Entry is the hard gate; nothing else in this repo matters if it is missed.
2. **Read [`docs/DATA.md`](docs/DATA.md).** 58 of 4,407 studies are labelled.
   Everything else follows from that.
3. **Run `notebooks/extract_labels.py`** (CPU). Two extractors, agreement
   scored against the 58, and a review queue of only the disagreements. See
   [`docs/LABEL_DERIVATION.md`](docs/LABEL_DERIVATION.md).
4. **Submit something trivial end to end** - even constant 0.5 predictions - to
   confirm the notebook path, the column spelling and the runtime budget all
   work. Do this in week one, not the week of the deadline.

## Layout

```
src/
  config.py     paths, label resolution, hyperparameters
  metrics.py    macro AUC-ROC, per-label breakdown
  data.py       tables, the volume adapter, preprocessing, fold assignment
  dataset.py    torch Dataset, positive-class weighting
  model.py      slice encoder -> attention pooling -> twelve sigmoid heads
  train.py      training loop, resumable checkpointing, time budget
  predict.py    ensembling, submission writing, sample alignment
  reports/      label derivation: sections, negation, rules, model, agreement
resources/      the multilingual finding lexicon (not competition data)
tests/          unit tests plus synthetic end-to-end and resume tests
notebooks/      the .py files are the source; the .ipynb are generated
scripts/        synthetic data generator, notebook builder
docs/           competition facts and rules that constrain the build
```

## Design notes

**Attention over slices, not averaging.** A finding may be visible on two slices
of a forty-slice stack. Mean pooling divides that evidence by the stack depth.
`AttentionPool` learns which slices matter, and its weights are worth logging as
a sanity check.

**The metric weights all twelve labels equally.** Prevalence does not. That gap
is where the score is: see `compute_pos_weight`.

**Checkpoints carry their own architecture and preprocessing.** Rebuilding a
model from `config` defaults at inference time is how a submission silently
mis-preprocesses or fails to load. The smoke test caught exactly this during
development.

**No internet at submission time.** No `pip install`, no `pretrained=True`, no
`torch.hub`. Weights come from an attached Kaggle Dataset.

**Never commit competition data.** Rule 2.4.b prohibits redistributing it.
`data/` is gitignored.

## Efficiency track is worth a serious look

$18,000 across three places, ranked on performance combined with runtime, judged
separately from the main board. With a late start, a smaller model that is
genuinely cheap to run can pay better than a marginal position in the top ten.
Worth deciding deliberately rather than by default.
