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
| Submission notebook | Template written, never executed on Kaggle |
| **`data.load_study_volume`** | **Not implemented - this is the adapter point** |
| Label names | **Inferred, not confirmed against train.csv** |

The two gaps are the same gap: kaggle.com was unreachable from the environment
that built this, so the real data layout and schema could not be inspected.
Everything that depends on them is isolated behind `load_study_volume` and
`config.resolve_labels` rather than guessed at and scattered.

## Quickstart

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# Generate synthetic data and prove the pipeline runs, before any download
./.venv/bin/python scripts/make_synthetic_data.py
./.venv/bin/python -m pytest tests/ -q

# Once the real data is in data/rsna-knee-abnormality-detection/
./.venv/bin/python -m src.train --fold 0
./.venv/bin/python -m src.predict

# Rebuild the Kaggle notebook after editing notebooks/submission.py
./.venv/bin/python scripts/build_notebook.py
```

## First four things to do

1. **Join the competition and accept the rules** before 15 October. Verify your
   phone number: code competitions will not accept notebook submissions without
   it. Entry is the hard gate; nothing else in this repo matters if it is missed.
2. **Open the Data tab and write `load_study_volume`** (`src/data.py`). It is
   the only function that needs the real layout. Everything downstream takes a
   plain `(slices, height, width)` float32 array.
3. **Run `config.resolve_labels(train_df)`** and replace `INFERRED_LABELS` with
   what it returns. It raises if the count is not twelve, which is the failure
   you want early rather than after a training run.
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
  train.py      training loop, checkpointing
  predict.py    ensembling, submission writing, sample alignment
tests/          unit tests plus a synthetic end-to-end smoke test
notebooks/      submission.py is the source; the .ipynb is generated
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
