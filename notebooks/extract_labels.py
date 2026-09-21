# ---------------------------------------------------------------------------
# Deriving training labels from the reports. CPU only - no GPU quota spent.
#
# train.csv has 4,407 studies and 58 labels. This notebook turns the other
# 4,349 free-text multilingual reports into targets, by running two independent
# extractors and reviewing only where they disagree.
#
# Stages, in order. Stage 1 needs nothing but the data; stop there if you have
# no API key yet and the agreement report is still worth reading.
#
#   1  rules extractor            free, offline, seconds
#   2  score rules against the 58 free
#   3  model extractor            Batch API, internet ON, ~an hour, tens of dollars
#   4  score the model against 58 free
#   5  disagreement CLUSTERS      read this before reviewing anything by hand
#   6  review queue + consensus   the output that feeds training
#
# Internet must be ON for stage 3 (Settings -> Internet). This is a training-
# side notebook; the submission notebook never calls an API.
# ---------------------------------------------------------------------------

# %% [markdown]
# # Report label derivation
#
# Two extractors, one review queue. The point is not that either extractor is
# right, it is that where they agree you can move on, and where they disagree
# is where your attention is worth something.

# %%
import os
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path("/kaggle/input/rsna-knee-code")
if CODE_DIR.exists():
    sys.path.insert(0, str(CODE_DIR))

from src import config  # noqa: E402
from src.reports import agreement  # noqa: E402
from src.reports.rules import RuleExtractor  # noqa: E402

WORKING = Path("/kaggle/working")
COMP = config.find_competition_dir()
if COMP is None:
    raise FileNotFoundError("competition data not attached")

train = pd.read_csv(COMP / "train.csv")
print(f"{len(train)} studies")
print(f"{int(train[list(config.LABELS)].notna().any(axis=1).sum())} carry labels")
print(f"{int(train['Report'].notna().sum())} carry a report")

# %% [markdown]
# ## Stage 1 - rules

# %%
extractor = RuleExtractor()
rules_labels = extractor.extract(train, report_column="Report")
rules_labels.to_csv(WORKING / "labels_rules.csv", index=False)

basis_counts = (
    rules_labels[[f"{label}__basis" for label in config.LABELS]]
    .apply(pd.Series.value_counts)
    .fillna(0)
    .astype(int)
)
print(basis_counts.to_string())

positives = {label: int(rules_labels[label].sum()) for label in config.LABELS}
print("\npositives per finding:")
for label, count in sorted(positives.items(), key=lambda kv: -kv[1]):
    print(f"  {label:20} {count:>5}  ({count / len(rules_labels):.1%})")

# %% [markdown]
# ## Stage 2 - score the rules against the 58
#
# Read disagreements here as DEFINITION mismatches before assuming they are
# bugs. These 58 studies are the only statement of where RSNA drew each line.

# %%
rules_report = agreement.agreement_vs_truth(rules_labels, train)
print(agreement.summarise(rules_report))
rules_report.to_csv(WORKING / "agreement_rules.csv", index=False)

# %% [markdown]
# ## Stage 3 - model extraction (Batch API)
#
# Needs internet ON and an API key in Kaggle Secrets as `ANTHROPIC_API_KEY`.
# Add-ons -> Secrets. Skip this cell to stop at rules only.

# %%
RUN_MODEL = True

if RUN_MODEL:
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["ANTHROPIC_API_KEY"] = UserSecretsClient().get_secret("ANTHROPIC_API_KEY")
    except Exception as exc:
        print(f"no Kaggle secret ({exc}); relying on the environment")

    from src.reports import llm

    # Start with a small slice. Confirm the verdicts look sane and the cost is
    # what you expect BEFORE committing all 4,349.
    SAMPLE = 25  # set to None for the full run
    subset = train if SAMPLE is None else train.head(SAMPLE)

    requests, id_map = llm.build_batch(subset, report_column="Report")
    print(f"submitting {len(requests)} reports to {llm.MODEL}")

    batch = llm.submit(requests)
    llm.wait(batch.id)

    extractions = llm.collect(batch.id, id_map)
    model_labels = llm.to_frame(extractions)
    model_labels.to_csv(WORKING / "labels_model.csv", index=False)
    llm.write_manifest(WORKING / "label_source.json", batch.id, len(requests))

    print(model_labels["language"].value_counts(dropna=False).to_string())
    errors = model_labels["error"].notna().sum()
    if errors:
        print(f"\n{errors} requests failed - resubmit those custom_ids")
else:
    model_labels = pd.read_csv(WORKING / "labels_model.csv")

# %% [markdown]
# ## Stage 4 - score the model against the 58

# %%
model_report = agreement.agreement_vs_truth(model_labels, train)
print(agreement.summarise(model_report))
model_report.to_csv(WORKING / "agreement_model.csv", index=False)

comparison = rules_report.merge(
    model_report, on="label", suffixes=("_rules", "_model")
)[["label", "n_rules", "f1_rules", "f1_model", "n_unscored_rules", "n_unscored_model"]]
print("\n" + comparison.to_string(index=False))

# %% [markdown]
# ## Stage 5 - clusters. READ THIS BEFORE REVIEWING ANYTHING
#
# A cluster of hundreds of disagreements on one language and one finding is a
# missing lexicon entry, fixable in a line of CSV. Fix those and re-run: the
# queue collapses before anyone reviews a study by hand.

# %%
queue = agreement.disagreements(rules_labels, model_labels)
print(f"{len(queue)} disagreements over {len(model_labels)} studies x 12 findings")

if not queue.empty:
    print(f"\nby kind:\n{queue['kind'].value_counts().to_string()}")
    clusters = agreement.cluster_disagreements(queue)
    clusters.to_csv(WORKING / "disagreement_clusters.csv", index=False)
    print(f"\ntop clusters:\n{clusters.head(20).to_string(index=False)}")

# %% [markdown]
# ## Stage 6 - review queue and consensus targets

# %%
review = agreement.build_review_queue(rules_labels, model_labels, train)
review.to_csv(WORKING / "review_queue.csv", index=False)
print(f"review queue: {len(review)} rows -> review_queue.csv")
print("Fill the `decision` column with 0 or 1, re-upload, and pass it below.")

# Two versions on purpose. "drop" keeps label noise out of the targets at the
# cost of coverage; "model" keeps coverage and accepts the noise. Train both
# and let the gap tell you what the disagreements were actually worth.
for mode in ("model", "drop"):
    consensus = agreement.consensus_labels(rules_labels, model_labels, on_disagreement=mode)
    path = WORKING / f"labels_consensus_{mode}.csv"
    consensus.to_csv(path, index=False)
    coverage = consensus[list(config.LABELS)].notna().mean().mean()
    print(f"  {mode:6} -> {path.name}  mean label coverage {coverage:.1%}")

# %%
for path in sorted(WORKING.glob("*.csv")) + sorted(WORKING.glob("*.json")):
    print(f"  {path.name}  {path.stat().st_size / 1e3:.1f} KB")
print("\nSave Version, then create a Dataset from the output so training can attach it.")
