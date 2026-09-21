# Deriving labels from the reports

4,407 studies, 58 labels, 4,349 free-text multilingual reports. The reports are
the only available supervision for the rest, so turning them into targets is
the competition, not a preprocessing step.

The design is two independent extractors and hand review only where they
disagree. Neither extractor is trusted on its own. Agreement is cheap
confidence; disagreement is where attention is worth spending.

## Run it

`notebooks/extract_labels.py`, on Kaggle, **CPU**. Stage 1 and 2 need nothing
but the data. Stage 3 needs internet on and an API key in Kaggle Secrets.

```
1  rules extractor             free, offline, seconds
2  score rules against the 58  free
3  model extractor             Batch API, ~an hour, ~$15
4  score the model against 58  free
5  disagreement CLUSTERS       read before reviewing anything by hand
6  review queue + consensus    the output that feeds training
```

## The rules extractor

`src/reports/rules.py`, driven by `resources/lexicon/findings.csv` (325 terms,
seven languages). Every label carries the span that produced it, so a wrong
label is debuggable.

Three things it has to get right, all of which fail silently:

**Section scoping** (`sections.py`). A referring question is not a finding. A
Dutch report in this corpus names a suspected meniscal tear in its diagnostic
question and then reports nothing at all under "Bevindingen:". Reading the
whole document labels a tear the radiologist never described. Only findings and
impression are read; indication, history and technique are excluded. A report
with no extractable content returns twelve **unknowns**, not twelve negatives.

**Negation** (`negation.py`). Radiologists state absences explicitly, so the
words naming a finding appear as often in reports where it is absent. Scope
runs forward from a cue to the first terminator, up to 120 characters, because
"sin caracteres propios de rotura" puts four words between the two and list
negations ("ni ... ni ...") run longer. Pseudo-negations are matched first:
"no se puede descartar" contains a negator and asserts the opposite.

**Word boundaries.** Every cue and term is matched with `(?<!\w)` and `(?!\w)`.
Without both, "sin" matches inside "sinovitis" and "no" inside "nodular", and
the rule disables itself on exactly the reports it was written for. A rule that
silently stops firing is indistinguishable from a finding that is never
present. There is a test asserting no cue fires in "Sinovitis moderada. Lesion
nodular."

**Pairing is sentence-scoped.** "Rotura de menisco interno. Menisco lateral de
senal conservada." puts the tear and the lateral meniscus within sixty
characters of each other; a character-window pairing labels a lateral tear the
report denies.

## The model extractor

`src/reports/llm.py`. One Batch API request per report, structured output,
twelve verdicts in {present, absent, not_mentioned}, plus language and a
has-findings flag.

`absent` and `not_mentioned` are kept apart deliberately. Collapsing them
throws away the distinction between "the radiologist said no" and "the
radiologist did not look", and those should not train the model identically.

Batch rather than live: 4,349 reports is the definition of a bulk
non-latency-sensitive job, and batches run at half price. Measured estimate:
**~3.2M input and ~0.5M output tokens, about $29 standard, ~$15 on Batch.**

Run `SAMPLE = 25` first. Confirm the verdicts look sane and the cost matches
before committing all 4,349.

### Rules compliance

External tools are permitted under 2.6.b provided they are "reasonably
accessible to all" at "minimal cost"; the rules name a small LLM subscription
as an acceptable example, and $15 is far below a prize. Two obligations if you
win: identify the tool and how to procure it (2.8.a.a), and ship the derived
labels with the training code so the result reproduces.
`llm.write_manifest` writes `label_source.json` with the model, the prompt and
the schema. Keep it beside the labels.

This runs once, offline, in a training-side notebook. **The submission notebook
never calls an API** - internet is disabled there and the labels are already
baked into the trained weights.

## Reading the output

**Clusters first** (`disagreement_clusters.csv`). Scattered disagreements are
judgement calls. A cluster concentrated in one language on one finding is a
missing lexicon entry, fixable in a line of CSV. In a dry run, fifty Turkish
reports disagreed on Synovitis and Effusion in the same direction, which is not
fifty decisions, it is two missing rows. Fix the lexicon, re-run, and the queue
collapses before anyone reviews a study by hand.

**Then the agreement report** against the 58. Read disagreements there as
DEFINITION mismatches before assuming they are bugs: those 58 studies are the
only statement of where RSNA drew each line, and whether partial-thickness
chondral loss counts as OA is not something you can infer from anywhere else.

At n=58, with MCL carrying 9 positives, every rate has a confidence interval
wide enough to drive through. The summary prints counts beside rates for that
reason, and explicitly names any label whose F1 is undefined while it is still
making errors - a label with false positives and no true positives otherwise
drops out of the macro mean and reads as a clean sheet.

**Then the review queue** (`review_queue.csv`), with report text attached. Fill
the `decision` column with 0 or 1 and pass it back to `consensus_labels`.

## The consensus targets

Two files, on purpose:

- `labels_consensus_model.csv` - disagreements resolved to the model. Full
  coverage, accepts the label noise.
- `labels_consensus_drop.csv` - disagreements left NaN. Less coverage, cleaner
  targets.

Train both. The gap between them tells you what the disagreements were actually
worth, which is a cheaper experiment than arguing about it.

## What this cannot fix

Label noise is the ceiling. Two lossy steps stack: reports to labels, then
labels to an image model, and the image model cannot be more right than its
targets. This pipeline narrows the first step and measures it; it does not
remove it.

The reports are also **training-only** - `test.csv` has no report column - so
none of this is available at inference. It exists solely to produce targets.
