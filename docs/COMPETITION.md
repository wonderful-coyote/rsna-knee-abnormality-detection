# RSNA Knee Abnormality Detection - the facts that constrain the build

Sponsor: Radiological Society of North America, 820 Jorie Blvd #200, Oak Brook, IL 60523.
Hosted on Kaggle.

> **Slug discrepancy, unresolved.** The rules document gives the competition
> website as `.../competitions/rsna-knee-abnormalities-detection` (plural) and
> the title as "RSNA Knee Abnormalities Detection". Kaggle's own page URL and
> every secondary source give `rsna-knee-abnormality-detection` (singular).
> This repo uses the singular. Confirm which one resolves and fix
> `config.COMPETITION` if it is the other, because `/kaggle/input/<slug>` is
> built from it and a wrong slug fails at submission time, not locally.

## Task

Predict twelve binary findings per knee MRI study. Training data is 5,000+ knee
MRI exams with associated radiology reports in roughly a dozen languages, drawn
from 16 sites worldwide.

The twelve findings, per RSNA's description: ligaments, menisci, three
compartments of osteoarthritis, effusion, synovitis, Baker's cyst, contusion,
fracture.

**The exact label column names are not confirmed in this repo** (kaggle.com was
unreachable when it was scaffolded). `config.INFERRED_LABELS` is a reasoned
decomposition, not the real schema. `config.resolve_labels()` reads the true
columns off train.csv and raises if the count is not twelve. Trust that, not the
constant.

## From the Data tab (pasted by the owner, 29 Sep 2026)

- **About 1,300 test studies**, of which the public leaderboard scores roughly
  30% (about 400). The public score is therefore noisy at the 0.01 level.
- **Prevalence is not guaranteed to be the same** across training, public and
  private sets. AUC depends only on ranking, so this matters little to the
  metric, but tuning to the public board is riskier than usual.
- **Every DICOM is stripped to an allowlisted set of 86 metadata tags.** Which
  tags survive (age? sex?) is measured by `kaggle/08_meta_and_stack.py`.
- Transfer syntaxes are mixed: uncompressed Explicit and Implicit VR Little
  Endian, JPEG Lossless, JPEG 2000.
- The Data tab says **nothing** about who made the expert labels or how
  borderline findings were graded. A competitor's write-up claims two MSK
  radiologists plus an adjudicator with severity thresholds, "on the fence"
  graded negative; that claim is unverified (guide Section 15.7).

## From the challenge acknowledgements (pasted by the owner, 25 Oct 2026)

- **Contributing institutions: 22** (19 data contributors plus 3 "additional
  sites") in 18 countries and regions on five continents. This does not match
  the "16 sites" in the task description above; which institutions are in the
  training set, and how many studies each contributed, is not stated.
- **Annotators: 19 musculoskeletal radiologists**, recruited through the
  Society of Skeletal Radiology and the International Skeletal Society.
- **Report and image QC reviewers: 26.** Curators: one at Unity Health Toronto
  and one at RSNA.
- Still **not** stated: how many annotators read each study, how disagreements
  were resolved, the grading criteria per finding, or how the test set was
  labelled. These are the open questions for informatics@rsna.org.

## Metric

Macro-averaged AUC-ROC. **All twelve labels are weighted equally.**

This drives everything. A finding present in 2% of studies is worth exactly as
much as one present in 40%, so an unweighted loss that concentrates capacity on
common findings leaves a large fraction of the score on the table. See
`compute_pos_weight` in `src/dataset.py`.

## Timeline

| Milestone | Date |
|---|---|
| Start | 30 July 2026 |
| **Entry deadline** (join + accept rules) | **15 October 2026** |
| Team merger deadline | 15 October 2026 (confirm on the Timeline page) |
| **Final submission deadline** | **22 October 2026** |
| Winners' code/documentation due | 5 November 2026 |
| Winners announced / RSNA 2026 | November / 29 Nov - 3 Dec, Chicago |

The rules state the Timeline page is authoritative and dates may change. Check it.

## Prizes - $77,000 total

| Main leaderboard | | Efficiency track | |
|---|---|---|---|
| 1st | $9,000 | 1st | $7,000 |
| 2nd | $7,000 | 2nd | $6,000 |
| 3rd | $6,500 | 3rd | $5,000 |
| 4th | $6,000 | | |
| 5th | $5,500 | | |
| 6th-10th | $5,000 each | | |

The efficiency track is $18,000 across three places and rewards predictive
performance combined with practical runtime. It is a separate ranking, so a
model that is merely good but genuinely cheap can pay more than a marginal
leaderboard place.

## Rules that change how you build

**Submissions.** Five per day. Two final submissions selected for judging.
Maximum team size five; you may join only one team.

**Code sharing (3.6).** Private sharing of competition code outside your team is
prohibited and is grounds for disqualification. Public sharing is permitted only
on Kaggle.com forums or notebooks, where it is deemed licensed under an
OSI-approved license. **This repo is therefore private.** Making it public would
be sharing competition code off-platform. Do not add collaborators who are not
on the Kaggle team.

**Competition data (2.4.b).** You may not transmit, duplicate, publish or
redistribute the data to anyone not participating. `data/` is gitignored and
must stay that way. Never commit a DICOM, a derived volume, or a CSV containing
competition rows.

Data use is otherwise permissive here: commercial and academic research are both
allowed, subject to the RSNA MIRA license at http://rsna.org/mira-license.

**External data and models (2.6).** Allowed, provided they are publicly
available and equally accessible to all participants at no or minimal cost.
Pretrained weights are fine under this. Anything costing more than a prize is
explicitly unreasonable.

**Open source (3.6.c).** Any open source code used in the model must be under an
OSI-approved license that does not limit commercial use. Check before adding a
dependency.

**Winner license (2.5).** Winning submissions and the source code that generated
them must be licensed CC-BY-NC 4.0. Note the asymmetry: your dependencies must
permit commercial use, while your winning submission is licensed
non-commercially.

**No hand labelling (3.4.b).** Submissions may not use hand labelling or human
prediction of the validation or test records.

**Eligibility (3.1).** Registered Kaggle account, 18+, not resident in Crimea,
DNR, LNR, Cuba, Iran or North Korea, not subject to US export controls or
sanctions. Open worldwide otherwise.

## Winner's obligations - build for these from day one

If you win, within the deadline you must deliver:

- training code **and** inference code
- model weights, published as a **public Kaggle Dataset** linked to the
  inference notebook
- a `requirements.txt` plus either the corresponding Kaggle image or a
  Dockerfile that builds the environment
- documentation following Kaggle's Winning Model Documentation Guidelines,
  detailed enough that someone can reproduce the approach by reading it:
  architecture, preprocessing, loss, training details, hyperparameters
- a link to a code repository with complete instructions
- possibly a recorded call discussing the results

This is why the repo is split into `src/` modules rather than living in a
notebook, why checkpoints carry their own architecture and preprocessing
settings, and why `requirements.txt` is pinned by lower bound. Retrofitting
reproducibility after a win, under a two-week clock, is the avoidable version of
this problem.
