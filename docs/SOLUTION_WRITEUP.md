# Private 0.901: reports to labels, 2.5-D windows, and one round of self-teaching (public 0.919)

<!--
DRAFT for the Kaggle solution post. The competition has closed, so it can be
posted. Complete: private score and code line filled in.
It contains no competition data: no report text, no images, no label rows.
Every number below is an aggregate score we measured.
-->

Thanks to RSNA and the organisers for a dataset that is honest about how
medical labels really arrive: as free-text reports in many languages, with
only a handful of expert labels to check against. And thanks to the
competitors who published their repositories, audits and measurements during
the competition. Our model design comes from what they measured (credited
below). The code, weights and labels in our entry are our own.

**Final standing:** private 0.901, rank 4,131 of 6,425; public 0.919.

## TL;DR

1. **Labels from reports.** An open language model (Qwen3-8B, run inside
   Kaggle) read all 4,407 training reports. For each finding it recorded
   whether the report says *present*, *uncertain*, *absent* or *not
   mentioned*. Those statuses became soft training targets.
2. **Image model.** We used 2.5-D windows (three neighbouring slices as the
   three colour channels) from six series slots: two series per plane, three
   planes. Each finding has its own attention over the windows. The backbone is
   ConvNeXt-Tiny (ImageNet-22k), at 336 px over a 140 mm crop around the knee,
   trained with 5 folds.
3. **Self-teaching.** We trained a second generation of the same model on half
   report label and half the first generation's held-out prediction. That gave
   +0.017 for one fold on the expert-labelled studies (about +0.003 once five
   folds are averaged, on the 58 and on both test splits) and became the entry.
4. **A rule before every run.** Every experiment had its pass mark written down
   before it ran, judged with a paired bootstrap. Eight of the ten ideas we
   tried after the first strong model failed their rules; they're listed below,
   because the failures taught us more than the wins.

## 1. The problem as we saw it

- `train.csv` has 4,407 studies, but **only 58 carry the twelve labels**. The
  other 4,349 have a free-text report instead. The reports are in roughly a
  dozen languages (about 39% English), and only about half have a "Findings"
  or "Impression" heading.
- **The test set has no reports.** Reports can teach the model, but the
  submission must work from images alone.
- So this is weakly supervised learning. We never trained on the 58. They
  served as a held-out yardstick ("REAL AUC"), with a standard error of about
  0.02, so we treated any difference under about 0.01 as noise.

## 2. Labels from reports

**Reader.** Qwen3-8B (Apache 2.0) ran on Kaggle's two T4s and answered a fixed
JSON schema per report. All 4,407 reports were read in about 6.4 hours, with
none unreadable. Each answer was saved as it arrived, so a session that hit the
time limit resumed where it stopped.

The four statuses matter: **"not mentioned" is not "absent"**. Read by the 8B
model, the reports say nothing at all about 25 of the 240 expert-positive
findings in the 58. If silence is trained as a firm "no", the model learns the
radiologist's reporting habit instead of the anatomy.

**Quality on the 58** (target AUC: statuses scored present 1, uncertain 0.6,
silent 0.25, absent 0, then AUC against the expert labels):

| Label source | Target AUC on the 58 |
|---|---|
| our multilingual rule-based reader (regex, negation handling) | 0.760 |
| **Qwen3-8B, four statuses (used for training)** | **0.837** |
| Qwen3-14B 4-bit, graded (major/minor) answers | 0.863 (graded) / 0.832 (ungraded) |

**Training targets** were soft, to reflect how far each kind of statement can be
trusted:

| Report says | Training target | Validation label |
|---|---|---|
| present | 0.95 | 1 |
| uncertain | 0.75 | 1 |
| absent (explicitly denied) | 0.02 | 0 |
| not mentioned | 0.10 | 0 |

## 3. Preprocessing

- **Series.** For each plane we kept the first **fluid-sensitive** series
  (primary slot) and the first series that is *not* fat-suppressed (secondary
  slot), giving six slots. The secondary series exists for 97% of studies in
  sagittal, 74% in coronal and 19% in axial. A missing slot is masked, not
  padded with a substitute.
- **Slice order** came from the slice normal (the cross product of the
  `ImageOrientationPatient` row and column directions). We sorted on the raw
  patient coordinate of the axis that normal points along. Sorting by
  projection onto the normal looks equivalent, but it flips order between
  scanners that describe the normal with opposite signs.
- **Consistent orientation.** Rows and columns were flipped where needed, so
  each pixel position means the same place in the body on every scanner.
- **Slices and crop.** 12 evenly spaced slices from the middle 15–85% of each
  series. A 140 mm square crop centred on the knee, resampled to 336 × 336
  (0.42 mm per pixel). The median scanner field of view is 160 mm, so very
  little is padded.
- **No left/right mirroring** in the final pipeline (see section 7).
- Caches were stored as uint8 memory-mapped arrays. Kaggle's 20 GB output limit
  is why the two series groups live in two preprocessing notebooks.

## 4. The model (WindowNet)

```
study: 6 slots x 12 slices x 336 x 336
  -> windows: every run of 3 neighbouring slices in a slot (10 per slot, up to 60)
  -> ConvNeXt-Tiny (ImageNet-22k), shared by all windows -> 768 features per window
  -> + a learned tag per slot (which plane, which series)
  -> per-FINDING attention: Linear(768,256) - tanh - Linear(256,12) -> 12 scores per window,
     softmax over the study's windows separately for each finding
  -> 12 pooled vectors -> one linear read-out per finding -> 12 logits
```

Giving each finding its own attention mattered. With a single shared
attention, the windows that best show an ACL compete with those that best
show a Baker's cyst.

**Training:**
- 12 random windows per study per step, different every epoch (this doubles
  as augmentation). Validation and the submission use every window.
- AdamW: learning rate 1e-4 for the backbone, 1e-3 for the new layers, weight
  decay 0.02. OneCycle schedule, 8 epochs, gradient clipping 1.0, mixed
  precision.
- 8 studies per optimiser step, 2 per GPU pass. About 10.5 minutes per epoch,
  about 85 minutes per fold on one T4.
- Loss: binary cross-entropy, masked where a report gives no text, with a
  per-finding `pos_weight` (negatives over positives, clamped to 1–10).
- **Five folds.** Each fold picks its best epoch on its own ~870 held-out
  report-labelled studies. The 58 never choose anything.

## 5. Self-teaching (the entry, "T9")

The first five-fold model (T6) predicted every training study while that study
was held out. Those predictions beat the report labels they learned from: 0.90
on the 58, against 0.84 for the labels. For the second generation, each training
target became:

```
target = 0.5 x report soft label + 0.5 x T6's held-out prediction for that study
```

The teacher can fill in what reports leave out. For example, fractures appear
in 31% of expert labels but are asserted in only about 7% of reports.

**Why judge on the 58:** a taught model's own held-out score is flattered,
because the teacher of a training study saw that fold's labels. So the rule was
judged on the 58: **at least +0.01, with the paired bootstrap interval above
zero.**

T9 fold 0 scored **0.902** against T6 fold 0's 0.885: **+0.0166 [+0.0051,
+0.0291]**, so it passed. Its REAL AUC rose every epoch.

## 6. Results

| Model | REAL AUC (58), one fold | Public LB | Private LB |
|---|---|---|---|
| ResNet18 + one shared attention, 3 planes × 24 single slices, 160 px (first baseline) | 0.749 (rule-based labels) / 0.874 (LLM labels) | 0.754 / 0.886 | 0.745 / 0.874 |
| T6: WindowNet, five folds | 0.885 (five folds averaged: 0.901) | 0.916 | 0.897 |
| **T9: T6 + self-teaching, five folds** | **0.902** | **0.919** | **0.901** |

**Changing only the labels,** from rule-based to LLM, moved the same image model
by **+0.125 on the 58**. That was by far the largest single step in the project.
It held on the private split: +0.129 (0.745 to 0.874).

**Self-teaching, honestly sized.** One fold gained +0.017 on the 58, but with five
folds averaged the gain shrinks to about +0.003: 0.901 to 0.904 on the 58, +0.003
on the public split and +0.004 on the private. Averaging folds and self-teaching
fix partly the same errors.

T9 per finding on the 58 (fold 0):

| Finding | AUC | Finding | AUC |
|---|---|---|---|
| ACL | 0.940 | PF OA | 0.798 |
| MCL | 0.932 | Effusion | 0.856 |
| Medial Meniscus | 0.904 | Synovitis | 0.834 |
| Lateral Meniscus | 0.889 | Baker's | 0.962 |
| Medial OA | 0.980 | Contusion | 0.926 |
| Lateral OA | 0.851 | Fracture | 0.953 |

The submission averages the five folds' probabilities. It runs with Internet
off, and before writing the test predictions it re-scores the 58 to check that
it reproduces each fold's saved REAL AUC.

## 7. What did not work (each with its rule set before it ran)

| Idea | Result | Verdict |
|---|---|---|
| Bigger label reader (Qwen3-14B, 4-bit) replacing the 8B labels | target AUC 0.832 vs 0.837 ungraded (needed +0.02) | fail |
| Second-stage stacker (logistic regression per finding over all twelve held-out predictions, plus sex and field strength from DICOM headers) | −0.002 on the held-out folds | fail: a shared backbone already carries what findings share |
| Patient age from headers | `PatientAge` is stripped in every study | not possible |
| 18 slices instead of 12, same span | +0.003 on the held-out fold | no clear gain |
| ConvNeXt-Small at 384 px, taught by T9 | average with T9: +0.004 on the 58 (needed +0.01) | fail |
| Test-time mirroring (whole study, left ↔ right) | +0.0004 on 4,349 held-out studies (needed +0.002) | fail: the model is already mirror-invariant |
| Slices from 2–98% of each series instead of 15–85% | −0.003 on the held-out fold | fail |
| "G1": a deliberately *different* model (graded 14B labels, no teacher) to average with T9 | alone 0.876; average with T9 **−0.006** on the 58 | fail |
| DINOv2-small backbone (earlier design) | 0.818 vs ResNet18's 0.868 | fail |
| Splitting each step across both T4s (DataParallel) | 14× *slower* (23.3 vs 1.7 s/step) and leaked host RAM | off |

**The lesson from the last two ensemble attempts.** Averaging helps only when
the members disagree *and* are about equally strong:
- Taught models inherit their teacher's ranking (Spearman about 0.95). T9's
  folds gained only +0.003 from being averaged, against +0.012 for the
  untaught T6 folds, and ConvNeXt-Small, taught by T9, added just +0.004.
- G1 did disagree (Spearman 0.90 with T9) and was better on Effusion,
  Baker's and Contusion. But it gave up 0.026 on its own, and the average lost.
- The strong public ensembles average models that are each about 0.91–0.92 on
  the 58. That is the distance between us and them, and our budget did not
  stretch to a second strong architecture.

## 8. Lessons

1. **Read the label situation before anything else.** Our first data summary
   reported "ACL: 0.5% positive" because empty cells counted as zero. 4,349 of
   4,407 rows are *unlabelled*, not negative, and that changes the whole plan.
2. **In weak supervision, labels beat architecture.** Better report reading was
   worth +0.125; no network change came close.
3. **Treat silence as its own label.** "Not mentioned" and "absent" are
   different statements.
4. **Set the pass mark before the run, and use a paired test.** With 58 expert
   studies, the noise (about 0.02) is larger than most real improvements.
   Pairing models on the same redrawn studies cancels most of it.
5. **A speed-up is a hypothesis until it is timed.** Splitting across two GPUs
   cost us a dead run and the rest of a week's quota.

## Acknowledgements

- The design in section 4 (2.5-D windows, two series per plane, per-finding
  attention, random windows in training) follows the measurements other teams
  published during the competition. One competitor's public audit, scoring
  the strong public pipelines on the same 58 expert studies, saved us weeks.
  Thank you for sharing.
- Qwen3 (Apache 2.0) for reading the reports; timm for ConvNeXt weights.

**Code:** https://github.com/wonderful-coyote/rsna-knee-abnormality-detection
(all rights reserved). **Trained weights:** available on request.
