# Experiment ledger

Every experiment that produced a number, in order. This is the raw material
for the Methods and Results of a paper, and the record that stops us from
fooling ourselves: a result that is not in this table did not happen.

**Rules for this ledger**
- One row per run. Write the row the day the result arrives, including failures.
- Say what changed from the previous comparable run, and only that.
- Record the script versions, so any row can be rebuilt exactly.
- The 58 expert-labelled studies are a **development panel**, not an
  independent test: we have read their reports and tuned the rule reader on
  them. Say so wherever their numbers are reported. The Kaggle leaderboard's
  hidden test is the only independent measurement we have.

## Label sources, scored against the 58 expert labels

| ID | Date | Source | Scripts | Macro F1 | Macro target AUC | Notes |
|---|---|---|---|---|---|---|
| L3 | 2026-09 | rule reader, first version | labels round 3 | 0.476 | not measured | |
| L4 | 2026-09 | rule reader: OA as damage + place, English "not" | round 4 | 0.577 | not measured | |
| L6 | 2026-09 | rule reader: headings, Turkish/German morphology | round 6 | 0.606 | not measured | |
| L7 | 2026-09 | rule reader: Greek, context suppression | round 7 | 0.644 | not measured | |
| L8 | 2026-09-22 | rule reader: direct-term suffixes; 3 hypotheses tested, all contradicted | labels_from_reports v8 | **0.650** | pending (measured by labels_llm v1) | used for T1 |
| L9a | 2026-09-25 | Qwen3-8B, trial on the 58 | labels_llm v1 | stopped | stopped | **1,447.6 s per report** after 8 (about 20 h for 58). Suspected cause: model partly on the CPU (one GPU or none). v2 checks and refuses |
| L9b | 2026-09-25 | Qwen3-8B on GPU T4 x2, placement checked | labels_llm v2 | crashed | crashed | 2 GPUs, 17 + 23 layers, none on CPU: **3.8 s per report** on the first batch (380x faster, confirming L9a's cause). Out of GPU memory on batch 2 (longer reports) |
| L9 | 2026-09-25 | Qwen3-8B, trial on the 58, memory headroom + split on overflow | labels_llm v3 | **0.751** | **0.837** (rule reader L8: 0.760) | 0 unreadable; 5.5-5.7 s/report; better on 10 of 12 findings; worse on MCL (0.874 vs 0.906) and Lateral Meniscus (0.781 vs 0.825); 25/240 expert positives silent; Effusion AUC 0.674; degeneration as weak positive: Medial 0.902 to 0.911, Lateral 0.781 to 0.817 |
| L10a | 2026-09-25 | Qwen3-8B, all 4,407 reports | labels_llm v5 | crashed | crashed | 3,008+ read at 2.9-4.9 s each (about 4 h), then out of GPU memory on the longest reports; each split retry had less memory free (797 -> 317 -> 157 -> 77 -> 15 MB): the retry leaked the failed attempt. Fixed in v6 |
| L9c | 2026-09-25 | reproducibility check: v6 trial on the 58, fresh session | labels_llm v6 | **0.751** | **0.837** | identical to L9 on every finding to 3 decimals: greedy decoding gives the same labels run to run; the memory fix changed no answers; 0 unreadable; 5.2 s/report |
| L10 | 2026-09-26 | Qwen3-8B, all 4,407 reports; resumed from the trial's 58 (the trial version was attached, not the crashed L10a run, so 4,349 were re-read) | labels_llm v6 | **0.751** | **0.837** | complete: 4,407 studies, **0 unreadable**, no crash. 4,349 read in about 6.4 h (average 5.3 s/report: 2.9 early, about 7 at the end). From about report 3,200 most groups of 16 overflowed GPU memory and were read as 8 + 8, never smaller: the v6 fix held. Scores are the 58's, carried over from the trial, so identical to L9c by construction (not a new check). Languages as named by the model: English 1,736, Spanish 682, Turkish 546, Croatian 380, Greek 321, German 262, Bulgarian 220, Dutch 153, French 81, Serbian 26 (unverified). Used for T2 |
| L11 | 2026-09-29 | Qwen3-14B in 4 bits (nf4), graded answers (present_major / present_minor), trial on the 58; writes labels_llm2.csv | labels_llm v7 | 0.747 | **0.832** (v6 0.837; graded 0.863) | **FAIL: no full run.** Paired v7 minus v6 **-0.0049** [-0.0214, +0.0132], ahead in 28% of 2,000 redraws; graded minus v6 +0.0257 [+0.0083, +0.0437] (information only, not the rule). Up on 5 findings, down on 7: Fracture +0.063, MCL +0.034, Lateral Meniscus +0.030; Synovitis **-0.087** (silent 9/27 vs v6 5/27), ACL -0.038. Degeneration as positive: Medial 0.916 -> 0.914, Lateral 0.811 -> 0.794. 0 unreadable; 10.6 s/report (full run about 12.9 h); placement 9 + 35 layers; one 16 -> 8 + 8 split. Rule set before running: the full run only if v7's macro target AUC beats v6's 0.837 by >= 0.02 and the paired 95% interval (2,000 redraws of the 58) stays above zero; judged on the ungraded score. Expected gain to a model is small: another team's 0.855 -> 0.899 labels gave +0.006 (guide 15.6) |

## Image models

| ID | Date | Change from previous | Labels | Scripts | Best epoch | Derived AUC | REAL AUC (58) | Public LB | Notes |
|---|---|---|---|---|---|---|---|---|---|
| T1 | 2026-09-24 | baseline: ResNet18 + gated attention, 3 planes x 24 slices, 160 px, left knees mirrored, 12 epochs | L8 | preprocess v2, train v2 | 4 of 12 | 0.800 | **0.749** | **0.754** (submit v3) | overfits after epoch 4; per-finding REAL AUC in guide 14.9 |
| T2 | 2026-09-26 | T1 with only the labels changed: `LABELS_FILE = "labels_llm.csv"` | L10 | preprocess v2, train v4 | 5 of 12 | 0.838 (not comparable with T1: different derived labels) | **0.874** (T1 0.749, **+0.125**) | **0.886** (submit v3, make_submission Version 4; T1 0.754) | same cache, split (3,915 / 434 / 58) and settings. Higher than T1 on 11 of 12 findings (Lateral OA 0.814 to 0.797). Image model beats its own labels (label target AUC 0.837). Derived and REAL AUC both peak at epoch 5; overfits after (REAL 0.840 by epoch 11, loss 0.981 to 0.461). Caveat that the label prompt was informed by the 58 is answered by the leaderboard: 0.886 public against 0.874 REAL, so the REAL AUC was not flattered |
| T3 | 2026-09-26 | T2 with only the cache changed: preprocess v6 primary (224 px on a 0.71 mm grid, 160 mm crop, series chosen by geometry) | L10 | preprocess v6, train v7 | 5 of 12 | 0.843 (T2 0.838; comparable: same labels) | **0.868** (T2 0.874, -0.006) | **0.893** (make_submission v6, Version 5; T2 0.886, +0.007) | **null result**: the two yardsticks disagree in sign, each difference inside its noise; both changes inside the noise; per finding both ways (MCL +0.050, PF OA +0.049, Medial OA +0.033, Medial Meniscus +0.031; Synovitis -0.095, ACL -0.052); 7.4 min/epoch (T2 3.6); overfits after epoch 5 (REAL 0.844 by epoch 11) |
| E1 | 2026-09-26 | ensemble: mean of T2 (whole image, 160 px) and T3 (224 px crop) probabilities, each model's images prepared as it was trained | L10 | submit v7 | 5 and 5 | | **0.885** (T2 0.874, T3 0.868; +0.011 over the better) | **0.904** (make_submission Version 7; T3 0.893, T2 0.886: +0.011 over the better) | both yardsticks agree in sign and size. Above both members on 5 findings (Lateral Meniscus 0.783, Lateral OA 0.805, Effusion 0.907, Baker's 0.982, Contusion 0.892), below both on none. The submission recomputed each member's REAL AUC exactly as saved (0.874, 0.868): train and test preparation verified identical |
| T4 | 2026-09-26 | T3 plus a second series per plane (6 slots: fat-suppressed and not), micro-batches of 2 studies with gradients summed to 4 | L10 | preprocess v6 (primary + secondary), train v8 | 5 of 12 | 0.828 (T3 0.843, -0.015; same labels) | **0.863** (T3 0.868, -0.005) | not submitted alone | **no better alone**; per finding ACL +0.039, MCL +0.034, Contusion +0.031, Medial Meniscus -0.132; epoch 7 had REAL 0.870 but derived chose 5; 13.7 min/epoch, 2.8 h; next: as a third ensemble member |
| E2a | 2026-09-26 | ensemble check, not submitted: mean of T2 and T4 | L10 | submit v8 | 5 and 5 | | **0.888** (T2 0.874, T4 0.863; T2 + T3 was 0.885) | not submitted | above both members on 8 of 12 findings (MCL 0.955, Medial OA 0.963, Lateral Meniscus 0.788, Lateral OA 0.812, PF OA 0.799, Effusion 0.918, Baker's 0.991, Contusion 0.916). T4's REAL AUC recomputed exactly (0.863): the 6-slot preparation path through the submission is verified |
| E2 | 2026-09-26 | ensemble: mean of T2, T3 and T4 | L10 | submit v8 | 5, 5, 5 | | **0.891** (T2 0.874, T3 0.868, T4 0.863; pairs: T2+T3 0.885, T2+T4 0.888) | **0.907** (make_submission Version 8; E1 0.904, +0.003) | all three REAL AUCs reproduced exactly by the submission; matches or beats all three members on 6 of 12 findings (Lateral Meniscus 0.788, Lateral OA 0.816, Effusion 0.912, Baker's 0.989, Fracture 0.922, Medial OA 0.969 about equal to the best), below all three on none |
| T5 | 2026-09-27 | T3 with only the backbone changed: DINOv2-small (ViT-S/14, 21.6M weights, 384 per slice) instead of ResNet18; backbone LR 0.1x (3e-5); one study per GPU pass, gradients summed to 4 | L10 | preprocess v6 primary, train v9 | 7 of 12 | 0.783 (T3 0.843, **-0.060**; same labels) | **0.818** (T3 0.868, **-0.050**) | not submitted alone | **clearly worse**: both yardsticks down beyond their noise. Learned slowly (final loss 0.664; T2 0.461), peaked later (epoch 7; epoch 8 had REAL 0.823, derived chose 7). Largest drops on small structures: Medial Meniscus -0.229, ACL -0.157, Baker's -0.103, MCL -0.084; up: Lateral Meniscus +0.066, Lateral OA +0.041. 24.3 min/epoch (estimated 15 to 20), 4.9 h. ResNet18 stays; next: ensemble check |
| T6 | 2026-09-28 | new design (guide 14.14): 2.5-D windows of 3 neighbouring slices, 336 px on 140 mm, 6 slots (both series), one attention per finding, 12 random windows per study per step, ConvNeXt-Tiny (ImageNet-22k), 5 folds, no mirroring; backbone LR 1e-4, head 1e-3, wd 0.02, 8 epochs | L10 | preprocess v7 (primary + secondary), train_windows v1 | fold 0: 7 of 8 | 0.846 (fold 0, 870 studies; not comparable with T1-T5) | **0.885** (T3 0.868, +0.017: just inside the noise) | **0.911** (make_submission Version 9; T3 0.893, +0.018; E2 0.907): the best so far, from one model | fold 0 only. **No overfitting**: derived AUC rose every epoch, last epoch best (T1-T5 peaked at 4-5). One model = the E2 three-model ensemble (0.891). Per finding vs T3: Lateral Meniscus +0.085, Fracture +0.058, Contusion +0.054, Synovitis +0.045, ACL +0.028; PF OA -0.044, MCL -0.039; 8 of 12 up. 10.7 min/epoch, 87 min; 1 overflow step skipped at the start |
| T6 folds 1-4 | 2026-09-28 | the same recipe, folds 1 to 4 in one run (FOLDS = (1, 2, 3, 4)) | L10 | train_windows v1 | 5, 5, 7, 7 | 0.858, 0.858, 0.863, 0.858 (each on its own 870) | 0.891, 0.886, 0.891, 0.888; **folds 1-4 averaged 0.900**; **all five averaged 0.901** | **0.916** (five folds, make_submission Version 10; fold 0 alone 0.911): the best so far | all five folds within 0.006 on the 58 (0.885-0.891): a stable recipe. Folds 1-2 flat from epoch 5, 3-4 still +0.001 at the end: 8 epochs about right. PF OA per fold 0.786/0.785/0.792/0.795/0.830: consistently below T3's 0.830 (I first misread fold 4 alone as the pattern: mistake 37). 80 min/fold, 5.3 h; a few overflow-skipped steps |
| E3 | 2026-09-29 | ensemble check: T6 five folds (one group) + T2 + T3 + T4, make_submission v11 | L10 | submit v11 | | | **0.902** each group one vote (pre-chosen); 0.906 each model one vote; T6 alone 0.901 | **0.916** (make_submission Version 11; T6 alone 0.916): no gain | both differences inside the 58's noise: the 58 cannot decide. Old models help PF OA 0.807 -> 0.821, ACL, MCL, Effusion, Baker's; cost Lateral Meniscus 0.855 -> 0.812, Contusion, Fracture, Synovitis. All 8 REAL AUCs reproduced. Rule had no margin (mistake 38); leaderboard decides |
| T7 | 2026-09-30 | T6 with only the slice density changed: 18 slices per series instead of 12 (same middle 70%), so a window is three adjacent scanner slices; caches split by plane (preprocess v9 CACHE_PLANES) | L10 | preprocess v9 (four caches), train_windows v4 | fold 0: 7 of 8 | **0.849** (T6 fold 0 0.846, +0.003; same 870 studies) | **0.890** (T6 fold 0 0.885, +0.005) | not submitted | **stopped by its pre-set rule** (derived >= 0.856 not met): density did not measurably move the model. Per finding vs T6 fold 0: Medial Meniscus +0.061 (0.879 -> 0.940), MCL +0.016, PF OA +0.018; Effusion -0.017, Synovitis -0.016, Lateral Meniscus -0.013. 11.7 min/epoch, 94 min. T6 stays the model |
| M1 | 2026-09-29 | which DICOM header tags survive (one file per study); age alone as a predictor of each finding | L10 | 08_meta_and_stack v1 | | | | | **pending**. Information only: decides whether patient facts join S1 |
| S1 | 2026-09-29 | second stage: one logistic regression per finding over the twelve T6 held-out predictions (+ patient facts if present), cross-fitted by fold, own prediction boosted x5, C 0.1, scored fold by fold | L10 | 08_meta_and_stack v1 | | | | | **pending**. Rule set before running: adopted only if derived AUC on the 4,349 gains >= 0.005 with the 95% interval above zero AND the 58 do not fall |
| T9 | 2026-09-29 | T6 recipe with self-teaching: target = 0.5 x report soft label + 0.5 x T6 held-out prediction; fold 0 | L10 + T6 OOF | train_windows v5 (TEACHER_WEIGHT 0.5) | | | | | **pending**. Rule set before running: folds 1-4 only if T9 fold 0 beats T6 fold 0 (REAL 0.885) on the 58 by >= 0.01, paired bootstrap, interval above zero. Derived AUC is flattered by the teacher and is not used |
| E4 | 2026-09-30 | ensemble check on fold 0's 870 held-out studies: T6 fold 0 + T7 fold 0 averaged (07_compare_oof v1, paired bootstrap, 2,000 redraws) | L10 | 07_compare_oof v1 | | | | | derived (870): T6 0.8457, T7 0.8486, **average 0.8508**; average minus T7 **+0.0022** [-0.0003, +0.0050], ahead in 95% of redraws; runs' Spearman 0.934. REAL: average 0.8924 (T7 0.8898). **Rule not met: T7 closed.** Medial Meniscus identical on the 870 (0.897 / 0.898) despite +0.061 on the 58: the 58's noise |

## Pipeline and runtime

| ID | Date | What | Result |
|---|---|---|---|
| P1 | 2026-09-23 | preprocess v2, full 4,407 studies | 34 min, 0 unreadable series, side known for 98.3% (position rule 98.8% agreement on 2,282) |
| P2 | 2026-09-24 | submission v2 on 3 public studies | 14.1 min: 14 of it spent searching for files |
| P3 | 2026-09-24 | submission v3, bounded file search | 0.1 min, identical predictions |
| P4 | 2026-09-26 | submission v3 with the T2 checkpoint (epoch 5, REAL 0.874), Internet off | 0.2 min, 3 rows x 13 columns, sides 2 by position + 1 by tag, 0 unreadable; public leaderboard **0.886** |
| P5 | 2026-09-26 | preprocess v4 trial, 50 studies, primary: 224 px on a 0.71 mm grid, 160 mm crop | 1.1 min (1.32 s per study wall-clock, so about 1.5 h for 4,407); all 3 planes in 50/50, 0 unreadable; scanner field of view 150 / 160 / 180 mm (10th / median / 90th) in every plane, 22-30% padded; scanner pixel median 0.31-0.33 mm; laterality 26/26 agree; full cache 15.9 GB; **preview: study 4's coronal slot showed what looks like an axial image**; I took it for a mislabelled series and built a plane check (v5) |
| P6 | 2026-09-26 | preprocess v5 trial, same 50 studies, plane check on | 0.4 min (median 1.46 s per study, faster on a second read); planes, field of view, laterality as P5; **0 wrong plane labels**, and the preview's study 4 coronal image unchanged: cause not a mislabelled CSV row (or not detectable from the first slice). Next: `04_inspect_series.py` on study index 3 |
| P7 | 2026-09-26 | `04_inspect_series.py` on training study index 3 (10 series) | every CSV plane label correct, no mixed orientations; the first fat-suppressed coronal series was `LT_t2_tse_fs_cor_obl_ACL` (16 slices, tilted about 33 degrees along the ACL), picked over the standard `LT_pd_tse_fs_cor` (32 slices, 11 degrees) only for being listed first. Fixed in preprocess v6 (standard before oblique) |
| P8 | 2026-09-26 | preprocess v6 trial, same 50 studies, series chosen by geometry | 0.5 min; preview's study 4 now shows a standard coronal. A standard series replaced an oblique one listed first in 4 of 50 studies (Coronal 2, Axial 2); still oblique because nothing standard exists: Sagittal 5, Coronal 1; chosen-series tilt median 7 / 8 / 4 degrees, 90th percentile 17 / 15 / 8 (sagittal / coronal / axial); 0 wrong plane labels; planes 100%, 0 unreadable, laterality 26/26 |
| P9 | 2026-09-26 | preprocess v6 full run, primary (fat-suppressed first), 224 px, 160 mm, geometry on | **27 min, 15.9 GB**; all 3 planes in 4,407/4,407, 0 unreadable; standard series chosen over an oblique listed first in 136 slots (coronal 119, axial 17); still oblique (no standard series): sagittal 193, coronal 134, axial 3; tilt median 8 / 8 / 4 degrees; 0 wrong plane labels; padded 22 / 31 / 31%; laterality as P1 (2,255/2,282 = 98.8% agree, 73 unknown) |
| P10 | 2026-09-26 | preprocess v6 full run, secondary (not fat-suppressed), same settings | **22 min, 15.9 GB**; second series found: sagittal 4,260 (96.7%), coronal 3,249 (73.7%), axial 857 (19.4%); 1 study with none; 0 unreadable; standard over oblique in 152 slots; preview shows T1/PD images (fat bright), as intended |
| P11 | 2026-09-26 | submission v6 with the T3 checkpoint: crop and geometry on test scans, Internet off | 0.2 min, 3 rows x 13 columns, sides 2 by position + 1 by tag, 0 unreadable; public leaderboard **0.893** |
| P12 | 2026-09-26 | submission v7, ensemble of 2, check on the 58 on | 1.1 min on the 3 public studies (the check on the 58, prepared two ways, is most of it); 0 unreadable; public leaderboard **0.904** |
| P13 | 2026-09-26 | submission v8, ensemble of 3 (one 6-slot model), check on the 58 on | 0.7 min on the 3 public studies; 0 unreadable; all three members' REAL AUCs reproduced exactly; public leaderboard **0.907** |
| D1 | 2026-09-27 | 05_check_laterality v1: our side call vs the side the report states (CPU, CSVs only) | report names one side in 1,738 of 4,407; answer key on tagged studies 98.3% (982); **position rule where it is used 98.0% (595 checkable of 1,985)**, 93.5% within 20-50 mm; about 40 knees (0.9%) mirrored wrongly: mirroring is not the problem |
| D2 | 2026-09-29 | 06_check_crop v1: share of studies where knee tissue runs into each picture edge (v7 cache, 3 slices per series) | **sagittal front cut in 36.9% of studies** (back 17.8%); axial front 5.1%; coronal sides 14-16%. The 8 worst side views: bone at the front edge, no kneecap. Cause: the crop is centred on the middle of all tissue, pulled backwards by the calf and thigh muscles. Fix built: preprocess v8 CROP_CENTRE = "image" |
| D3 | 2026-09-29 | trial: the first 50 studies prepared with the crop centred on the image (preprocess v8, CROP_CENTRE = "image") against the same 50 of the v7 cache, 06_check_crop v3 | side view front 42% -> 20%, **back 14% -> 52%**; axial front 6% -> 2%, back 2% -> 26%. Rule (front < 15%, back < 20%) **not met**: at 140 mm the knee's front-to-back extent does not fit in about half of side views, so re-centring only moves the cut. Not adopted; default back to "knee". Next candidate: a wider crop for side views only |
| P14 | 2026-09-28 | preprocess v7 full run, secondary, notebook **preprocess_images_2** (T6 cache: 12 slices from 15-85% of each series, 336 px on 140 mm) | **19 min, 17.9 GB**, 0.90 s per study (v6: 22 min); second series found exactly as v6: sagittal 4,260 (96.7%), coronal 3,249 (73.7%), axial 857 (19.4%); 0 unreadable, 0 wrong plane labels; field of view median 160 mm on every plane, padded below 140 mm: sagittal 0%, coronal 4%, axial 2%; preview: knee inside every tile |
| P15 | 2026-09-28 | preprocess v7 full run, primary, notebook **preprocess_images** (T6 cache) | **68 min, 17.9 GB**, 3.19 s per study per worker (v6 primary: 27 min; the secondary took 19 min: slower for no reason found in the code, fewer slices are read than in v6, so probably Kaggle storage on the day); every plane in 100% of studies, 0 unreadable, 0 wrong plane labels; 136 standard series chosen over an oblique one listed first (coronal 119, axial 17); padded below 140 mm: sagittal 2%, coronal 6%, axial 3%; sides exactly as v6 (position rule 2,255/2,282 against the written side) |
| P16 | 2026-09-28 | submission v10, T6 fold 0 alone (dataset knee-model-t6-fold0), check on the 58 on, Internet off | 1.0 min on the 3 public studies (the check on the 58 is most of it); 0 unreadable; **REAL AUC recomputed 0.885 = saved 0.885, every finding identical**: the v7 preparation, both series, the span and WindowNet reproduce exactly from DICOM on Kaggle; public leaderboard **0.911** |
| P17 | 2026-09-29 | submission v10, all five T6 folds (datasets fold0 + folds1-4), check on the 58 on | 1.8 min on the 3 public studies; 5 models found, **each REAL AUC reproduced exactly**; **five-fold average REAL AUC 0.901**; PF OA averaged 0.807 (T3 0.830); public leaderboard **0.916** |
| P18 | 2026-09-30 | preprocess v9, the four T7 caches (18 slices per series, split by plane): t7-cache-primary-sc / -primary-ax / -secondary-sc / -secondary-ax | 28 / 13 / 29 / 5 min; 17.9 / 9.0 / 17.9 / 9.0 GB; 0 unreadable and 0 wrong plane labels in all four; primary: every plane in 100% of studies; secondary exactly as v7 (sagittal 96.7%, coronal 73.7%, axial 19.4%); sides as before (position rule 98.8-99.7% against the written side). The primary sagittal + coronal run took 28 min against v7's 68 for all three planes: v7's slowness was not the code |

## Which Kaggle version holds what

Three numbering systems meet here, and they must not be confused: **Kaggle
versions** count every save of one notebook (cancelled ones included), **script
versions** are the `SCRIPT_VERSION` line each script prints first, and
**experiment names** (T1, E1, ...) are this ledger's. Kept so every result can be
traced to the exact saved version that produced it.

**train_image_model notebook**

| Kaggle version | Run time | Experiment | Script | Kept as |
|---|---|---|---|---|
| Version 1 | 57 min | T1 | train v2 | (not reused) |
| Version 2 | 44 min | T2 | train v4 | private dataset `knee-model-t2` |
| Version 3 | cancelled at 0 s | none | | |
| Version 4 | 1 h 29 min | T3 | train v7 | private dataset `knee-model-t3` |
| Version 5 | cancelled at 0 s | none | | |
| Version 6 | 2 h 45 min | T4 | train v8 | private dataset `knee-model-t4` (to make before it stops being the latest) |
| Version 7 (to confirm) | about 4 h 55 min | T5 | train v9 | attached directly (latest version) |

**train_windows notebook** (T6)

| Kaggle version | Run time | Experiment | Script | Kept as |
|---|---|---|---|---|
| Version 1 | 1 h 27 min + start-up | T6 fold 0 | train_windows v1 | private dataset `knee-model-t6-fold0` |
| Version 2 | 5 h 17 min + start-up | T6 folds 1-4 | train_windows v1 | a new private dataset (folds 1-4): Kaggle offered only "New version" (the notebook already had the fold 0 dataset), so the output was downloaded and uploaded as a new dataset, as guide 15.5 says |

**make_submission notebook**

| Kaggle version | Submits | Script | Public score |
|---|---|---|---|
| Version 3 | T1 | submit v3 | 0.754 |
| Version 4 | T2 | submit v3 | 0.886 |
| Version 5 | T3 | submit v6 | 0.893 |
| Version 7 | E1 = T2 + T3 | submit v7 | 0.904 |
| Version 8 | E2 = T2 + T3 + T4 | submit v8 | 0.907 |
| Version 9 | T6 fold 0 (dataset `knee-model-t6-fold0`) | submit v10 | 0.911 |
| Version 10 | T6 five folds (fold 0 + folds 1-4 datasets) | submit v10 | **0.916** |
| Version 11 | E3 = T6 five folds + T2 + T3 + T4, each group one vote | submit v11 | 0.916 (no gain: old models retired) |

Older models are attached as private datasets made from their training version's
output, because Kaggle attaches only one version of a notebook at a time. Never
use "Add version" on such a dataset for a different model: attaching the dataset
takes its newest version, so the old model would silently be replaced.
