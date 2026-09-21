# The data, as it actually is

Measured by `notebooks/explore_data.py` on Kaggle, 21 September 2026. Everything
below is observed, not inferred. The earlier inferences in this repo are gone.

Mount: `/kaggle/input/competitions/rsna-knee-abnormality-detection`
Size: **569.8 GB across 819,640 files.** Downloading this was never realistic.

## The finding that changes the approach

`train.csv` has **4,407 studies. Only 58 carry labels.** The other 4,349 have a
free-text `Report` and twelve NaNs.

All twelve label columns have exactly 58 non-null values, which rules out
coincidence or a parsing artefact.

**So this is a weakly supervised problem, not an ordinary supervised one.**
58 studies cannot train twelve binary heads on 640x640 volumes. The supervision
for the remaining 4,349 has to be derived, and the reports are the only
plausible source. That is what RSNA means by "multimodal" and by reports "in a
dozen languages creating a more realistic test": mining the reports is the task,
not a bonus feature.

This was nearly missed. The first version of the recon notebook printed
`ACL  24 positive (0.5%)` because `sum()` counts NaN as zero and divides by all
4,407 rows, while the JSON alongside it printed `0.414` because `mean()` skips
NaN. A mostly-NaN column reads as a rare finding unless you look at null counts,
and rare-finding and unlabelled-study demand completely different work. The
notebook now reports labelled counts and says so loudly.

## Labels

Exact names, exact order, as they appear in `train.csv` and
`sample_submission.csv`:

```
ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA,
PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture
```

Note `Baker's` carries an apostrophe and several names carry spaces. Match them
literally.

One earlier guess was wrong and is worth recording: the ligament pair scored is
the anterior cruciate and the **medial collateral**, not the posterior cruciate.
There is no PCL label.

Prevalence **among the 58 labelled studies** (not among all 4,407):

| Label | n | rate | Label | n | rate |
|---|---|---|---|---|---|
| Effusion | 35 | 60.3% | PF OA | 21 | 36.2% |
| Synovitis | 27 | 46.6% | Contusion | 19 | 32.8% |
| Medial Meniscus | 26 | 44.8% | Fracture | 18 | 31.0% |
| ACL | 24 | 41.4% | Medial OA | 15 | 25.9% |
| Lateral Meniscus | 23 | 39.7% | Baker's | 12 | 20.7% |
| | | | Lateral OA | 11 | 19.0% |
| | | | MCL | 9 | 15.5% |

Identifier column is `StudyInstanceUID`. The metric weights all twelve equally,
so MCL at 9 positives matters exactly as much as Effusion at 35.

## Reports

`train.csv` has a `Report` column. **`test.csv` has only `StudyInstanceUID`.**

So the reports are **training-only**. A report branch cannot be a test-time
input. They are usable for deriving labels, for distillation, or for
pseudo-labelling, and nothing else.

Observed languages include Spanish and Dutch, free-text, with embedded
newlines, varying in structure from terse ("Bevindingen:" and little else) to
full structured findings-and-impression.

The recon notebook originally reported reports as present in test too. That was
a false positive: a DICOM UID is 64 characters, so it passed a length-based
"is this prose" test. Prose has spaces; identifiers do not, and the check now
requires both.

## Images

```
<split>_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm
```

Three levels, not two. 4,407 train studies hold 24,371 series, about 5.5 each.
The public `test_series` holds only 3 studies; the real test set is hidden.

One sampled slice: 640x640, int16, range [-647, 9863], PixelSpacing 0.2813mm,
SliceThickness 3.5mm, `SG PD FatSat`, Toshiba. Values go **negative**, so any
normalisation assuming unsigned data is wrong.

Slices per series: min 24, p25 24, median 30, p75 31, **max 160**.

### Two traps in this layout

**`Path.suffix` is meaningless here.** Every identifier is a dotted UID like
`1.2.826.0.1.3680043.8.498.1004...`, so `suffix` returns the last dotted
component of the UID rather than a file extension. The first recon run reported
series folders as having extensions like
`.10543708582570884867685900269888836671`. `_dicom_paths` tests
`name.endswith(".dcm")` instead.

**Sorting slices by `ImagePositionPatient[2]` is wrong.** That is the z
coordinate, which only orders *axial* acquisitions. A sagittal series advances
along x and a coronal one along y, and most of this data is sagittal or coronal.
`_slice_position` projects the position onto the slice normal (the cross product
of the two direction cosines in `ImageOrientationPatient`), which is correct for
any plane. This fails silently: the volume still loads and the model still
trains, it just cannot learn anything depending on slice adjacency.

## Series metadata

`train_series.csv` (24,371 rows) and `test_series.csv` carry:

`StudyInstanceUID, SeriesInstanceUID, Fluid_Sensitive, Fat_Suppression,
Anatomical_Plane` (Axial / Sagittal / Coronal).

This is how you choose which of a study's ~5.5 series to feed the model, and it
matters because findings are plane-specific. `data.PLANE_PREFERENCE` records
where each finding is best seen: sagittal for cruciate and meniscus, coronal for
collateral ligaments and tibiofemoral compartments, axial for patellofemoral
joint, synovium and Baker's cyst.

`select_series` relaxes its constraints rather than returning nothing, because a
study with no fluid-sensitive sagittal series should still yield a volume. Holes
in a dataset show up only as an unexplained score.

## What this means for the plan

The image pipeline in this repo is now correct for the real layout, but it is
built for supervised training on labelled studies, and there are 58 of them.
Before spending GPU quota, the open question is how to turn 4,349 multilingual
reports into training targets. That is a different problem from the one this
scaffold was written for, and it is the one that decides the competition.
