# Understanding the Build

### A complete guide to what we built for the RSNA Knee Abnormality Detection competition, and why

**Last updated: 2026-12-31** (the repository is now public, Chapter 23; final result: private leaderboard **0.901** (T9; T6 0.897), rank 4,035 of 6,425, Section 15.7. The entry is T9, self-taught, five folds: public leaderboard **0.919**, REAL AUC 0.902 for one fold, Section 15.7; before it T6, five folds, 0.916. B1, test-time mirroring, S2 and G1 (graded labels, no teacher, built to disagree with T9) all failed their rules: G1 disagreed but was too much weaker for the average to gain. The web version now shows one chapter per page, with a menu button for the contents and Previous and Next at the foot of each). Every number
in this document was measured on the real competition data unless it is
explicitly marked as an estimate or a design choice.

> **This is a living document, and it is the source of truth for understanding
> the build.** Every change to the pipeline, every new result and every mistake
> is written here first, in the same piece of work as the change itself. The
> web version (`docs/knee-build-guide.html`, published privately on claude.ai)
> mirrors this file and never says anything this file does not. A test
> (`tests/test_docs_in_sync.py`) fails if their chapters or their "Last
> updated" dates disagree.

---

## How to read this

This document is written for someone who is new to both AI and radiology and who
wants to understand the project well enough to **defend** it, not just describe
it. It is long on purpose. It is organised so you can read it front to back once,
then come back to individual chapters.

| Part | What it covers | Read it when |
|---|---|---|
| **I. The problem** | The competition, its rules, and what the data actually looks like | First |
| **II. The medicine** | Knee anatomy, how MRI works, the twelve findings, radiology reports | Before touching the model |
| **III. The AI** | The machine-learning ideas everything else rests on | Before reading the pipeline |
| **IV. What we built** | Every stage of the pipeline, decision by decision | The core of the document |
| **V. Engineering discipline** | How we test, and every mistake we made with its lesson | When you want to know why the code looks the way it does |
| **VI. Where we are** | Current results, the roadmap, the risks | Before planning the next step |
| **VII. Owning it** | Your thought process refined, questions you should be able to answer, protecting and publishing the work, glossary | Before you explain this to anyone |

A convention used throughout: **Why** paragraphs explain a decision. Where there
was a real alternative, it is named, together with the reason it lost.

### The project in one paragraph

> We are predicting twelve knee abnormalities from MRI scans. Only 58 of the
> 4,407 training scans carry expert labels, but every scan comes with a
> radiologist's free-text report in one of about a dozen languages. So we built a
> multilingual rule-based reader that turns those reports into training labels,
> measured it against the 58 real labels (macro F1 0.650), and used those derived
> labels to train an image model: a ResNet18 that looks at every slice of three
> MRI planes and uses attention to decide which slices matter. The 58 real labels
> are never used for training. They are kept back as the one honest measurement
> of whether the model is right.

If you can say that paragraph and explain every clause in it, you understand the
project. The rest of this document is the explanation of every clause.

---

# PART I. THE PROBLEM

## Chapter 1. The competition

### 1.1 What is being asked

The Radiological Society of North America (RSNA) runs a competition on Kaggle:
**RSNA Knee Abnormality Detection**. For each knee MRI study in a hidden test
set, predict a probability for each of twelve findings:

```
ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA,
PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture
```

The exact column names matter, including the apostrophe in `Baker's` and the
spaces in the others. Chapter 5 explains each finding.

### 1.2 How it is scored: macro AUC-ROC

The score is the **AUC-ROC** (area under the receiver operating characteristic
curve) of each finding, **averaged equally across all twelve**. Chapter 8 explains
AUC properly. The two things to know now:

1. **AUC measures ranking, not yes/no.** It asks: if you pick one scan that has
   the finding and one that does not, how often does your model give the first
   one a higher score? 1.0 is a perfect ranking and 0.5 is a coin flip. You never
   choose a threshold; you only have to put the positives above the negatives.
2. **Macro averaging makes every finding equal.** MCL (9 positives in the labelled
   sample) counts exactly as much as Effusion (35 positives). A model that is
   excellent on common findings and useless on rare ones loses a large share of
   the score. That is why the training loss up-weights rare findings (Chapter 14).

### 1.3 The prize and the timeline

**$77,000 total.** Main leaderboard: $9,000 / $7,000 / $6,500 / $6,000 /
$5,500, then $5,000 for each of 6th to 10th. There is also a separate
**efficiency track** ($7,000 / $6,000 / $5,000) that rewards good performance at
low runtime. Our model is deliberately light (a small network on small images),
which may make it a candidate there.

| Milestone | Date |
|---|---|
| Entry and team-merger deadline | 15 October 2026 |
| **Final submission deadline** | **22 October 2026** |
| Winners' code and documentation due | 5 November 2026 |

You get **five submissions per day** and choose **two final submissions** for
judging.

### 1.4 The rules that shaped how we built

| Rule | What it says | What we did because of it |
|---|---|---|
| 3.6 Code sharing | Sharing competition code privately outside your team is grounds for disqualification | The GitHub repo was **private** during the competition. It is public now that it has ended |
| 2.4.b Data | You may not redistribute competition data | No DICOM, report text or data row is ever committed. Tests use **synthetic** DICOMs |
| 2.6 External data and models | Allowed if publicly and cheaply available | ImageNet-pretrained ResNet18 weights are allowed |
| 3.4.b No hand labelling | No human labelling or prediction of **validation or test** records | Labels come from an automatic reader. The 58 are only measured against, never hand-edited |
| 2.5 / winner obligations | Winners must publish training and inference code, weights, environment and documentation that reproduce the result | Every script prints its version, checkpoints carry their own settings, and this document exists |
| Code competition | Submissions are notebooks that Kaggle re-runs on a hidden test set, with **Internet off** | The submission notebook needs no downloads and survives unreadable studies |

### 1.5 The working environment: Kaggle, not your laptop

The data is **569.8 GB across 819,640 files**. You cannot download it on your
bandwidth, and you should not have to. Kaggle mounts the data read-only next to
free CPUs and GPUs, so all computation happens there:

| Resource | Limit |
|---|---|
| GPU (T4 or P100) | about 30 hours per week; sessions up to 9 hours |
| CPU sessions | up to 12 hours |
| Notebook output kept | up to 20 GB |

The workflow we settled on (Chapter 10) is: code lives in a GitHub repo,
you open it in **github.dev** (press `.` on the repo page), copy one whole file,
and paste it into **one cell** of a Kaggle notebook.

---

## Chapter 2. The data, as it actually is

Everything here was measured by our first two scripts (Chapter 11), not assumed.

### 2.1 The finding that changed the whole plan

`train.csv` has **4,407 studies**. **Only 58 of them have labels.** The other
4,349 have twelve empty cells and a free-text radiology report.

So this is not ordinary supervised learning ("here are 4,407 labelled examples,
learn the pattern"). It is **weakly supervised** learning: most of the supervision
has to be **derived** from something noisier, here the reports. Fifty-eight
examples cannot train a model to recognise twelve findings in 3-D images. The
reports are what RSNA means by "multimodal" and by "reports in a dozen languages
creating a more realistic test": **reading the reports is the task, not a side
feature.**

This was nearly missed. The first version of our data summary reported
"ACL: 24 positive (0.5%)" because it summed the labels (empty cells count as 0)
and divided by all 4,407 rows. A column that is 99% empty reads like a *rare
finding* unless you count the empty cells separately. A rare finding and an
unlabelled study need completely different solutions.

### 2.2 The 58 labelled studies

| Finding | Positives | Rate | Finding | Positives | Rate |
|---|---|---|---|---|---|
| Effusion | 35 | 60% | PF OA | 21 | 36% |
| Synovitis | 27 | 47% | Contusion | 19 | 33% |
| Medial Meniscus | 26 | 45% | Fracture | 18 | 31% |
| ACL | 24 | 41% | Medial OA | 15 | 26% |
| Lateral Meniscus | 23 | 40% | Baker's | 12 | 21% |
| | | | Lateral OA | 11 | 19% |
| | | | MCL | 9 | 16% |

These rates are far higher than you would expect in the general population.
The labelled sample is probably enriched for abnormal knees, so do not read
these numbers as "how common is an ACL tear".

### 2.3 The reports

- **Every training study has one.** `test.csv` has **no** Report column, so
  reports can only be used during training. The final model must work from
  images alone.
- **Languages** (approximate, detected by a simple heuristic): English 38.5%,
  Spanish 20.6%, Turkish 12.4%, German 5.7%, Dutch 3.9%, Polish 2.3%, French 1.9%,
  plus Greek, Croatian, Swedish and a "could not tell" group of about 12%. The top
  three languages cover 72% of reports.
- **Length:** median 977 characters. 5% are under 205 characters, and 15 are under
  80 characters (too short to say anything).
- **Structure:** only 46% carry a "Findings:" heading and 50% an "Impression:".
  So the reader could never *require* a heading.
- **Negation:** 69% contain a negation word. Radiologists write what is *not*
  there ("no tear", "sin derrame", "kein Erguss") as often as what is. A plain
  keyword search would get these exactly backwards.

### 2.4 The images

The folder structure has three levels:

```
train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm
             one knee exam       one scan sequence    one 2-D slice
```

- 4,407 studies hold **24,371 series**, about 5.5 each.
- A series has between 24 and 160 slices (median 30).
- A sampled slice was 640 x 640 pixels, 16-bit integers, values from -647 to
  9,863, pixel spacing 0.28 mm, slice thickness 3.5 mm, described as `SG PD FatSat`
  (sagittal, proton density, fat-saturated), from a Toshiba scanner.
- Image sizes vary (400 x 400 up to 640 x 640) and brightness ranges vary widely,
  because the data comes from **16 sites** with different scanners.
- `train_series.csv` describes every series with `Anatomical_Plane` (Sagittal
  9,864, Coronal 8,609, Axial 5,898), `Fluid_Sensitive` and `Fat_Suppression`.
  The last two agree on every one of the 24,371 series.
- The **public** test set holds only **3 studies**. The real test set is hidden
  and appears only when Kaggle re-runs your submission notebook.

Chapter 4 explains what "sagittal", "proton density" and "fat-saturated" mean.

---

# PART II. THE MEDICINE

## Chapter 3. Knee anatomy

You cannot judge whether a model or a label is sensible without knowing what it
is looking at. This chapter covers every structure the twelve findings refer to.

### 3.1 Directions: the words that locate everything

Anatomy uses fixed directions, defined with the body standing, facing you, palms
forward:

| Term | Meaning | Knee example |
|---|---|---|
| **Medial** | towards the body's midline | the inner side of the knee (the side facing the other knee) |
| **Lateral** | away from the midline | the outer side of the knee |
| **Anterior** | front | the kneecap is anterior |
| **Posterior** | back | the back of the knee (popliteal fossa) |
| **Proximal / superior** | towards the trunk / up | the femur is proximal to the tibia |
| **Distal / inferior** | away from the trunk / down | the tibia is distal to the femur |

**Medial and lateral are relative to the body, not to the image.** On a right
knee the medial side faces the patient's left. On a left knee it faces the
patient's right. The two knees are mirror images, and this single fact explains
a whole chapter of our pipeline (Section 13.6).

### 3.2 The bones

```
                 FEMUR (thigh bone)
                   |          |
           medial  |          |  lateral
          condyle (  )      (  ) condyle         <- two rounded knuckles
                   \  PATELLA /                  <- kneecap, in front,
                    \ (front)/                      slides in the trochlear groove
          ==========================
          medial    TIBIA   lateral              <- tibial plateau (flat top)
          plateau           plateau    FIBULA    <- thin bone, lateral side,
                                        (  )        below the joint
```

- **Femur**: the thigh bone. Its lower end has two rounded **condyles** (medial
  and lateral) and, in front, a groove called the **trochlea** where the kneecap
  slides.
- **Tibia**: the shin bone. Its flat top is the **tibial plateau**, with a medial
  and a lateral half.
- **Patella**: the kneecap, embedded in the tendon of the thigh muscle. Its back
  surface has medial and lateral **facets**.
- **Fibula**: the thin bone on the **lateral** side of the leg. It does not form
  part of the main knee joint. Its head is where the lateral collateral ligament
  attaches. It is always on the outer side, which makes it an anatomical marker
  of which knee you are looking at.

### 3.3 The three compartments

The knee is really three joints sharing one capsule:

| Compartment | Between | Findings named after it |
|---|---|---|
| **Medial tibiofemoral** | medial femoral condyle and medial tibial plateau | Medial OA, Medial Meniscus |
| **Lateral tibiofemoral** | lateral femoral condyle and lateral tibial plateau | Lateral OA, Lateral Meniscus |
| **Patellofemoral (PF)** | back of the patella and the femoral trochlea | PF OA |

The medial compartment carries more of the body's weight in most people, which
is part of why medial osteoarthritis and medial meniscus tears are the most
common.

### 3.4 Articular cartilage

Every joint surface is covered in **hyaline cartilage**, smooth and slippery,
typically 2 to 4 mm thick. It has **no blood supply**, so it barely heals. Damage
accumulates, and cartilage loss is the core of osteoarthritis. Radiologists
grade cartilage damage; one common scale is ICRS grade 0 (normal) to 4 (full
thickness loss down to bone). You met it in a Greek report: "ICRS Grade IV".

### 3.5 The menisci

Two C-shaped pads of tough **fibrocartilage** sit between the femur and tibia,
one per compartment. They spread load, absorb shock and stabilise the joint.

```
      seen from above, on the tibial plateau (right knee)

           anterior horn                 anterior horn
            .---------.                  .--------.
           /  MEDIAL   \                /LATERAL   \
          |  meniscus   |              |  meniscus  |
          |  (big "C")  |              | (near "O") |
           \           /                \          /
            '---------'                  '--------'
           posterior horn               posterior horn
```

Each meniscus has an **anterior horn**, a **body** and a **posterior horn**, and
is anchored to the tibia by its **roots**.

- The **medial meniscus** is larger, C-shaped and less mobile: it is attached to
  the joint capsule and the deep MCL. Less mobile means it tears more often,
  especially at the **posterior horn**.
- The **lateral meniscus** is more circular and more mobile.

Menisci also **degenerate** with age: their internal structure breaks down
before, or without, a clean tear. Whether RSNA counted degeneration as positive
is an open question in our labels (Section 12.8).

### 3.6 The ligaments

Ligaments join bone to bone and hold the joint together.

| Ligament | Where | What it stops | Scored? |
|---|---|---|---|
| **ACL** (anterior cruciate) | inside the joint, from the lateral femoral condyle to the front of the tibia | the tibia sliding forwards; rotational instability | **Yes** |
| PCL (posterior cruciate) | inside the joint, crossing the ACL | the tibia sliding backwards | No |
| **MCL** (medial collateral) | medial side, femur to tibia | the knee bending inward (valgus) | **Yes** |
| LCL (lateral collateral) | lateral side, femur to fibular head | the knee bending outward (varus) | No |

"Cruciate" means crossing: the ACL and PCL form an X in the middle of the joint.
The ACL typically tears in a **non-contact pivot** (planting a foot and
twisting), common in football and basketball. The MCL tears from a blow to the
outside of the knee that forces it inward. Injuries travel together: an ACL tear
often comes with bone bruises, a meniscal tear and sometimes an MCL injury.

### 3.7 Capsule, synovium, fluid and fat pad

- The **joint capsule** is a fibrous sleeve around the whole joint.
- It is lined by the **synovium**, a thin membrane that makes **synovial fluid**,
  the joint's lubricant. A small amount of fluid is normal.
- The **suprapatellar recess** (or bursa) is a pouch of the joint above the
  kneecap. Excess fluid collects there first, which is where radiologists look
  for an effusion.
- **Hoffa's fat pad** (the infrapatellar fat pad) sits behind the patellar
  tendon, below the kneecap. Inflammation there ("Hoffa synovitis", "fat pad
  oedema") is one way radiologists describe synovial disease. That turned out to
  matter for our Synovitis labels (Section 12.5).

### 3.8 The back of the knee

The hollow behind the knee is the **popliteal fossa**. Between two tendons
there, the medial head of the gastrocnemius (calf muscle) and the semimembranosus
(a hamstring), lies a bursa that often communicates with the joint. When joint
fluid collects in it, it swells into a **Baker's cyst** (popliteal cyst),
usually on the **posteromedial** side.

### 3.9 Bone marrow

Inside the bones is **marrow**, mostly fat in adults. Injury or stress makes it
fill with fluid (**bone marrow oedema**). On the right MRI sequence fat is dark
and fluid is bright, so oedema shows up as a bright patch inside the bone. That
is how both contusions and many fractures are seen (Chapter 5).

---

## Chapter 4. MRI from first principles

### 4.1 What MRI measures

Your body is mostly water and fat, and both are full of hydrogen atoms. The
nucleus of a hydrogen atom (a proton) behaves like a tiny magnet.

1. The scanner's huge magnet (1.5 or 3 tesla) lines the protons up.
2. A radio pulse tips them over.
3. As they relax back, they emit a faint radio signal. The scanner measures it
   and turns it into an image.

Different tissues relax at different speeds, and that is where contrast comes
from:

- **T1** is how fast protons realign with the magnet.
- **T2** is how fast they fall out of step with each other.

By choosing the timing of the pulses, the radiographer decides which effect
dominates the image. That choice is the **sequence**, and it is why one knee
exam contains several series.

### 4.2 The sequences you will see

| Sequence | Fat | Fluid | Good for |
|---|---|---|---|
| **T1-weighted** | bright | dark | anatomy, bone marrow, fractures |
| **T2-weighted** | bright-ish | **bright** | fluid, oedema, cysts |
| **PD** (proton density) | bright | intermediate-bright | menisci, cartilage (the knee workhorse) |
| **Fat-suppressed** (FS, FatSat, SPAIR, STIR) versions of PD or T2 | **dark** | **bright** | anything involving fluid or oedema |

**Fat suppression** is the key idea. Fat is bright on most sequences, and bone
marrow is fat, so a bright patch of oedema inside bright marrow is invisible.
Switch the fat signal off and the marrow goes dark, so oedema, effusion, cysts and
the fluid inside a tear light up. That is why these sequences are called
**fluid-sensitive**, and why the dataset's `Fluid_Sensitive` and
`Fat_Suppression` columns agree on every series.

Most of our twelve findings are best seen on fluid-sensitive sequences, so the
pipeline **prefers a fat-suppressed series** in every plane (Section 13.1).

A name like `SG PD FatSat` decodes as **SG**ittal, **P**roton **D**ensity,
**Fat**-**Sat**urated.

### 4.3 Planes

An MRI builds a 3-D picture as a stack of 2-D slices. The **plane** is the
direction the slices are cut in:

| Plane | Like looking at the knee from | The stack moves | Best for |
|---|---|---|---|
| **Sagittal** | the side | left to right | ACL, PCL, meniscal horns, patellar tendon, effusion |
| **Coronal** | the front | front to back | MCL, LCL, meniscal bodies, tibiofemoral cartilage |
| **Axial** | above (a cross-section) | top to bottom | patellofemoral cartilage, Baker's cyst, effusion |

No single plane shows everything, which is why the model looks at all three
(Chapter 14).

### 4.4 Resolution and slices

The sampled slice had **0.28 mm** pixels but slices **3.5 mm** apart. So
resolution is more than ten times finer *within* a slice than *between* slices.
This lopsidedness (called **anisotropic voxels**) is one reason the model treats
each slice as a 2-D image rather than the volume as a 3-D cube. The other reason
is that excellent pretrained 2-D networks exist (Section 9.4).

### 4.5 DICOM: the file format

Every slice is a **DICOM** file: pixel data plus a header of tagged fields. The
ones our pipeline uses:

| Tag | What it holds | Why we use it |
|---|---|---|
| `StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID` | globally unique IDs for exam, series, slice | matching files to rows |
| `PixelData`, `Rows`, `Columns` | the image | the image |
| `RescaleSlope`, `RescaleIntercept` | convert stored numbers to real values | correct intensities |
| `PixelSpacing` | mm per pixel (row, column) | locating the image centre |
| `ImagePositionPatient` | where the slice's top-left pixel sits, in mm | ordering slices, finding the knee's side |
| `ImageOrientationPatient` | which way the image's rows and columns point in the body | ordering slices, making images consistent |
| `Laterality` | "R" or "L", when filled in | which knee |
| `SeriesDescription` | free text such as "SAG PD FS RT" | a fallback for which knee |

**The patient coordinate system (LPS).** DICOM positions are in millimetres along
three axes fixed to the patient's body, not the scanner:

- **x** increases towards the patient's **L**eft
- **y** increases towards the patient's **P**osterior (back)
- **z** increases towards the patient's **S**uperior (head)

Hold on to this. It is how we worked out which knee is which (Section 13.6).

### 4.6 How a radiologist reads a knee MRI

Radiologists work through a checklist so nothing is missed. Roughly:

1. **Menisci**, both, all three parts, on sagittal and coronal.
2. **Ligaments**: ACL, PCL, MCL, LCL and the corners.
3. **Extensor mechanism**: quadriceps tendon, patella, patellar tendon.
4. **Cartilage**, compartment by compartment.
5. **Bone marrow**: bruises, fractures, lesions.
6. **Joint**: effusion, synovium, loose bodies.
7. **Soft tissues**: cysts, including a Baker's cyst.

That checklist is why reports are structured the way they are, and why they state
so many negatives. The radiologist is documenting that each item was checked.

---

## Chapter 5. The twelve findings

For each finding: what it is, how it looks on MRI, how reports phrase it, and what
made it hard for us.

### 5.1 ACL tear

- **What:** partial or complete rupture of the anterior cruciate ligament.
- **On MRI:** a normal ACL is a dark, straight, taut band on sagittal images. A
  torn one is discontinuous, wavy, swollen or bright. Indirect signs include bone
  bruises in a typical pattern (lateral femoral condyle and back of the lateral
  tibial plateau, the "pivot-shift" pattern) and the tibia sitting too far
  forward.
- **In reports:** "complete ACL rupture", "rotura del LCA", "on çapraz bağda
  komplet rüptür", "VKB-Ruptur". Also "sprain" for low-grade injury.
- **Our difficulty:** the abbreviation differs by language (ACL, LCA, VKB, OCA),
  and short abbreviations are dangerous to match (Section 12.4).

### 5.2 MCL injury

- **What:** sprain or tear of the medial collateral ligament, graded 1 (fluid
  around an intact ligament) to 3 (complete tear).
- **On MRI:** best on coronal images: fluid around the ligament ("periligamentous
  oedema"), thickening, or discontinuity.
- **In reports:** "MCL sprain", "medial kollateral ligamende incelme ve
  periligamentöz ödem" (Turkish: thinning and oedema around the ligament).
- **Our difficulty:** the rarest finding (9 positives of 58), so every error moves
  its score a lot.

### 5.3 and 5.4 Medial and Lateral Meniscus tear

- **What:** a split in the meniscus.
- **On MRI:** radiologists grade meniscal signal. A tear is defined as abnormal
  bright signal that **reaches the articular surface** ("grade 3"). Signal inside
  the meniscus that does not reach the surface ("grade 1 or 2") usually means
  **degeneration**, not a tear. Many radiologists require it on at least two
  slices before calling a tear.
- **In reports:** "tear of the posterior horn", "rotura del menisco interno"
  (Spanish *interno* = medial, *externo* = lateral), "Innenmeniskusriss" (German,
  one compound word), "grade II dejenerasyon" (Turkish: degeneration).
- **Our difficulty:** tears are often described without the word "tear" ("signal
  extending to the articular surface"), and degeneration may or may not have been
  labelled positive.

### 5.5 to 5.7 Medial OA, Lateral OA, PF OA (osteoarthritis)

- **What:** "wear and tear" arthritis in a compartment: cartilage loss, bone spurs
  (**osteophytes**), a narrowed joint space, and changes in the bone under the
  cartilage (subchondral sclerosis and cysts).
- **On MRI:** thinned or missing cartilage, osteophytes at the joint margins,
  subchondral oedema and cysts.
- **In reports:** rarely "medial osteoarthritis". Usually **damage plus place**:
  "full thickness cartilage loss of the medial femoral condyle", "chondropathy
  grade 2 of the lateral patellar facet", "Gevorderd lateraal femorotibiaal
  kraakbeenlijden" (Dutch: advanced lateral femorotibial cartilage disease).
- **Our difficulty:** the biggest vocabulary problem in the project. Searching
  for whole phrases found Medial OA in **0.7%** of studies when the true rate was
  26% (Section 12.5).

### 5.8 Effusion

- **What:** more fluid in the joint than normal.
- **On MRI:** bright fluid distending the suprapatellar recess on
  fluid-sensitive images.
- **In reports:** "joint effusion", "derrame articular", "Gelenkerguss", "eklem
  sıvısı artışı". Often qualified: "small", "minimal", "physiologic".
- **Our difficulty:** a small amount is normal. Whether "small effusion" counted
  as positive had to be tested, not assumed (Section 12.7).

### 5.9 Synovitis

- **What:** inflammation of the synovium.
- **On MRI:** truly separating inflamed synovium from fluid needs an injected
  contrast agent (gadolinium), which routine knee MRI does not use. Without it,
  radiologists describe **synovial thickening**, **Hoffa fat-pad oedema**, or
  simply a large effusion with debris.
- **In reports:** the word "synovitis" is often absent. In the ground truth,
  Synovitis is present in **63%** of studies with Effusion but only **22%** of
  studies without, so the two are tightly linked.
- **Our difficulty:** our weakest label (F1 0.58). Most misses never use the
  word.

### 5.10 Baker's cyst

- **What:** a fluid-filled popliteal cyst (Section 3.8).
- **On MRI:** a bright, well-defined fluid collection at the back of the knee,
  best on axial images, between the medial gastrocnemius and semimembranosus.
- **In reports:** "Baker cyst", "quiste de Baker", "popliteal cyst",
  "Bakerzyste".
- **Our difficulty:** the label is fairly easy to extract (distinctive name), but
  the cyst sits at the image edge, so small crops or resizing could lose it.

### 5.11 Contusion (bone bruise)

- **What:** injury to the bone's inner lattice (trabecular micro-fractures) with
  bleeding and oedema, but **no break in the bone's outer shell**.
- **On MRI:** a bright, fuzzy patch in the marrow on fat-suppressed images.
  Location tells the mechanism: pivot-shift bruises point to an ACL tear, and
  medial patella plus lateral femoral condyle bruises point to a dislocated
  kneecap.
- **In reports:** "bone contusion", "bone marrow oedema", "edema óseo",
  "Knochenmarködem".
- **Our difficulty:** bone marrow oedema also occurs **beside osteoarthritis and
  fractures**, where it is part of that finding and not a separate contusion. The
  ground truth labels it that way (Section 12.6).

### 5.12 Fracture

- **What:** a break in the bone.
- **On MRI:** a **dark line** crossing the bright oedema on fluid-sensitive
  images, or a step in the cortex. Types seen in this data include tibial plateau
  fractures, avulsions and **insufficiency fractures** (weak bone giving way under
  normal load, common in older patients).
- **In reports:** "fracture line", "fractura", "kırık", "Fraktur",
  "insufficiency fracture".
- **Our difficulty:** extracted in only 5.8% of studies against 31% in the
  labelled sample, so either the labelled sample is fracture-heavy or we miss
  phrasings.

---

## Chapter 6. Radiology reports as data

### 6.1 How a report is built

A typical structured report:

```
Exam / Technique:   MRI right knee, sequences ...
Indication:         Knee pain, ? meniscal tear         <- the QUESTION asked
Comparison:         none
Findings:           ... structure by structure ...     <- what was SEEN
Impression:         1. Tear of the posterior horn ...  <- the summary
```

Only Findings and Impression describe the patient. The Indication describes what
the referring doctor *wondered about*. One Dutch report in the data asks
whether there is a medial meniscal tear and then has an **empty** findings
section. Reading the question as an answer would label a tear nobody
saw.

### 6.2 The four ways a report says "no"

This was the central difficulty. Each language says "absent" differently:

| Mechanism | Example | Why a keyword search fails |
|---|---|---|
| **Negator first** (prepositive) | "no tear", "sin rotura", "kein Erguss" | the finding's word is right there |
| **Negator last** (postpositive, Turkish) | "Retinaküler devamsızlık **yoktur**" | scanning forward from the negator finds nothing |
| **Normality assertion** | "LCL und MCL **intakt**", "menisküs **normaldir**", "señal conservada" | nothing is negated; the report asserts the structure is fine |
| **Pseudo-negation** | "tear **cannot be excluded**", "no se puede descartar" | contains a negator but means the opposite |

Plus **hedging** ("possible", "likely", "suggestive of", "verdacht auf"), which
means "probably yes".

### 6.3 Morphology: words that change shape

- **Turkish** glues suffixes onto nouns: *kondil* (condyle) becomes *kondilde*
  (in the condyle).
- **German** declines adjectives: *mediale* becomes *medialen*.
- **German and Dutch** fuse words: *Innenmeniskusriss* = *Innenmeniskus* (medial
  meniscus) + *Riss* (tear).
- **Greek** reports were sometimes typed with the micro sign (µ, U+00B5) instead
  of the Greek letter mu (μ, U+03BC). They look identical and are different
  characters to a computer.

---

# PART III. THE AI

## Chapter 7. Core machine-learning ideas

### 7.1 Learning from examples

A machine-learning model is a function with millions of adjustable numbers
(**parameters** or **weights**). Training shows it examples (**inputs**) with the
right answers (**labels** or **targets**), measures how wrong it is (the
**loss**), and nudges every weight slightly in the direction that reduces the
loss. Repeat thousands of times and the function learns the pattern.

### 7.2 Train, validation, test

| Set | Used for | Rule |
|---|---|---|
| **Training** | adjusting the weights | the model sees these |
| **Validation** | choosing between models and settings | the model never trains on these |
| **Test** | the final, one-time measurement | nobody looks until the end |

The reason: a model can **memorise** its training examples instead of learning
the general pattern (**overfitting**). Only examples it has never seen can tell
the difference. And if you keep choosing settings based on the validation score,
you slowly tune to the validation set too, so its score becomes optimistic. That
is why we keep the 58 real labels out of every decision (Section 14.1). You can
watch overfitting happen in our own training run in Section 14.9.

**Data leakage** is when information from the evaluation data sneaks into
training. It produces wonderful scores that collapse on the real test. Keeping
the 58 out of training, and out of checkpoint selection, prevents it here.

### 7.3 Weak supervision and label noise

When real labels are scarce, you create approximate labels from a cheaper source.
Ours is the report. Those labels are **noisy**: sometimes wrong. Two lossy steps
stack:

```
report  --(our reader, F1 0.65)-->  derived label  --(image model)-->  prediction
```

The image model cannot be more right than its targets on average. It can,
however, *average out* random errors across thousands of examples, which is why
weak supervision works at all. Systematic errors (always missing the same
phrasing) it learns faithfully. That makes the label reader's biases more
dangerous than its random mistakes.

### 7.4 Soft targets

Instead of telling the model "this is definitely a tear (1.0)", you can say "this
is probably a tear (0.95)" or "we are guessing it is absent (0.10)". These **soft
targets** encode how much we trust each derived label, so the model is pushed
hard where the report was clear and gently where it was not. Section 14.3 lists
ours.

---

## Chapter 8. How we measure

### 8.1 The confusion matrix

For a yes/no prediction:

|  | Truth: present | Truth: absent |
|---|---|---|
| **We said present** | **TP** true positive | **FP** false positive (invented a finding) |
| **We said absent** | **FN** false negative (missed one) | TN true negative |

### 8.2 Precision, recall, F1: for yes/no decisions

- **Precision** = TP / (TP + FP). When we say "present", how often are we right?
- **Recall** = TP / (TP + FN). Of the real findings, how many did we catch?
- **F1** = the harmonic mean of the two: 2 x P x R / (P + R). It is high only
  when both are high.

We use these to score the **label reader**, because it outputs 0 or 1.

**The trap we fell into (Section 17):** if a finding produces no positives at
all, its precision is 0/0, undefined. Dropping undefined findings from the average
makes a broken reader look good. It once hid a real improvement behind an
apparent 0.006 change. **A finding that finds nothing scores F1 = 0**, and the
macro average is always over all twelve.

### 8.3 AUC-ROC: for rankings

The **image model** outputs a probability, not a yes/no, and the competition
scores the ranking. Imagine sorting all studies by predicted probability of, say,
ACL tear:

```
highest ------------------------------------------------ lowest
  +  +  -  +  +  -  +  -  -  -  +  -  -  -  -        (+ = real tear)
```

AUC is the probability that a randomly chosen **+** sits above a randomly chosen
**-**. All + above all - gives 1.0. Random order gives 0.5. Below 0.5 means the
model has it backwards.

Two useful properties:
1. **No threshold needed.** You never decide "above 0.3 means tear".
2. **Insensitive to calibration.** Probabilities of 0.9 and 0.8 rank the same as
   0.51 and 0.50. Only the order counts.

**Macro AUC** averages the twelve per-finding AUCs equally.

### 8.4 Why counts sit beside every rate

With 58 studies, rates are very uncertain. 95% confidence intervals for numbers
we actually measured:

| Measurement | Value | 95% interval |
|---|---|---|
| MCL recall, 7 of 9 | 0.78 | roughly 0.45 to 0.94 |
| ACL recall, 19 of 24 | 0.79 | roughly 0.60 to 0.91 |
| An AUC of 0.70 on MCL (9 positives, 49 negatives) | 0.70 | roughly 0.50 to 0.90 |
| An AUC of 0.70 on Effusion (35 positives, 23 negatives) | 0.70 | roughly 0.57 to 0.83 |

So a change of 0.02 in one finding on the 58 is usually noise. Every table we
print shows TP/FP/FN counts next to the rates so you can see how few studies a
percentage rests on. The **hypothesis tests** (Section 12.7) require a change of
at least **two studies** before calling anything real.

### 8.5 Two validation sets, two questions

| Set | Size | Labels | Answers |
|---|---|---|---|
| **Derived validation** | 434 studies | from our report reader (noisy) | "Is the model learning?" |
| **REAL validation** | 58 studies | expert labels (true) | "Is it actually right?" |

The derived set is large but noisy. The REAL set is true but small. We pick the
best checkpoint using the **derived** score and **report** the REAL score. Using
the REAL score to pick would make it optimistic.

---

## Chapter 9. Deep learning for images

### 9.1 An image is a grid of numbers

A 160 x 160 slice is 25,600 numbers from 0 (black) to 255 (white). The model sees
nothing else. Everything it "knows" about knees it must learn from patterns in
those numbers.

### 9.2 Convolutional neural networks (CNNs)

A **convolution** slides a small filter (say 3 x 3 numbers) across the image and
at each position computes a weighted sum. With the right numbers, a filter
responds to an edge, a line or a texture. A CNN stacks many layers of learned
filters:

```
pixels -> edges -> textures -> shapes -> "ligament-like band", "bright blob in bone"
```

Early layers learn generic features. Later layers combine them into
task-specific ones. Between layers, the image is gradually shrunk (downsampled),
so later filters see a larger area.

### 9.3 ResNet18

**ResNet** (residual network) adds **skip connections**: each block learns a
correction to its input rather than a whole new output. This made deep networks
trainable. **ResNet18** has 18 layers and **11.7 million parameters**, small by
modern standards. It turns a 2-D image into a **512-number summary** (a
**feature vector**).

**Why ResNet18:** small enough to train in minutes per epoch on a free T4 GPU,
well understood, and pretrained weights are freely available (allowed under rule
2.6). Bigger networks are an obvious later experiment once the pipeline is
proven.

### 9.4 Pretraining and transfer learning

Training 11.7 million weights from random numbers needs enormous data. Instead we
start from weights **pretrained on ImageNet**: 1.2 million everyday photos. Those
weights already detect edges, textures and shapes. Fine-tuning them on knees is
far faster and more data-efficient than starting from scratch. That is **transfer
learning**, and the reason the training notebook needs Internet once: to download
those weights.

Two adaptations:
- MRI is **greyscale**; ImageNet is colour. We copy the single channel into all
  three colour channels.
- Pixel values are scaled to the brightness statistics ImageNet networks expect
  (mean 0.449, standard deviation 0.226 on a 0 to 1 scale).

### 9.5 From one image to a whole study: attention

A study is not one image. It is 3 planes x 24 slices = **72 images**. A meniscal
tear might be visible on 2 of them. How do you combine 72 feature vectors into one
prediction?

- **Average them:** a finding on 2 slices is diluted 36-fold. Poor.
- **Take the maximum:** sensitive, but brittle to one noisy slice.
- **Learn which slices matter:** this is **attention**. A small network gives
  each slice a score, the scores become weights that sum to 1, and the study
  summary is the weighted average. Slices with a finding get high weight.

This is a standard technique for "a bag of images with one label" (**multiple
instance learning**). We use the **gated** version, where two small layers
multiply together to form the score. It is more expressive than a single layer.

### 9.6 Multi-label output: sigmoid, not softmax

Findings are **not** mutually exclusive: a knee can have an ACL tear, a meniscal
tear and an effusion at once. So each of the twelve outputs gets its own
**sigmoid** (squashing to 0 to 1 independently). A **softmax** would force the
twelve to compete and sum to 1, which is wrong here.

---

# PART IV. WHAT WE BUILT

## Chapter 10. The working setup

### 10.1 Repository

GitHub repo (public since the competition ended) `wonderful-coyote/rsna-knee-abnormality-detection`:

```
kaggle/                         <- THE LIVE PIPELINE: paste each into one Kaggle cell
  01_look_at_the_data.py          diagnostic: what is in the data
  02_read_the_reports.py          diagnostic: languages, headings, negation
  03_which_knee.py                diagnostic: where is left/right recorded
  04_inspect_series.py            diagnostic: which plane every slice of one study really is
  labels_from_reports.py          STEP 1: reports -> labels (rule reader)
  labels_llm.py                   STEP 1b: reports -> labels (language model)
  preprocess_images.py            STEP 2: DICOMs -> image cache
  train_image_model.py            STEP 3: labels + cache -> model
  make_submission.py              STEP 4: model + test -> submission.csv
tests/                          <- 257 automated tests, run locally on synthetic data
docs/                           <- competition facts, data facts, this guide + its web version,
                                   EXPERIMENTS.md (every result, for the paper)
CLAUDE.md                       <- standing instructions every Claude session reads first
COPYRIGHT.md                    <- ownership notice and what would change it
src/, notebooks/, resources/    <- an earlier modular library (see 10.4)
```

### 10.2 The four-notebook pipeline

```
 1 labels_from_reports    CPU  Internet off   train.csv reports   -> labels_from_reports.csv
 2 preprocess_images      CPU  Internet off   569 GB of DICOMs    -> 8.1 GB image cache
 3 train_image_model      GPU  Internet ON    labels + cache      -> knee_model_best.pt
 4 make_submission        GPU  Internet OFF   model + test DICOMs -> submission.csv
```

Steps 1 and 2 are independent and can run at the same time. Each later step
reads an earlier step's **saved output**: click **Save Version, then Save & Run
All**, then in the next notebook use **+ Add Input, Your Work** and pick it.
Nothing is ever downloaded or uploaded.

### 10.3 The rules we work by in Kaggle

1. **One notebook = one cell = one script.** An early version chained cells, each
   patching the last. When Kaggle restarted the kernel, later cells referenced
   variables that no longer existed (`NameError: 'before'`), and Save & Run All
   stops at the first error. One self-contained file cannot fail that way.
2. **Replace, never append.** To update a notebook, replace the whole cell.
   Kaggle keeps every saved version, so nothing is lost.
3. **Check the version line.** Every script prints its version first, for
   example `preprocess_images.py  v2  (2026-09-23)`. This exists because an old
   github.dev tab once served a stale copy that was run by mistake.
4. **Trial first, then commit.** Long jobs run on a small slice interactively
   (`LIMIT = 50`, or stopping after epoch 0). The full run is then a background
   Save & Run All. The trial catches setup mistakes in seconds instead of hours.

### 10.4 What happened to the earlier library

Before the data was measured, the repo was scaffolded as a modular Python
package (`src/`), including a second label extractor that would send every report
to a large language model through a paid batch API, with a "disagreement queue"
for human review of the reports where the two extractors disagreed. It is tested
and still in the repo. We then restarted around self-contained, paste-able
scripts (your request: only `.py` files, copy-paste, no uploads), and **the
language-model path in `src/` was never run.** The language-model reader the
live pipeline now uses is a separate, new script, `kaggle/labels_llm.py`, which
runs an open model inside Kaggle (Section 12.9).

---

## Chapter 11. Stage 0: reconnaissance

**Principle: you cannot model a problem you have not looked at.** Two diagnostic
scripts ran before any modelling.

`01_look_at_the_data.py` found the mount path, listed files, counted labelled
studies, printed a real report and drew slices. It surfaced:
- the **58-label** fact (Section 2.1);
- that the mount sits at `/kaggle/input/competitions/<slug>`, one level deeper
  than usual, so every script **searches** for its files instead of hard-coding
  a path;
- that file and folder names are dotted UIDs, so Python's `Path.suffix` returns
  a chunk of the UID rather than ".dcm". Files are identified by
  `name.endswith(".dcm")` instead.

`02_read_the_reports.py` measured the language mix, report lengths, how often
headings exist, and how common negation is (Section 2.3). Its conclusions set
the label reader's design:
1. build vocabulary for the top languages first;
2. handle negation before anything else (69% of reports negate);
3. headings must be optional (54% lack a Findings heading);
4. very short reports mean "cannot extract", not "all normal".

---

## Chapter 12. Stage 1: labels from reports

### 12.1 The options we considered

| Option | Cost | Strength | Weakness |
|---|---|---|---|
| **1. Rule-based reader** | free, offline, seconds | every label traceable to the words that produced it | high effort per language; recall limited by vocabulary |
| 2. Language-model reader | about $15 in API fees, needs Internet | handles negation and languages well | errors are silent and systematic; hard to inspect |
| 3. Hand-label a few hundred | 10 to 25 hours | best quality | cannot reach 4,349; not a primary strategy |

We built Option 1, measured it against the 58 every round, and improved it round
by round. It fits the Kaggle-only, copy-paste workflow, costs nothing, and every
decision it makes can be explained.

### 12.2 How the reader works, step by step

For each report:

1. **Normalise the text** (`fold`): lowercase, strip accents (so "señal" matches
   "senal"), map Turkish dotless ı to i, and fix the Greek micro-sign and
   final-sigma traps.
2. **Drop sections that are not findings.** Headings such as Indication,
   Technique, Comparison, Klinische inlichtingen and Tetkik protokolü are removed
   with their text.
3. **Split into units** (sentences). If a line ends with a colon and is short
   (a heading like "Lateral compartment (meniscus, ligament, cartilage):"), it is
   glued onto the next **three** lines. Structured reports write the place as a
   heading and the damage below it, so without this they were invisible. The
   three-line limit stops one heading claiming the whole report.
4. **For each finding, look for matches** of three kinds:
   - **direct** terms that alone mean present ("joint effusion", "Bakerzyste");
   - **anatomy plus pathology** in the *same unit* ("medial meniscus" and
     "tear"), so a tear in one sentence cannot attach to a structure the next
     sentence calls normal;
   - **compound** words (anatomy + tear stem fused, "innenmeniskusriss").
5. **Decide the polarity** of each match: negated, asserted normal, hedged or
   positive (Section 12.3).
6. **Record a verdict and a basis** (Section 12.4).

### 12.3 Negation, in detail

- **Forward scope:** from a prepositive negator ("no", "sin", "kein", "geen",
  Greek "δεν") the negation covers up to **120 characters** forward, stopping at a
  full stop, semicolon, colon, newline or a contrast word ("but", "pero",
  "aber", "maar"). 120 because "sin caracteres propios de rotura" puts four words
  between negator and finding, and list negations ("ni ... ni ...") run long.
- **Backward scope:** from a Turkish postpositive ("yoktur", "izlenmedi",
  "saptanmadı") the negation covers the text *before* it.
- **Normality assertions** ("normal", "intact", "intakt", "normaldir",
  "conservada", Greek "φυσιολογικά") make a structure negative when no damage
  word is present. "Abnormal" contains "normal", so anything matching
  "abnormal/anormal" is excluded first.
- **Pseudo-negations** ("cannot be excluded", "no se descarta", "nicht
  auszuschließen") are matched first and cancel the negator inside them.
- **The damage word carries the polarity, not the structure.** "Menisco
  lateral ... sin signos de rotura" names the meniscus plainly and denies the
  tear, so the tear decides.

### 12.4 Pattern-matching safety

- **Word boundaries on both sides, always.** Without them, "sin" matches inside
  "sinovitis", "no" inside "nodular", and "normal" inside "abnormal". A rule that
  silently stops firing looks exactly like a finding that is never present.
- **Longest phrase first**, so "sin signos de" wins over "sin".
- **Suffix tolerance for names, not damage.** Anatomy and direct terms of 5+
  letters may carry up to 4 extra letters (Turkish and German grammar). Short
  abbreviations (ACL, MCL, LCA) stay strict, or they start matching inside
  unrelated words. Damage words stay strict too, so "tear" cannot become
  "tearing".
- **Tears described without the word.** For menisci, phrases that *are* the
  radiological definition count: "extending to the articular surface", "grade 3
  signal", "bucket handle", "parrot beak", "root tear".
- **Osteoarthritis as damage plus place.** Cartilage damage words (chondral
  defect, osteophyte, chondropathy, kraakbeenlijden, ...) plus a compartment site
  (medial femoral condyle, patellar facet, trochlea, ...).

### 12.5 The basis: why each label is what it is

Every label is saved with a reason, so errors can be debugged and so training can
trust each kind differently:

| Basis | Meaning | Label |
|---|---|---|
| `asserted` | damage found and not negated | 1 |
| `hedged` | as above, but qualified ("possible", "likely") | 1 |
| `denied` | explicitly negated, or called normal | 0 |
| `suppressed` | matched, but belongs to another finding (Section 12.6) | 0 |
| `mentioned_only` | the structure was named, but no damage word matched: **the signature of a vocabulary gap** | 0 |
| `absent` | nothing about it at all | 0 |
| `no_text` | no readable findings | unknown |

The run prints the largest `mentioned_only` counts. PF OA (656 studies), Medial
Meniscus, ACL and Lateral OA top the list. Those are where missing vocabulary
most likely hides.

### 12.6 Context suppression: Contusion

Every early Contusion false positive had the same shape: the bone marrow oedema
belonged to something else ("full thickness cartilage loss ... with subchondral
cyst", "insufficiency fracture ... with adjacent bone marrow oedema"). In the
ground truth, marrow oedema beside **osteoarthritis or a fracture** is *not*
labelled a contusion. So a Contusion match is suppressed when the same unit also
names cartilage damage or a fracture. Contusion precision rose from 0.45 to 0.59.

### 12.7 The hypothesis harness

Some patterns in the errors suggested guesses about **how RSNA labelled**. A
guess drawn from five examples must not rewrite 4,407 labels. So each guess
became a switch, **off by default**, tested against all 58 at the end of every
run:

| Hypothesis | TP | FP | FN | Net studies | Verdict |
|---|---|---|---|---|---|
| Synovitis whenever there is an effusion | 13 -> 20 | 5 -> 22 | 14 -> 7 | -10 | **Contradicted** |
| "Mild" bone oedema is not a contusion | 10 -> 8 | 7 -> 4 | 9 -> 11 | +1 | **Contradicted** (F1 fell) |
| A "trace" effusion is not an effusion | 26 -> 16 | 13 -> 4 | 9 -> 19 | -1 | **Contradicted** |

The verdict uses **net studies corrected** (fixed minus broken), requiring at
least two before calling a change real, with F1 as a guard. An earlier version
used F1 alone, and F1 is 0 whenever TP is 0: a test that removed 14 false
positives while touching no true ones scored "0.00 -> 0.00, inconclusive". A test
that cannot see an obvious improvement is not a test.

**All three were contradicted, and that is a success.** Each was plausible, and
each would have made the labels worse. Only testing caught it. All three switches
stay off.

### 12.8 The results

**Progress, same twelve findings, same 58 studies:**

| Round | Main change | Macro F1 | TP | FP | FN |
|---|---|---|---|---|---|
| 3 | first version | 0.476 | 108 | 45 | 132 |
| 4 | OA rebuilt as damage + place; English "not" added | 0.577 | 127 | 55 | 113 |
| 6 | headings, Turkish and German morphology | 0.606 | 132 | 58 | 108 |
| 7 | Greek; context suppression | 0.644 | 143 | 57 | 97 |
| 8 | direct-term suffixes (Hoffa fat pad); hypotheses tested | **0.650** | **147** | **60** | **93** |

**Final per-finding agreement (v8):**

| Finding | Pos | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| ACL | 24 | 19 | 2 | 5 | 0.90 | 0.79 | **0.84** |
| Effusion | 35 | 26 | 13 | 9 | 0.67 | 0.74 | 0.70 |
| MCL | 9 | 7 | 5 | 2 | 0.58 | 0.78 | 0.67 |
| Medial Meniscus | 26 | 15 | 5 | 11 | 0.75 | 0.58 | 0.65 |
| Lateral Meniscus | 23 | 13 | 4 | 10 | 0.76 | 0.57 | 0.65 |
| Lateral OA | 11 | 7 | 4 | 4 | 0.64 | 0.64 | 0.64 |
| Baker's | 12 | 7 | 3 | 5 | 0.70 | 0.58 | 0.64 |
| PF OA | 21 | 12 | 5 | 9 | 0.71 | 0.57 | 0.63 |
| Fracture | 18 | 10 | 4 | 8 | 0.71 | 0.56 | 0.63 |
| Medial OA | 15 | 8 | 3 | 7 | 0.73 | 0.53 | 0.62 |
| Synovitis | 27 | 13 | 5 | 14 | 0.72 | 0.48 | **0.58** |
| Contusion | 19 | 10 | 7 | 9 | 0.59 | 0.53 | **0.56** |

**How to read it:** precision is higher than recall almost everywhere. When the
reader says "present" it is usually right. Its weakness is **missing** findings
it has no words for. That is the expected shape for a rule-based reader.

**Honest caveat:** the 58 were used both to *improve* the reader (we read its
errors) and to *measure* it. So 0.650 is somewhat optimistic. On new reports it
is probably a little lower.

**Open lead:** several Medial Meniscus misses are reports that call the meniscus
**degenerated** rather than torn: Turkish "grade II dejenerasyon", Croatian
"degenerativno promijenjen", Greek "εκφύλιση". The ground truth may count
degeneration as positive. That is the next hypothesis to test, with the same
harness.

### 12.9 A second reader: a language model

`kaggle/labels_llm.py` asks an open language model, **Qwen3-8B**, to read every
report and say, for each finding, whether the report calls it **present**,
**uncertain**, **absent**, or does **not mention** it. It runs inside a Kaggle
notebook on two T4 GPUs.

**Why an open model run inside Kaggle.** The competition host has confirmed that
sending reports to a commercial AI service is allowed (rule 2.6.b; see mistake 24,
where I had said otherwise). We still run an open model, for two reasons: it is
**free**, and it is **repeatable**. A journal reviewer can re-run exactly this
model in five years; a commercial model version can be retired, which would make
the labels impossible to reproduce. Qwen3-8B is Apache-2.0 licensed, which
satisfies rule 3.6.c.

**What it carries over from the rule reader.** The prompt's definitions encode
what the hypothesis tests established about how the expert labels were made:
small effusions count, synovitis is not inferred from effusion alone, and marrow
oedema attributed to osteoarthritis or fracture is not a contusion.

**What it measures that nothing did before:**
- **Target AUC** for every label source, the same measure leading teams quote:
  statuses become scores (present 1, uncertain 0.6, silent 0.25, absent 0) and AUC
  is computed against the 58. Our rule reader, any public label set attached
  (pilkwang's and Steven's LLM labels are public), and the new reader are all
  scored identically.
- **Report silence:** of the expert-positive studies, how many reports say
  nothing about the finding. No text reader can recover those; only the image
  model can. Others report silence on about half the Synovitis positives.
- **The degeneration hypothesis:** the model separately records meniscal
  degeneration without a tear, so we can test whether the expert labels count it.

**Design for trust.** The trial reads only the 58 first (about 10 minutes) and
prints its speed. Every answer is saved as it arrives, so a run that hits the
9-hour limit resumes where it stopped. A reply that cannot be read is recorded
as a failure, never guessed at. The output file has exactly the rule reader's
format, and training v4 has a `LABELS_FILE` setting to choose between them.

**First attempt (v1): 1,447.6 seconds per report.** After 8 reports the trial
projected about 20 hours for the 58, so it was stopped. The model needs 16.4 GB
and one T4 holds about 15 GB. When a model does not fit, the loading library
quietly places the remainder on the CPU, which is hundreds of times slower, and
prints nothing about it. That is the suspected cause (a single GPU or none
selected); v2 confirms or rules it out by printing the GPUs it sees and where
each part of the model landed, and **refuses to run** if any part is on the CPU
or disk. On two T4s, 8 reports should take about 15 seconds (an estimate).

**Second attempt (v2):** both GPUs found, the model split 17 and 23 layers across
them, none on the CPU, and the first batch ran at **3.8 seconds per report**:
about 380 times faster, which confirms the diagnosis. It then **ran out of GPU
memory** on the second batch. Reports are sorted shortest first so each batch
pads less, which means batches grow longer as the run goes on, and the memory a
batch needs grows with its size times its length. v3 keeps room free on each
GPU (the weights may use at most 9 of its ~14.5 GB) and, when a batch still does
not fit, splits it in half and retries instead of crashing.

**Third attempt (v3): the result.** 58 of 58 reports read, **none unreadable**,
5.5 to 5.7 seconds per report. Languages as the model named them: English 28,
Spanish 10, Turkish 6, Croatian 4, Bulgarian 3, Greek 3, Dutch 2, German 2.

| Finding | Expert positives | Silent reports | LLM F1 | LLM target AUC | Rule reader target AUC |
|---|---|---|---|---|---|
| ACL | 24 | 0 | 0.86 | 0.926 | 0.902 |
| MCL | 9 | 0 | 0.60 | 0.874 | 0.906 |
| Medial Meniscus | 26 | 2 | 0.84 | 0.902 | 0.718 |
| Lateral Meniscus | 23 | 1 | 0.75 | 0.781 | 0.825 |
| Medial OA | 15 | 0 | 0.82 | 0.888 | 0.739 |
| Lateral OA | 11 | 2 | 0.69 | 0.868 | 0.773 |
| PF OA | 21 | 5 | 0.73 | 0.825 | 0.739 |
| Effusion | 35 | 0 | 0.81 | 0.674 | 0.604 |
| Synovitis | 27 | 5 | 0.76 | 0.808 | 0.662 |
| Baker's | 12 | 1 | 0.76 | 0.903 | 0.793 |
| Contusion | 19 | 5 | 0.67 | 0.787 | 0.694 |
| Fracture | 18 | 4 | 0.72 | 0.809 | 0.764 |
| **Macro** | 240 | **25** (10%) | **0.751** | **0.837** | 0.760 |

- **The language model is clearly better:** macro F1 0.650 to **0.751**, macro
  target AUC 0.760 to **0.837**, better on 10 of 12 findings. The largest gains are
  where the rule reader's vocabulary was thinnest: Medial Meniscus (0.718 to
  0.902), Synovitis (0.662 to 0.808), Medial OA (0.739 to 0.888).
- **The rule reader still wins on two:** MCL (0.906 against 0.874) and Lateral
  Meniscus (0.825 against 0.781). With 9 and 23 positives those differences are
  within noise, but they are worth keeping in view: the two readers could be
  combined.
- **Report silence is lower than others reported:** 25 of 240 expert-positive
  findings (10%) have reports that say nothing, including 5 of 27 for Synovitis.
  Another team counted 12 of 27 Synovitis positives without an *explicit*
  statement; the language model counts Hoffa's fat pad and synovial thickening as
  synovitis, which is likely the difference in definition.
- **Effusion is the odd one out:** high F1 (0.81) but low target AUC (0.674). Every
  report mentions effusion (0 silent), so the reader calls many studies positive
  that the experts called negative. Another team saw the same (0.696). The experts'
  threshold for "effusion" differs from the reports' wording; that is a definition
  question, not a reading error.
- **Degeneration hypothesis: weakly supported.** Counting meniscal degeneration as
  a weaker positive raises target AUC slightly (Medial 0.902 to 0.911, Lateral 0.781
  to 0.817) with F1 unchanged. Too small a difference on 23 to 26 positives to
  decide on; a candidate for a soft training target, not a rule.

**Caveat:** the prompt's definitions were written using what we had learned from
these same 58 (Section 12.7), so this score is somewhat optimistic, as the rule
reader's was. The model itself was not tuned on them: this was its first run.

**Before the full run (v5): a time budget.** At the trial's speed all 4,407
reports take about 7 hours (an estimate), close to Kaggle's 9-hour limit, and a
background run that is cut off may lose its output entirely. v5 stops starting new
batches after 480 minutes, saves everything read so far, and prints INCOMPLETE
with instructions; the next version, with this one's output attached, continues.
Each version's saved answers include the earlier ones, so only the latest ever
needs attaching.

**The full run (v5) crashed after about 3,000 reports**, on the longest reports
at the end of the length-sorted queue. The batch splitter did split, but each
retry had **less** free memory than the one before: 797, 317, 157, 77, then 15 MB,
until not even one report fitted. Splitting should free memory, so something was
holding it. It was the retry itself: it ran *inside* Python's error handler, and
while an error is being handled Python keeps the whole failed attempt alive,
including its gigabytes of GPU data, so the error can still be inspected. v6
leaves the handler first, then collects the garbage and frees the GPU cache, and
only then retries. A test builds an object inside a failing attempt and checks it
is gone before the retry; the same test run against v5's structure shows it still
alive. And a single report that cannot fit even alone is now recorded as
unreadable instead of ending a multi-hour run.

**Reproducibility, checked.** v6's trial on the 58, in a fresh session, gave
**exactly** the same F1 and target AUC as v3's on every finding, to three
decimals. The model always takes its single most likely answer (greedy decoding,
no sampling), so the same report gets the same label every time. That was
expected; now it is measured, which is what a paper needs. It also shows the
memory fix changed no answers.

**The full run (2026-09-26): all 4,407 studies, none unreadable.**

| | |
|---|---|
| Studies labelled | 4,407 (58 carried over from the trial, 4,349 read in this run) |
| Unreadable replies | **0** |
| Time for the 4,349 | about 6.4 hours: 5.3 s per report on average, 2.9 s for the shortest reports, about 7 s for the longest |
| Memory | from about report 3,200, most groups of 16 overflowed and were read as 8 + 8; no group ever needed to go smaller, and nothing crashed |

- **The v6 fix held.** v5 crashed at about 3,008 in a cascade down to single
  reports. v6 went through the longest reports with every split stopping at
  8 + 8. That is the evidence the fix worked on real data, not only in the test.
- **The score table is the trial's, not a new measurement.** The 58 were read in
  the trial and carried over, so their scores are identical to 12.9's by
  construction. The reproducibility check above is the evidence that re-reading
  them would give the same answers.
- **Which input was attached changed the cost, not the result.** The trial
  version was attached instead of the crashed full run, so the run resumed from
  58 answers, not about 3,000, and re-read 4,349 reports: about 6.4 hours instead
  of about 2 (mistake 30). Because the decoding is greedy, the labels are the same
  either way, and every label now comes from one script version in one run, which
  is cleaner to report.
- **Languages, as the model named them:** English 1,736, Spanish 682, Turkish 546,
  Croatian 380, Greek 321, German 262, Bulgarian 220, Dutch 153, French 81,
  Serbian 26. The earlier character-based guess (Chapter 2) could not name about
  12% and guessed 2.3% Polish; the model names no Polish and 626 reports in
  Croatian, Bulgarian or Serbian, so those were probably the unnamed ones. The
  model's language names have not been checked by hand.

**Improvements for version 7**, for any future re-run; none changes an answer:
1. After a group of 16 overflows, keep using groups of 8 instead of trying 16 and
   failing again: the stretch after report 3,200 would take about a third less
   time.
2. Predict the time left from the recent speed, not the whole-run average: at
   report 3,408 it said "77 min to go" when the recent rate implied about 2 hours.
3. Print which attached file it resumed from and how many answers it held, so a
   wrongly attached version is visible on the first line.
4. Print the right "Next" advice after a full run (v6 prints the trial's advice
   whatever the run was).

Items 1 to 3 are in v7 (Section 12.10); item 4 became a plain instruction to paste
the output back before starting anything.

### 12.10 Version 7: a larger reader and graded answers (L11: failed its rule)

**Why labels, and why now.** After T6 the last four image experiments (DINOv2,
adding the old models, re-centring the crop, more slices) all came in flat. The
labels are the other input, and our label table agrees with the 58 at target AUC
0.837, where another team's best public table reaches 0.899 (Section 15.6).

**What to expect, honestly.** The same team measured what better labels were
worth to a strong model: moving from their 0.855 table to the 0.899 one raised its
gold-58 AUC by only **+0.006** (Synovitis +0.067). Our own swap from the rule
reader to the language model was worth +0.125, but that started from much worse
labels (0.760). So the likely gain from here is small, possibly below what the
58 can see. I recommended this step without saying so: mistake 40. It is still
worth one cheap trial, because the trial decides whether the expensive part
happens at all.

**What v7 changes** (`labels_llm.py v7`):

| Change | Why | Rejected alternative |
|---|---|---|
| **Qwen3-14B, stored in 4 bits** (about 10 GB) instead of Qwen3-8B in 16 bits | a larger model reads negation, hedging and many languages more reliably (to be measured) | 14B in 16 bits needs about 30 GB, more than two T4s hold. 8 bits is known to run slowly on T4s. Qwen3-32B in 4 bits fits (about 18 GB) but downloads about 65 GB and reads about twice as slowly (estimates). Thinking mode writes several times more text per report, so several times the GPU hours |
| **Graded answers:** `present_major` (moderate, large, complete, severe, or no size given) and `present_minor` (trace, small, mild, partial, low-grade) | only ORDER matters to AUC, and v6 tied a trace effusion with a large one. Effusion is v6's worst finding (target AUC 0.674) | a separate size field for every finding: twice the answer length |
| **New file names** `labels_llm2.csv` and `labels_llm2_raw.jsonl`, and every answer records the reader that wrote it | the trial needs v6's output attached for the comparison. With v6's file name, v7 would have **resumed from v6's answers** and skipped every report, and the "new" labels would have been v6's | overwriting v6's file |
| **A verdict against v6**, paired bootstrap on the 58 | the rule is applied by the script, not by eye after the fact | comparing two separate macro numbers, which ignores that both readers are scored on the same 58 |
| Three speed and safety fixes promised in 12.9 | a longer run makes them matter more: after an overflow, later groups start at the size that fitted; time left comes from the recent speed; the first lines name the file resumed from | |

The grade rides in its own column (`{finding}__grade`). The basis column keeps
v6's format, so training reads v7's file with no change, and nothing uses the
grades until a later, separate decision. The grade scores (major 1.0, minor 0.8,
no grade 0.9, hedged 0.6) were fixed before the first run. The graded idea came
from a macro number on the 58 (Effusion 0.674), not from reading individual
studies' errors.

**The plan, with every rule set before its result:**

| Stage | GPU | Goes ahead only if |
|---|---|---|
| 1. Trial: v7 reads the 58 (Internet ON) | about 30 min | always |
| 2. Full run: all 4,407 | about 8 to 14 h (an estimate; the trial prints its own), possibly two sessions, which resume | stage 1: v7's macro target AUC beats v6's (0.837) by **at least 0.02** and the paired 95% interval stays above zero. The rule judges the ungraded score, the one training would use |
| 3. T8 fold 0: the T6 recipe, only `LABELS_FILE = "labels_llm2.csv"` changed | about 1.5 h | stage 2 finishes with few unreadable replies |
| 4. T8 folds 1 to 4, then submit T6 + T8 | about 5.5 h | stage 3: the average of T6 fold 0 and T8 fold 0 beats T6 fold 0 on the 58 by **at least 0.01**, paired, interval above zero |

**Why stage 4 is judged on the 58, not the 870.** The 870's "truth" is itself
report labels. Scored with v6's labels it favours T6, which learned them; scored
with v7's it favours T8. Only the 58 are neutral. A paired comparison on them
narrows the noise to roughly plus or minus 0.0075 (E4's interval), which is why
the margin here is 0.01 rather than 0.02. Stage 4 judges the average because
T6 + T8 is what would be submitted.

**Total if every gate passes:** about 16 to 22 GPU hours, within a week's
allowance, with the deadline on 22 October.

**The trial result (L11, 2026-09-29): FAIL. No full run; the label track is closed.**

| Finding | Expert positives | v7 AUC | v7 graded | v6 AUC | v7 minus v6 |
|---|---|---|---|---|---|
| ACL | 24 | 0.888 | 0.945 | 0.926 | -0.038 |
| MCL | 9 | 0.908 | 0.929 | 0.874 | +0.034 |
| Medial Meniscus | 26 | 0.916 | 0.934 | 0.902 | +0.014 |
| Lateral Meniscus | 23 | 0.811 | 0.863 | 0.781 | +0.030 |
| Medial OA | 15 | 0.860 | 0.911 | 0.888 | -0.028 |
| Lateral OA | 11 | 0.859 | 0.869 | 0.868 | -0.009 |
| PF OA | 21 | 0.799 | 0.831 | 0.825 | -0.026 |
| Effusion | 35 | 0.652 | 0.742 | 0.674 | -0.022 |
| Synovitis | 27 | 0.721 | 0.720 | 0.808 | **-0.087** |
| Baker's | 12 | 0.922 | 0.929 | 0.903 | +0.019 |
| Contusion | 19 | 0.779 | 0.794 | 0.787 | -0.008 |
| Fracture | 18 | 0.872 | 0.887 | 0.809 | **+0.063** |
| **Macro** | 240 | **0.832** | 0.863 | **0.837** | **-0.005** |

- **The rule's number:** v7 minus v6 = **-0.0049**, 95% interval [-0.0214, +0.0132],
  ahead in only 28% of redraws. It needed at least +0.02 with the interval above
  zero. **The larger model reads no better than the 8B one.** Up on 5 findings,
  down on 7; F1 0.747 against 0.751.
- **Where it differs:** better at Fracture (+0.063) and MCL (+0.034), much worse at
  Synovitis (-0.087). It called 9 of the 27 Synovitis positives silent, against
  v6's 5, so it seems to read the definition more literally (for example, not
  counting Hoffa's fat pad changes). That is a guess from the counts; no report was
  read to check it.
- **The grades do carry information:** graded v7 minus v6 is **+0.0257**, interval
  [+0.0083, +0.0437]. Effusion rose from 0.652 to 0.742 when small ranked below
  large. **This does not change the verdict.** The rule judged the ungraded
  score, fixed before the run, because that is what training reads. Switching to
  the graded number after seeing it would be exactly what a pre-set rule exists
  to stop. There are two further reasons not to chase it:
  - Some of the gain is mechanical: any tie-breaker that is at all related to the
    truth raises a ranking score.
  - Grades would only reach the model through soft targets, a separate untested
    change. It would sit on top of a 12.9-hour full run, for a label gain of a size
    that moved another team's model by +0.006.

  It is recorded as a lead, not a result. Any test of it would be judged on
  these same 58, which have now suggested it.
- **Degeneration hypothesis, again:** counting meniscal degeneration now slightly
  *lowers* AUC (Medial 0.916 to 0.914, Lateral 0.811 to 0.794). v6 had shown a
  small rise. Both are noise-sized; the hypothesis stays unsupported.
- **Cost of finding this out:** about 30 GPU minutes, against about 16 to 22 hours
  if every stage had run on hope. Speed was 10.6 s per report (twice v6's), so a
  full run would have taken about 12.9 hours over two sessions.


---

## Chapter 13. Stage 2: preprocessing the images

**Goal:** turn 569 GB of mixed DICOMs into one small, consistent array the model
can read quickly, identically for training and test.

**Result on the real data:** 4,407 studies in **34 minutes** on 4 CPU cores, all
three planes found in **100%** of studies, **zero** unreadable series, an **8.1
GB** cache.

### 13.1 Choosing one series per plane

A study has about 5.5 series. For each plane (sagittal, coronal, axial) we take
the first **fluid-sensitive** series, falling back to any series in that plane.
Fluid-sensitive sequences show most of our twelve findings best (Section 4.2).

### 13.2 Putting slices in anatomical order

File names say nothing about order, and sorting by z only works for axial
stacks. The pipeline:
1. computes the **slice normal** (the cross product of the image's row and column
   directions);
2. finds which patient axis that normal mostly points along (x for sagittal, y
   for coronal, z for axial);
3. sorts slices by their raw coordinate on that axis.

Sorting by position *along the normal* sounds equivalent but is not: the normal's
sign depends on how each scanner describes the image, so the same knee could come
out in opposite orders on two scanners. A test pins this (Section 16).

### 13.3 Keeping 24 slices

We keep **24 evenly spaced slices** per plane. Most series have 24 to 31, so
little is lost. A 160-slice series (likely a 3-D acquisition) is subsampled. Only
the headers are read for all slices, and pixels only for the 24 kept, which made
preprocessing several times faster.

**Trade-off:** a tear may show on only two adjacent slices. Keeping every slice is
a later experiment, limited by the 20 GB output cap.

### 13.4 Resizing to 160 x 160

Every slice is shrunk to 160 x 160 with area averaging (`INTER_AREA`, which
avoids jagged artefacts when shrinking). A 640-pixel slice becomes about 1.1 mm per
pixel. That is small enough to train quickly and is a deliberate starting point.
Thin tears may blur at this size, and raising it is a measured experiment for
later.

### 13.5 Making every image the same way round

Scanners disagree about which way an image's rows and columns run. If the row
direction points towards the negative end of its main axis, we flip the image
horizontally; same for columns, vertically. After this, a given pixel position
means the same place in the body on every scanner. **Consistency matters to the
model more than any particular convention.**

### 13.6 Which knee? Finding the side

**The problem.** The first trial found the side for only **26 of 50** studies,
all from the DICOM `Laterality` tag.

**Why it matters.** Medial and lateral swap image sides between left and right
knees. Medial vs Lateral Meniscus and Medial vs Lateral OA are four of the twelve
scored findings. If the model sees a mix of orientations, it must learn every
finding twice. So we **mirror every left knee into a right knee**, which requires
knowing the side.

**The investigation** (`03_which_knee.py`, 300 training studies) checked three
sources against each other:

| Source | Result |
|---|---|
| A. Every text field in the header | only `SeriesDescription`, in 3 of 144 unknown studies. Not useful. |
| C. The report ("right knee", "sol diz", "Knie links") | states the side in 119 of 300; agrees with the tag 97 to 99%. A good **answer key**, but test has no reports. |
| B. **The knee's x position** | right knees median **-76 mm** (only 2% above zero); left knees median **+78 mm** (99% above zero). **Decisive.** |

**Why position works.** DICOM x increases towards the patient's left, and the
coordinate origin sits near the body's midline. A knee is never on the midline:
it is 7 to 9 cm to one side. So right knees sit at negative x and left knees at
positive x. The explanation is plausible, but the **evidence** is what we trust:
the report answer key confirmed it.

**The rule, in order of trust:**
1. a written side (DICOM tag or description text), if there is one;
2. otherwise, the sign of the image centre's x coordinate;
3. within **20 mm** of zero, unknown (evidence too weak).

**Verified at full scale:** the position rule agreed with the written side on
**2,255 of 2,282** studies that had both (**98.8%**). Final coverage: **4,334 of
4,407 (98.3%)**. The 73 unknowns are simply not mirrored.

**The mirroring itself** happens at training and submission time, not in the
cache: for a left knee, reverse the sagittal slice order (sagittal slices step
along x) and flip coronal and axial images horizontally (their columns run along
x).

**A consequence for augmentation:** random left-right flipping, the most common
image augmentation in deep learning, is **forbidden** here. It would turn medial
into lateral and corrupt four labels.

**A hole in the check above (found and measured 27 Sep).** The 98.8% was
measured on studies that *have* a written side, which are exactly the studies
that do not need the position rule. It says nothing about the roughly 2,000
studies where the rule actually decides. Another team found, from DICOM headers,
that the untagged studies come from sites where x does not encode the side: at a
5 mm margin their calls were 66% "right", against about 50% expected, rising to
99% at 80 mm. If that holds for our data, a large share of the knees we mirror
by position are mirrored the wrong way, which scrambles medial and lateral for
them. `05_check_laterality.py` measures the rule where it is used, against the
side the report states, after checking that answer key on the tagged studies.
Mistake 36.

**The measurement: the rule holds where it is used.**

| Side decided by | Studies | Checkable (report names one side) | Agrees with the report |
|---|---|---|---|
| DICOM tag (the answer-key check) | 2,171 | 982 | 98.3% |
| Description text | 178 | 96 | 97.9% |
| **Position (the rule on its own)** | **1,985** | **595** | **98.0%** |
| of which 20 to 50 mm from x = 0 | 90 | 46 | 93.5% |
| of which 50 to 100 mm | 1,225 | 380 | 97.9% |
| of which over 100 mm | 670 | 169 | 99.4% |

The position rule is as good as the answer key itself (98.0% against 98.3%, so
most "disagreements" are the report's own errors). At most about 40 knees
(0.9%) are mirrored the wrong way: too few to matter. **Mirroring is not the
problem**, and the other team's finding does not carry over to our rule. Why
it differs is not known; one possibility, not tested, is that their x was a
corner of the image, which sits half a field of view (about 75 mm) away from
the knee, where ours is the image centre. Limit: only 30% of position-decided
studies have a report that names one side, so sites whose reports never do
remain unchecked. The lesson of mistake 31 again: another team's result
describes their pipeline; ours had to be measured.

### 13.7 Brightness normalisation

MRI has **no absolute brightness scale**. The same tissue has different values on
different scanners, and the data spans 16 sites. Each series is rescaled: values
below the 0.5th percentile become 0 and values above the 99.5th percentile become
255, linear in between. Using percentiles rather than the minimum and maximum
ignores a few extreme pixels.

### 13.8 The cache

All studies go into **one file**, a NumPy array of shape (4,407, 3, 24, 160,
160) stored as bytes (`uint8`): 1.8 MB per study, **8.1 GB** total. A single
**memory-mapped** file is read piece by piece as needed, so it never has to fit in
memory. A small index CSV records, per study, which planes were found, the side,
where the side came from, the x position, and any errors.

**Parallelism:** 4 worker processes read studies at once, one per CPU core. One
bad study is caught and recorded, and never stops the other 4,406.

### 13.9 Version 4: more pixels on the knee (built; trial next)

**The problem.** v3 shrinks each *whole* image to 160 x 160. A 640-pixel slice
covering 179 mm becomes about 1.1 mm per pixel, and because scanners use
different fields of view and matrix sizes, the scale differs from scanner to
scanner: the same meniscus can be 40 pixels wide on one and 90 on another. The
leading teams feed crops of 336 pixels. Medial Meniscus (0.844) and Lateral
Meniscus (0.775) are still among our weaker findings, and thin tears are exactly
what coarse pixels lose.

**What v4 does**, for each series:

1. Put every slice on a **fixed physical grid**: `CROP_MM / SIZE` = 160 / 224 =
   **0.71 mm per pixel**, whatever the scanner. The `PixelSpacing` tag says how
   many millimetres each original pixel covers, so the resampling factor is
   known exactly. Area averaging when shrinking, linear interpolation when
   enlarging.
2. **Find the knee**: average all kept slices into one image, and take the
   centre of its bright part (anything above 20% of the way from dark to
   bright). MRI background is dark and tissue is not. If that finds almost
   nothing, use the image centre.
3. **Cut a 224 x 224 window** (160 x 160 mm) around that centre, the same
   window on every slice. If the window would run past the image edge it slides
   back inside; a field of view smaller than 160 mm is padded with zeros, never
   stretched.

Everything else is unchanged: series choice, slice order, 24 evenly spaced
slices, orientation flips, laterality, brightness normalisation.

**Sizes, chosen by the 20 GB output limit:**

| Option | Size of the cache | Verdict |
|---|---|---|
| v3: whole image, 160 px | 8.1 GB | scale varies by scanner |
| whole image, 224 px | 15.9 GB | more pixels, but still a different scale per scanner |
| **fixed grid, 224 px over 160 mm (chosen)** | **15.9 GB** | same scale everywhere, 0.71 mm per pixel |
| fixed grid, 336 px | 35.8 GB | does not fit with 3 planes x 24 slices |
| two series per plane in one cache, 224 px | 31.8 GB | does not fit: second series goes in a second notebook |

**A second series per plane, as a second notebook.** The same script with
`SLOT_GROUP = "secondary"` takes, for each plane, the series that is **not**
fat-suppressed (T1, plain PD, T2), which shows anatomy and fracture lines
differently. It writes `cache2_*` files, so both outputs can be attached to one
training notebook without clashing. If a plane has no fat-suppressed series,
the primary cache already used the first plain one, so the secondary starts
from the next and never repeats it.

**Why 160 mm**, a judgement call to be checked: knee fields of view are
typically 140 to 180 mm; the sample slice measured in Chapter 2 covered 179 mm.
160 mm keeps the joint, the patella in front and the popliteal fossa behind
(Baker's cysts), and drops mostly thigh, calf and air. The trial prints every
plane's field-of-view distribution and the share of series that had to be
padded, so the choice is checked on the data, not assumed.

**Checks built in:**
- **Refuses to start** if a full run would exceed 19 GB, instead of failing
  after 40 minutes.
- **Prints the scanners' field of view and pixel size** per plane.
- **Saves and shows a preview image** (middle slice of each plane for four
  studies), because no number can tell you a crop cut the knee in half and one
  glance can.
- **`CROP_MM = None` reproduces v3 pixel for pixel.** The submission script
  shares this code, and the 0.886 model was trained on v3 images; a test
  compares the new code with v3's own code, taken from the git history.

**What had to change elsewhere, and only that:** training v5 copies `crop_mm`
from the cache into the checkpoint, and the submission (v4) reads it back, so
test images are cropped exactly as training images were; checkpoints without it
(the 0.886 model) still get whole images. Training v5 also makes
`labels_llm.csv` the default label file.

**Tests** (synthetic, 230 in total now): the same 30 mm disk scanned at 0.5 and
at 0.25 mm per pixel comes out the same size (19.2 pixels); whole-image mode
does not; an off-centre disk ends up centred; a 50 mm view is padded, not
stretched; a missing `PixelSpacing` falls back to the whole image; the
secondary group never repeats the primary's series (six cases); an oversized
setting is refused before anything is written; and the three scripts run end to
end with cropping on, including the secondary notebook. Each new test was
checked by breaking the feature on purpose: centring on the image instead of the
knee, dropping the physical grid, letting secondary repeat primary, and
stretching a small view each made its test fail.

**Speed:** 0.064 s per series for v3 against 0.099 s for v4 on a local 640 x 640,
30-slice synthetic series. I estimated the full run at 35 to 40 minutes; the
trial measured 1.32 s per study, so about **1.5 hours** for 4,407. The estimate
was too low, and the trial caught it before the full run.

**The trial (50 studies):** all three planes found in 50 of 50, nothing
unreadable, laterality 26/26 agreeing. The scanners' field of view was 150 /
**160** / 180 mm (10th percentile / median / 90th) in every plane, so the 160 mm
crop sits exactly at the median: 22 to 30% of series are padded by about 5 mm a
side, and about 10% lose about 10 mm a side of thigh, calf or air. Their pixels
are 0.31 to 0.33 mm, so 0.71 mm still averages detail away; 336 pixels (0.48 mm)
remains a later option.

### 13.10 Versions 5 and 6: choosing each series by its own geometry

**What the preview showed.** The v4 trial's preview put four studies side by
side, sagittal, coronal and axial. In the fourth, the image in the **coronal**
column looked like a round cross-section of the knee (the femoral condyles, the
popliteal vessels below): what an **axial** image looks like. The crop could not
do that; it only cuts a window. I concluded that the series was labelled
`Coronal` in `train_series.csv` by mistake, and built a check for that. The v5
trial (below) did not support the conclusion.

**How a series' true plane is known.** Each DICOM header says which way the
image's rows and columns run in the patient (`ImageOrientationPatient`). Their
cross product, the **slice normal**, is the direction the stack steps in: mostly
along x (left-right) for sagittal, y (front-back) for coronal, z (head-foot) for
axial. The same fact already sorts the slices (13.2).

**What v5 does** (`CHECK_PLANE = True`): before reading any pixels, it compares
the geometry with the label. If the normal points **clearly** along another axis
(a component of at least 0.8, about 37 degrees), the series is skipped and the
plane's next series is tried; if none fits, the slot stays **empty**. Missing is
better than wrong: the model already ignores a missing plane, but an axial image
in the coronal slot would be read as coronal anatomy. Tilted planes are normal in
knee MRI (sagittal along the ACL, coronal along the back of the condyles), 10 to
20 degrees, which leaves the main component above 0.9, so they are never
overruled; near 45 degrees the geometry cannot decide and the label stands.

**The report counts it**: studies with a wrong label, which label became which
plane, and how many studies were left without that plane.

**Compatibility:** the check is off by default, recorded in the cache config and
carried in the checkpoint (training v6), and the submission (v5) turns it on only
for a model trained with it. The 0.886 model's submission path is unchanged.

**Tests** (238 in total): each plane is recognised straight and tilted 20
degrees, and not at 45; a series labelled coronal but written as axial is
skipped for the plane's next series; with only that series the coronal slot is
empty; with the check off the old choice stands; and a planted mislabelled
series is counted in the report. Disabling the check, or loosening the
threshold to 0.5, made the tests fail.


**The v5 trial: the check found nothing, and the picture did not change.** On
the same 50 studies it reported **0** wrong labels, and the fourth study's
coronal column still showed the same cross-section. So my diagnosis, a wrong
CSV label, was not supported. The check reads only the **first** slice's header,
so three explanations remain: (a) the series' orientation tags are missing or
unclear, so the check had nothing to overrule with; (b) the folder **mixes**
orientations, for example scout images saved inside the coronal series, so the
first slice is coronal but the middle one shown is not; or (c) it is a genuine,
unusual coronal slice and I misread the picture.

**`04_inspect_series.py`** settles it: it reads every header of every series of
one study and prints, per series, the slices grouped by the plane their geometry
says, and which planes the 24 kept slices would be. Mechanism (b) is real in
principle: in a test, one axial slice planted in a coronal folder became **3 of
the 24 kept slices**, and v5's first-slice check did not notice. The v5 check
stays (it is cheap and harmless); what to change next waits for the diagnostic's
answer. Mistake 33.

**The answer: an oblique series, picked because it was listed first.**
`04_inspect_series.py` on that study (10 series) showed every label correct and
nothing mixed in. But its **first** fat-suppressed coronal series was
`LT_t2_tse_fs_cor_obl_ACL`: 16 slices, slice normal (-0.24, **0.84**, -0.48),
tilted about **33 degrees** to follow the ACL, a special-purpose stack
radiologists add to see the ligament along its length. Its middle slice cuts
across the notch and condyles, which is what looked axial. Behind it was the
standard `LT_pd_tse_fs_cor`: 32 slices, normal (-0.18, **0.98**, 0.12), the
workhorse the other findings need. The pipeline took the oblique one only
because it came first in the CSV. Explanation (c) was the nearest: a genuine
coronal-family series, but the wrong one to use.

**Version 6: a standard series before an oblique one.** With `USE_GEOMETRY`
(which replaces v5's `CHECK_PLANE`, since it now does two things), the script
reads the first header of every series of the plane and measures its **tilt**
from the pure plane. A series tilted more than **20 degrees** is oblique; within
each kind (fat-suppressed, or not) standard series go first and oblique ones
after, otherwise keeping the CSV order. Routine knee planes are tilted 5 to 15
degrees and stay standard. The v5 wrong-plane skip is kept. The cost is one
header read per series, no pixels.

**The report** now gives, per plane, the median and 90th-percentile tilt of the
chosen series, how many are still oblique (no standard series existed), and in
how many studies a standard series was chosen over an oblique one listed first.

**Tests** (249 in total): tilt measured straight, at 33 degrees, and without
geometry; ordering within each kind, with obliques last and the secondary group
still never repeating the primary; the Kaggle case rebuilt (an oblique coronal
listed before a standard one) is passed over, and kept when the geometry is not
used. Switching the preference off, or raising the threshold to 40 degrees,
made the tests fail.

**The v6 trial (same 50 studies):** the preview's fourth study now shows a
standard coronal image. A standard series replaced an oblique one listed first
in **4 of 50** studies (2 coronal, 2 axial), about 8%, so an estimated few
hundred of the 4,407 would otherwise have trained on a specialist stack. Five
sagittal and one coronal choice are still oblique because those studies have no
standard series in that plane (a sagittal tilted along the ACL is routine at
some sites). The chosen series' tilt is 7 / 8 / 4 degrees at the median and
17 / 15 / 8 at the 90th percentile (sagittal / coronal / axial), under the
20-degree line. Everything else matched the earlier trials.

**The full runs (4,407 studies each).** Primary: **27 minutes**, 15.9 GB, every
plane in every study, nothing unreadable, laterality exactly as in v2 (98.8%
agreement on 2,282 studies). A standard series replaced an oblique one listed
first in **136** slots (119 coronal, 17 axial), about 3% of studies; 193
sagittal and 134 coronal choices stay oblique because nothing standard exists.
Secondary: **22 minutes**; a second, non-fat-suppressed series exists for
sagittal in **96.7%** of studies, coronal **73.7%**, axial only **19.4%**, and its
preview shows T1 and plain PD images (fat bright, fluid dark), as intended. So
T4 adds an almost complete second sagittal view, most of a second coronal, and
little axial.

**Plan:** T3 trains on the primary v4 cache alone, so it measures more pixels on
the knee and nothing else against T2's 0.874. The crop and the higher
resolution change together, deliberately: they are one idea (more pixels on
the knee), and the crop is what makes 224 fit in 20 GB. T4 then adds the
secondary series. On a 224-pixel cache an epoch should take roughly twice as
long as at 160 (an estimate: twice the pixels per image).

**A suggestion I withdrew before building it.** I had proposed keeping
consecutive slices around the centre of the stack instead of 24 spread evenly.
On a sagittal stack that is wrong: sagittal slices step from one side of the
knee to the other, and the medial and lateral menisci and compartments sit
towards the two ends, so a central block would drop the structures four
findings are about. Most series have 24 to 31 slices, so 24 evenly spaced
already keeps about four in five. Mistake 32.

---

## Chapter 14. Stage 3: training the model

### 14.1 The split

```
4,407 studies
 |-- 58 with real labels  -> REAL validation. NEVER trained on. NEVER used to choose.
 '-- 4,349 report-labelled
      |-- 434 (10%)       -> derived validation: chooses the best epoch
      '-- 3,915           -> training
```

A fixed random seed (42) makes the split identical on every run, so runs are
comparable.

### 14.2 What one training example looks like

- **Input:** a (3, 24, 160, 160) block of bytes: 3 planes x 24 slices. Left knees
  are mirrored first.
- **Plane mask:** 3 true/false values saying which planes exist.
- **Targets:** 12 soft targets.
- **Weights:** 12 values, 0 where the label is unknown (`no_text`), so unknown
  findings contribute nothing to the loss.

### 14.3 Soft targets

| Basis | Training target | Derived-validation target |
|---|---|---|
| asserted | 0.95 | 1 |
| hedged | 0.75 | 1 |
| denied | 0.02 | 0 |
| suppressed | 0.10 | 0 |
| absent | 0.10 | 0 |
| mentioned_only | 0.15 | 0 |
| no_text | (weight 0) | (excluded) |

**These values are judgement calls, not measurements.** They encode "a clear
statement is more trustworthy than silence". They could be estimated from the 58
(how often is an `absent` actually absent?), at the cost of using the 58 once
more. That is a known lever with a known price.

### 14.4 The network, shape by shape

```
input  (B, 3, 24, 160, 160) bytes        B = studies per batch (4)
  -> scale to 0..1, normalise to ImageNet statistics
  -> reshape to (B x 72, 1, 160, 160)    every slice becomes its own image
  -> copy grey into 3 channels
  -> ResNet18 (pretrained)               -> (B x 72, 512)   one summary per slice
  -> reshape to (B, 3, 24, 512)
  -> + plane embedding                   a learned 512-number tag per plane, so the
                                           network knows which view a slice came from
  -> reshape to (B, 72, 512)
  -> gated attention: score = w . (tanh(A f) x sigmoid(G f))   -> (B, 72)
  -> missing planes' slices set to -infinity, then softmax     -> weights summing to 1
  -> weighted sum of slice summaries     -> (B, 512)   one summary per study
  -> LayerNorm, Dropout 0.2, Linear 512 -> 12
  -> 12 logits -> sigmoid -> 12 probabilities
```

- The **same** ResNet18 reads all 72 slices (**shared weights**). It learns one
  way of seeing, applied everywhere.
- The **plane embedding** matters because the same pixel pattern means different
  things in a sagittal and an axial view.
- If a study has **no** readable plane, attention falls back to uniform weights
  instead of producing an error.
- **Dropout** randomly zeros 20% of values during training so the head cannot
  lean on any single feature, which reduces overfitting.

### 14.5 The loss

**Binary cross-entropy** per finding, the standard loss for yes/no probabilities.
It punishes confident wrong answers heavily. Two adjustments:

- **pos_weight:** for each finding, the ratio of negatives to positives in the
  training labels, **clamped between 1 and 10**. Rare findings get their
  positives up-weighted, because the metric weights all twelve equally. The cap
  of 10 exists because the labels are noisy: a huge weight would amplify the
  noise along with the signal.
- **Masking:** multiply by the per-finding weights, so unknown labels contribute
  nothing, and average over what remains.

### 14.6 The optimiser and schedule

| Setting | Value | What it does |
|---|---|---|
| Optimiser | AdamW | adapts the step size per weight; "W" = weight decay done properly |
| Learning rate | 3e-4 peak | how big each correction is |
| Weight decay | 1e-4 | gently shrinks weights, discouraging over-complex solutions |
| Schedule | OneCycle, 10% warm-up | ramps the rate up, then anneals it down; stable and fast |
| Gradient clipping | 1.0 | caps any single update, preventing blow-ups |
| Mixed precision (AMP) | on for GPU | does most maths in 16-bit, roughly doubling speed on a T4 |
| Batch | 4 studies (288 slices) | fits comfortably in T4 memory |
| Epochs | 12 | one epoch = one pass over the 3,915 training studies |
| Seed | 42 | reproducibility |
| Time budget | 480 minutes | stops before another epoch would pass the budget; the session limit is 540 |

The harmless yellow warning, "`lr_scheduler.step()` before `optimizer.step()`",
comes from AMP deliberately skipping a step or two at the very start while it
calibrates its scaling.

### 14.7 Augmentation

The only augmentation is **brightness jitter**: each study is scaled by a random
factor between 0.85 and 1.15, imitating the brightness differences between sites.
Flips are deliberately excluded (Section 13.6).

### 14.8 Every epoch, and the checkpoint

After every epoch the script prints the loss, the **derived AUC** and the **REAL
AUC**. If the derived AUC is the best so far, it saves `knee_model_best.pt`,
containing the weights **and** everything needed to rebuild the model exactly:
label order, slice count, image size, whether mirroring was used, the
architecture name, the epoch, the scores and the script version.

### 14.9 The first full training run

Twelve epochs on a T4, 3.5 to 3.6 minutes each, about 43 minutes in total:

| Epoch | Loss | Derived AUC | REAL AUC | Saved? |
|---|---|---|---|---|
| 0 | 1.074 | 0.686 | 0.629 | yes |
| 1 | 1.041 | 0.722 | 0.685 | yes |
| 2 | 1.016 | 0.767 | 0.715 | yes |
| 3 | 0.994 | 0.796 | 0.760 | yes |
| **4** | **0.968** | **0.800** | **0.749** | **yes: best** |
| 5 | 0.942 | 0.798 | 0.724 | |
| 6 | 0.907 | 0.799 | 0.740 | |
| 7 | 0.859 | 0.791 | 0.718 | |
| 8 | 0.807 | 0.793 | 0.719 | |
| 9 | 0.757 | 0.780 | 0.728 | |
| 10 | 0.723 | 0.774 | 0.721 | |
| 11 | 0.708 | 0.770 | 0.720 | |

**Overfitting, seen in our own run.** The training loss falls every single epoch,
from 1.07 to 0.71. The derived AUC stops improving at epoch 4 and then drifts
down. The model keeps getting better at the training studies while getting worse
at studies it has not seen: after epoch 4 it is mostly **memorising the training
labels, including their mistakes**. With labels that are only partly right, the
extra fitting is fitting the noise. This is exactly what Section 7.2 describes.

**The checkpoint rule did its job.** The script saved epoch 4 because its
*derived* AUC was highest, and ignored the later epochs. The REAL AUC happened to
peak one epoch earlier (0.760 at epoch 3), but choosing on the REAL score would
leak the 58 into a decision, and 0.760 against 0.749 is well inside the noise of
58 studies (Section 8.4). The honest number for this model is **0.749**.

**Per finding, on the 58 real labels (best epoch):**

| Finding | REAL AUC | Label reader F1 (Section 12.8, a different metric) |
|---|---|---|
| Baker's | **0.924** | 0.64 |
| Fracture | 0.836 | 0.63 |
| Lateral OA | 0.814 | 0.64 |
| ACL | 0.798 | 0.84 |
| Medial OA | 0.792 | 0.62 |
| Contusion | 0.781 | 0.56 |
| Effusion | 0.765 | 0.70 |
| Lateral Meniscus | 0.734 | 0.65 |
| MCL | 0.685 | 0.67 |
| PF OA | 0.668 | 0.63 |
| Medial Meniscus | 0.612 | 0.65 |
| Synovitis | **0.584** | 0.58 |
| **Mean (macro)** | **0.749** | 0.650 |

AUC and F1 are different scales, so do not compare the numbers directly. Compare
the **ranking** instead:

- **The model can beat its labels.** Contusion and Fracture were among the
  reader's weakest labels, yet the image model ranks them well. Weak supervision
  averages away *random* label errors across thousands of studies (Section 7.3).
  Baker's cyst is the most distinctive thing on the images, a bright round
  collection, and scores highest.
- **Systematic weaknesses carry straight through.** Synovitis is weakest in both
  the labels and the model. Its reports rarely use the word, and on non-contrast
  MRI it is hard to see at all (Section 5.9).
- **Medial Meniscus is the surprise.** It is the most common finding in the
  sample, yet the model scores only 0.612. Three likely causes, not yet tested:
  the degeneration labelling question (Section 12.8); thin tears lost at
  160 pixels; and tears visible on only two slices when we keep 24.
- **With 9 positives, MCL's 0.685 could honestly be anything from about 0.5 to
  0.85** (Section 8.4).

**Estimate:** a leaderboard score in the low to mid 0.7s, if the hidden test
resembles the 58. The submission will tell us.

### 14.10 The second training run: only the labels changed

Same script (v4), cache, split (3,915 / 434 / 58, seed 42) and settings as the
first run; the one change was `LABELS_FILE = "labels_llm.csv"`. So the difference
in REAL AUC is the effect of the labels alone.

| Epoch | Loss | Derived AUC | REAL AUC | Saved? |
|---|---|---|---|---|
| 0 | 0.981 | 0.740 | 0.766 | yes |
| 1 | 0.917 | 0.782 | 0.802 | yes |
| 2 | 0.873 | 0.814 | 0.855 | yes |
| 3 | 0.836 | 0.827 | 0.858 | yes |
| 4 | 0.802 | 0.835 | 0.861 | yes |
| 5 | 0.759 | 0.838 | 0.874 | yes: best |
| 6 | 0.703 | 0.830 | 0.867 |  |
| 7 | 0.632 | 0.833 | 0.853 |  |
| 8 | 0.563 | 0.826 | 0.855 |  |
| 9 | 0.510 | 0.818 | 0.849 |  |
| 10 | 0.475 | 0.812 | 0.842 |  |
| 11 | 0.461 | 0.811 | 0.840 |  |

**REAL AUC 0.749 to 0.874: +0.125, from the labels alone.**

| Finding | T1, rule-reader labels | T2, language-model labels | Change |
|---|---|---|---|
| ACL | 0.798 | 0.955 | +0.157 |
| MCL | 0.685 | 0.889 | +0.204 |
| Medial Meniscus | 0.612 | 0.844 | +0.232 |
| Lateral Meniscus | 0.734 | 0.775 | +0.041 |
| Medial OA | 0.792 | 0.941 | +0.149 |
| Lateral OA | 0.814 | 0.797 | -0.017 |
| PF OA | 0.668 | 0.781 | +0.113 |
| Effusion | 0.765 | 0.889 | +0.124 |
| Synovitis | 0.584 | 0.835 | +0.251 |
| Baker's | 0.924 | 0.976 | +0.052 |
| Contusion | 0.781 | 0.888 | +0.107 |
| Fracture | 0.836 | 0.921 | +0.085 |
| **Macro** | **0.749** | **0.874** | **+0.125** |

- **Far beyond the noise.** On 58 studies a change under about 0.02 can be luck;
  this is six times that, and 11 of 12 findings rose. Lateral OA's 0.017 fall is
  within the noise of 11 positives.
- **The gains are where the rule reader was weakest:** Synovitis +0.25, Medial
  Meniscus +0.23, MCL +0.20, ACL +0.16, Medial OA +0.15. These are the findings
  whose reports use varied wording or never name the finding directly.
- **The image model beats its labels.** The labels' own target AUC on the 58 is
  0.837; the model trained on them reaches 0.874. Averaging over thousands of
  studies removes some of the labels' random errors, as the forum teams reported.
- **The peak moved from epoch 4 to 5, and both scores agree on it.** Derived and
  REAL AUC both peak at epoch 5 (0.838 and 0.874), so choosing on the derived AUC
  picked the same epoch the REAL AUC would have. In T1 they disagreed by one
  epoch. Better labels make the derived check a better guide.
- **It still overfits afterwards:** the loss keeps falling (0.759 to 0.461) while
  the REAL AUC drifts down to 0.840. The losses are not comparable with T1's,
  because the targets differ.
- **My prediction was wrong.** I said to expect a small change or none, because
  a forum team saw no gain from better labels. Their model was already at 0.903;
  ours was at 0.749 with much noisier labels. Mistake 31.
- **An honest caveat for the paper.** The language model's prompt definitions
  (small effusions count; synovitis not inferred from effusion; marrow oedema
  from arthritis or fracture is not a contusion) were written from what we
  learned on the 58. The labels therefore carry a little knowledge of the 58, so
  0.874 may be somewhat optimistic. The leaderboard is the independent check,
  which is why this model is submitted before anything else changes.
- **The leaderboard answered it: 0.886** on the public test (Section 15.4),
  slightly *above* the REAL AUC. The 58 did not flatter the model. And for the
  second time the REAL AUC predicted the leaderboard (T1: 0.749 against 0.754;
  T2: 0.874 against 0.886), so it can be trusted to judge the next changes.


### 14.11 The third training run: more pixels on the knee

Same script family (v7), labels (`labels_llm.csv`), split and settings as T2;
the one change was the cache: preprocess v6, 224 pixels on a 0.71 mm grid
cropped around the knee, series chosen by their geometry (Section 13.9 and
13.10), instead of whole images shrunk to 160.

| Epoch | Loss | Derived AUC | REAL AUC | Saved? |
|---|---|---|---|---|
| 0 | 0.974 | 0.752 | 0.794 | yes |
| 1 | 0.913 | 0.781 | 0.832 | yes |
| 2 | 0.873 | 0.805 | 0.830 | yes |
| 3 | 0.838 | 0.820 | 0.849 | yes |
| 4 | 0.802 | 0.838 | 0.858 | yes |
| 5 | 0.758 | 0.843 | 0.868 | yes: best |
| 6 | 0.704 | 0.842 | 0.860 |  |
| 7 | 0.633 | 0.836 | 0.860 |  |
| 8 | 0.560 | 0.835 | 0.863 |  |
| 9 | 0.508 | 0.826 | 0.851 |  |
| 10 | 0.474 | 0.822 | 0.848 |  |
| 11 | 0.460 | 0.820 | 0.844 |  |

| Finding | T2, 160 px | T3, 224 px crop | Change |
|---|---|---|---|
| ACL | 0.955 | 0.903 | -0.052 |
| MCL | 0.889 | 0.939 | +0.050 |
| Medial Meniscus | 0.844 | 0.875 | +0.031 |
| Lateral Meniscus | 0.775 | 0.755 | -0.020 |
| Medial OA | 0.941 | 0.974 | +0.033 |
| Lateral OA | 0.797 | 0.783 | -0.014 |
| PF OA | 0.781 | 0.830 | +0.049 |
| Effusion | 0.889 | 0.871 | -0.018 |
| Synovitis | 0.835 | 0.740 | -0.095 |
| Baker's | 0.976 | 0.973 | -0.003 |
| Contusion | 0.888 | 0.879 | -0.009 |
| Fracture | 0.921 | 0.896 | -0.025 |
| **Macro** | **0.874** | **0.868** | **-0.006** |

**A null result.** REAL AUC 0.874 to 0.868, derived AUC 0.838 to 0.843: both
changes are well inside the noise (on 58 studies, under about 0.02 can be luck).
This time the derived AUC *is* comparable between runs, because the labels are
the same, and it barely moved either. Per finding the changes go both ways
(MCL and PF OA +0.05, Synovitis -0.10, ACL -0.05), as noise does with 9 to 27
positives. The hypothesis in 14.9 that thin meniscal tears were lost at 160
pixels is **not confirmed**: Medial Meniscus moved +0.03. Both runs peaked at
epoch 5. An epoch took 7.4 minutes against 3.6, twice as long, as estimated.

**What it means.** With this backbone (ResNet18, pretrained on ordinary photos at
224 pixels) and this recipe, more pixels on the knee alone do not help
measurably. The limit is elsewhere: the backbone, one series per plane, the
training recipe, or the labels and report silence. The v6 cache is kept as the
base anyway: it also fixed the oblique-series choice, and its images are the
same scale on every scanner.

**On the leaderboard: 0.893** (T2: 0.886), the best public score so far. But
the two yardsticks disagree in sign: REAL AUC says T3 is 0.006 worse, the public
board says 0.007 better, and each difference is inside its own noise. The
honest reading is that T3 and T2 perform about the same. The gap between REAL
AUC and the public board also grew (+0.005, +0.012, now +0.025): the 58 track
the board to within about 0.02, not better. **The practical lesson: changes
worth less than about 0.02 cannot be seen by either yardstick**, so the next
experiments should be ones that could move the score by more: a second series
per plane, a stronger backbone, ensembles. The label change (+0.125 and +0.132,
same sign on both) is what a real effect looks like.


### 14.12 T4: a second series per plane

**Why.** T3 said more pixels of the *same* images do not help measurably. T4
adds *different* images: for each plane, the series that is **not**
fat-suppressed (T1, plain PD, T2). Fat-suppressed images show fluid and oedema;
T1 and plain PD show anatomy, cortical fracture lines and meniscal shape, and
radiologists read both. The secondary cache (Section 13.10) has one for 96.7% of
studies in the sagittal plane, 73.7% coronal and 19.4% axial.

**How the model sees it.** Six **slots** per study instead of three: sagittal,
coronal, axial (fat-suppressed first), then the same three planes for the second
series. Each slot has its own learned tag, so the model knows both the plane and
the kind of image; a slot a study lacks is masked out exactly as a missing plane
always was. Left knees are mirrored slot by slot according to each slot's plane,
using the primary series' side. A three-slot model is unchanged, so T2 and T3
still load, alone or in an ensemble.

**Training v8** (`SECOND_SERIES = True`):
- reads `cache2_*` beside `cache_*`, and **refuses** a second cache that does
  not line up with the first: a different size, crop or geometry setting, or
  different studies or order, would put another knee in slot four without any
  error;
- **micro-batches**: four studies per optimiser step as before, but two at a time
  through the GPU with their gradients added up. Each part's loss is divided by
  the whole batch's weight, so the parts sum to exactly the full-batch loss. Two
  studies of 6 x 24 slices is 288 images per pass, the same as T3's 4 x 72,
  whose memory is known to fit on a T4;
- everything else as T3: labels, split, 12 epochs, settings. An epoch should take
  about twice T3's, roughly 15 minutes (an estimate), so about 3 hours.

**Submission v8** prepares both series for a 6-slot model (the second exactly as
`preprocess_images_2` did) and still handles 3-slot models, so T2 + T3 + T4 can be
averaged.

**Tests** (257 in total): mirroring every slot by its plane and back; one mask
bit per slot; a 6-slot network is finite and ignores missing slots entirely;
3-slot checkpoints still load; the second-cache check refuses a primary cache,
a different size and a different order; and end to end, training on both caches
with micro-batches of one (so the gradient accumulation really runs), the
submission preparing both series, and an ensemble of a 6-slot and a 3-slot model
whose REAL AUCs are each reproduced. Replacing the second series with blanks in
the submission made the reproduction check fail, as it should.

**Two slips the tests caught:** a helper pasted flush against the next line of
code (found because a test could not extract it), and `>>` on a pandas column,
which is mistake 17 again, caught by the end-to-end test exactly as the first
time.

**The result (2026-09-26): REAL AUC 0.863, no better than T3.**

| Epoch | Loss | Derived AUC | REAL AUC | Saved? |
|---|---|---|---|---|
| 0 | 0.987 | 0.730 | 0.735 | yes |
| 1 | 0.938 | 0.762 | 0.804 | yes |
| 2 | 0.891 | 0.781 | 0.820 | yes |
| 3 | 0.850 | 0.813 | 0.846 | yes |
| 4 | 0.808 | 0.816 | 0.847 | yes |
| 5 | 0.769 | 0.828 | 0.863 | yes: best |
| 6 | 0.708 | 0.826 | 0.862 |  |
| 7 | 0.640 | 0.821 | 0.870 |  |
| 8 | 0.569 | 0.817 | 0.858 |  |
| 9 | 0.513 | 0.810 | 0.851 |  |
| 10 | 0.477 | 0.806 | 0.853 |  |
| 11 | 0.463 | 0.803 | 0.851 |  |

| Finding | T3, one series | T4, two series | Change |
|---|---|---|---|
| ACL | 0.903 | 0.942 | +0.039 |
| MCL | 0.939 | 0.973 | +0.034 |
| Medial Meniscus | 0.875 | 0.743 | -0.132 |
| Lateral Meniscus | 0.755 | 0.763 | +0.008 |
| Medial OA | 0.974 | 0.943 | -0.031 |
| Lateral OA | 0.783 | 0.811 | +0.028 |
| PF OA | 0.830 | 0.792 | -0.038 |
| Effusion | 0.871 | 0.868 | -0.003 |
| Synovitis | 0.740 | 0.742 | +0.002 |
| Baker's | 0.973 | 0.975 | +0.002 |
| Contusion | 0.879 | 0.910 | +0.031 |
| Fracture | 0.896 | 0.893 | -0.003 |
| **Macro** | **0.868** | **0.863** | **-0.005** |

- **REAL AUC 0.868 to 0.863 is noise, but the derived AUC fell 0.843 to 0.828**
  on 434 studies with the same labels, which is steadier: if anything T4 is a
  little worse as a single model.
- Per finding it goes both ways: ACL, MCL and Contusion up about 0.03 to 0.04,
  Medial Meniscus down 0.13 (26 positives), the largest single move so far.
  Not read further without a bigger sample.
- The rule held: epoch 7 had the highest REAL AUC (0.870), but the derived AUC
  chose epoch 5, and the 58 never choose.
- 13.7 minutes an epoch (estimated about 15), 2.8 hours in all; micro-batches of
  two fitted in memory as intended.
- **Two image-side changes have now not helped a single model** (more pixels,
  then a second series), while the ensemble did. Possible reasons, not yet
  tested: attention spread over twice the slices; the new slot tags learned from
  little data; or ResNet18 with this recipe is the limit. T4 is still worth
  checking as a third ensemble member: it saw images the others did not, and a
  slightly weaker model with different mistakes can still help an average.
- **As an ensemble member it helps**: T2 + T4 scored REAL AUC **0.888** (T2 +
  T3: 0.885), above both members on 8 of 12 findings. The submission reproduced
  T4's REAL AUC exactly (0.863), so the 6-slot path from both caches through to
  the submission is verified.
- **All three together: REAL AUC 0.891** (single models 0.874 / 0.868 / 0.863;
  pairs 0.885 and 0.888). Each member added helps a little, in a consistent
  direction, though the last step is too small for the 58 to prove alone. All
  three members' REAL AUCs were reproduced exactly by the submission.
- **On the leaderboard: 0.907** (two-model ensemble 0.904). Small, but the same
  direction on both yardsticks (+0.006 on the 58, +0.003 on the board): T4, no
  better alone, earns its place as a third opinion.

### 14.13 T5: a different backbone (DINOv2-small)

Two changes to the images did not help a single model (14.11, 14.12). The one
part never changed is the **backbone**: the network that turns one slice into a
list of numbers. T5 swaps it and changes nothing else: same labels, same cache
(v6 primary), same split, one series per plane (as T3, so T3's 0.868 is the
number to compare with).

**What DINOv2-small is.** A vision transformer (ViT-S/14) from Meta, trained
*without labels* on about 142 million images: it learned by making two views of
the same picture give matching answers, which forces it to describe shapes and
textures well. ResNet18 learned from 1.2 million *labelled* ordinary photos. The
top teams' write-ups use DINOv2, it is Apache-2.0 licensed, and timm (already on
Kaggle) provides it.

| | ResNet18 (T1 to T4) | DINOv2-small (T5) |
|---|---|---|
| Kind | convolutional network | vision transformer, 14 x 14 pixel patches |
| Pretraining | 1.2 million labelled photos | about 142 million images, no labels |
| Weights | 11.7 million | 21.6 million |
| Numbers per slice | 512 | 384 |
| Memory kept per image for learning | about 23 MB | about 61 MB (measured on CPU, a guide) |

**How it fits.** DINOv2 was trained at 518 pixels; our slices are 224. A
transformer keeps a table of "where is this patch" vectors, one per patch; timm
resizes that table (1,370 entries to 257) when the model is built at 224. Only
the backbone changed, so the attention layer, plane tags and head are untouched,
just sized 384 instead of 512, and every name inside a saved model is the same.

**Decisions, and the alternatives turned down:**
- **The backbone learns 10 times more gently than the new layers** (LR 3e-5 vs
  3e-4). A transformer's pretrained features are easily wrecked by a learning
  rate that suits ResNet18. The alternatives: the same rate everywhere (the
  usual way to ruin a pretrained transformer), or freezing it (safe, but MRI is
  far from photos, so it should be allowed to adapt). ResNet18 keeps 1x, so
  T1 to T4 are unchanged.
- **One study per GPU pass** (MICRO_BATCH = 1), gradients still added up to 4
  studies per step, so the maths is the same as T3's. Two studies would need
  about 9 GB of the T4's 15 for the activations alone; one needs about 4.4.
- **One series per plane**, not T4's two: one change at a time, and T4 showed
  the second series did not help a single model.

**How the submission knows.** The checkpoint now records `backbone`. The
submission builds that network empty (Internet is off, so nothing downloads) and
fills it with our weights. Older checkpoints have no `backbone` entry and are
read as ResNet18, so T2, T3 and T4 still work in the same ensemble. An unknown
backbone stops with "a newer script may be needed" instead of a confusing
size error.

**Tested:** the network builds offline, gives finite scores and ignores missing
planes; an unknown backbone is a clear error; and the end-to-end test now trains
a small DINOv2 model, submits it alone and in an ensemble with a 6-slot ResNet18,
and the submission reproduces its saved REAL AUC exactly.

**Expected cost:** several times T3's 7.4 minutes an epoch, perhaps 15 to 20
(an estimate; the first epoch's time will say). `TIME_BUDGET_MIN` stops it safely.

**How it will be judged:** REAL AUC against T3's 0.868 and derived AUC against
0.843, knowing differences under about 0.02 are noise; then as a fourth
ensemble member, since a different kind of network should make different mistakes.

#### The result: REAL AUC 0.818, clearly worse than ResNet18

| Finding | T3, ResNet18 | T5, DINOv2-small | Change |
|---|---|---|---|
| ACL | 0.903 | 0.746 | -0.157 |
| MCL | 0.939 | 0.855 | -0.084 |
| Medial Meniscus | 0.875 | 0.646 | -0.229 |
| Lateral Meniscus | 0.755 | 0.821 | +0.066 |
| Medial OA | 0.974 | 0.898 | -0.076 |
| Lateral OA | 0.783 | 0.824 | +0.041 |
| PF OA | 0.830 | 0.803 | -0.027 |
| Effusion | 0.871 | 0.875 | +0.004 |
| Synovitis | 0.740 | 0.744 | +0.004 |
| Baker's | 0.973 | 0.870 | -0.103 |
| Contusion | 0.879 | 0.856 | -0.023 |
| Fracture | 0.896 | 0.885 | -0.011 |
| **Macro** | **0.868** | **0.818** | **-0.050** |

- **A real negative result, not noise.** Both yardsticks fell by more than
  their noise, in the same direction: REAL AUC 0.868 to 0.818 (-0.050) and
  derived AUC 0.843 to 0.783 (-0.060, on 434 studies, same labels). Compare T3
  and T4, where the changes were under 0.02 and the two yardsticks disagreed.
- **It learned slowly and never caught up.** Training loss was 0.664 at the
  end (T2 reached 0.461 with the same labels), the derived AUC kept rising
  until epoch 7 (ResNet18 peaked at 5), and the curve then flattened as the
  learning rate decayed. The derived AUC chose epoch 7 (REAL 0.818); epoch 8
  had 0.823, and the 58 did not choose.
- **The losses concentrate on small structures:** ACL -0.157, Medial Meniscus
  -0.229, Baker's cyst -0.103, MCL -0.084. Two findings rose (Lateral Meniscus
  +0.066, Lateral OA +0.041). Per finding on 58 studies this is suggestive only.
- **24.3 minutes an epoch, 4.9 hours** in all (estimated 15 to 20): 3.3 times
  T3's 7.4. Memory was fine with one study per pass.

**Possible reasons, none tested:**
- **Too gentle a learning rate for the backbone.** 3e-5 may keep the
  features too close to ordinary photos; the high final loss points this way.
  The rejected alternative (full rate) is now the obvious thing to try.
- **Patches too coarse for the findings.** Each 14-pixel patch covers about
  10 mm of knee on our 0.71 mm grid; an ACL is about 10 mm wide and a meniscal
  tear far thinner, while ResNet18's first layers see single pixels. It fits
  the per-finding pattern, but it is a story, not a measurement.
- **Transformers need more data** than about 3,900 weakly labelled studies to
  beat a convolutional network, which has "nearby pixels belong together"
  built in. The top teams' success with DINOv2 came with their whole recipe,
  not the backbone alone.

**Decision:** ResNet18 stays the backbone for B (five-fold cross-validation).
(Superseded a day later: the competitor review in 15.6 moved B into T6, 14.14.)
T5 costs almost 5 hours of GPU per try, so a second DINOv2 attempt (full
learning rate) goes on the list rather than in front of B. T5 may still be
worth a place in the ensemble, being a different kind of network: that check
costs one submission-notebook run.

### 14.14 T6: our own version of the proven design

Section 15.6 showed the strongest measured models share a design, and that
ours differs from it in several ways at once. T6 is that design, written from
scratch in this repository and trained from ImageNet weights: nobody else's
code, checkpoints or labels.

| | T3 (ResNet18) | T6 (WindowNet) |
|---|---|---|
| What the network sees | one slice, copied into 3 colour channels | a **window**: 3 neighbouring slices as the 3 channels |
| Pixels | 224 px on 160 mm (0.71 mm) | 336 px on 140 mm (**0.42 mm**) |
| Series | 3 (fat-suppressed, one per plane) | **6** (both series per plane) |
| Slices per series | 24 over the whole series | 12 over the middle 70% (SPAN) |
| Pooling | one attention for all findings | **one attention per finding** |
| Per training step | the same 72 slices every epoch | **12 random windows**, different every epoch |
| Backbone | ResNet18 (11.7 M) | ConvNeXt-Tiny, ImageNet-22k (27.8 M) |
| Validation | 434 studies | a **fold**: about 870 studies |
| Left knees | mirrored | not mirrored |

**The pieces:**
- **preprocess v7:** a `SPAN` setting chooses the part of each series the
  slices come from; `SPAN = None` reproduces v6 exactly, so T3 and T4 are
  untouched. New defaults 12 slices, 336 px, 140 mm, span 15-85%: 17.9 GB per
  cache, so the second series is again a second notebook.
- **WindowNet** (shared model block): `forward_windows` for training on random
  windows, and `forward(volume, mask)` which builds every window, so
  validation and the submission call it exactly like KneeNet.
- **train_windows.py v1** (a new script, so T1 to T5 stay reproducible):
  folds, random windows, and each fold's held-out and 58-study predictions
  saved as CSV for study-by-study comparisons later.
- **make_submission v10:** finds `knee_model_fold<k>.pt` as well as
  `knee_model_best.pt`, prepares each model's images with its own span, and
  builds WindowNet or KneeNet from the checkpoint.

**Decisions, and the alternatives turned down:**
- **ConvNeXt-Tiny, not the CoAtNet the other team used.** CoAtNet-2 at 384 px
  trains at about 13 images a second on a T4 (their measurement), about 7
  hours per run; ConvNeXt-Tiny about 75. Swapping backbones inside this design
  was worth about 0.001 on their leaderboard, so speed wins.
- **Five folds built in, rather than B on the old design.** B would have cost
  about 8 GPU hours on a design measured about 0.05 lower.
- **Fold 0 alone first**, as the trial: roughly 1.5 hours (an estimate). Only
  if it beats T3 clearly do folds 1 to 4 follow.
- **No mirroring.** Our side rule is fine (13.6), but the design being copied
  did not mirror, and one change at a time applies to the design as a whole.
  Mirroring stays a setting (`CANONICALISE_LATERALITY`) to test later.
- **Learning rates 1e-4 (backbone) and 1e-3 (new layers):** a choice, not a
  measurement. T5's gentle 3e-5 may have left DINOv2 underfitted; the other
  team used 3e-5 with CoAtNet. Fold 0 will show whether it learns.
- **Memory:** measured about 153 MB per window for the backward pass, so two
  studies (24 windows) per GPU pass, eight per step.

**Tested (275 tests):** span choices, windows needing three slices, mirroring
one window equals mirroring the whole volume, every window seen and missing
slots ignored, window order irrelevant, ConvNeXt building offline, and end to
end: both v7 caches, two folds, a v6 cache refused with a clear message, the
time budget refusing to start a fold it cannot finish, and a submission that
reproduces each fold's REAL AUC. Breaking the span in the submission on
purpose made that last check fail (0.668 against a saved 0.617): the parity
check works.

**The v7 caches.** The primary cache took 68 minutes (17.9 GB): every plane
in every study, 0 unreadable, 0 wrong plane labels, sides exactly as in v6.
Why it took 2.5 times v6's 27 minutes while reading fewer slices is not known
(probably Kaggle's storage that day; nothing in the code explains it). The
secondary cache took 19 minutes (17.9 GB, 0 unreadable) and found the second
series exactly as v6 did (sagittal 96.7%, coronal 73.7%, axial 19.4%). At 140 mm almost nothing is padded: the
median scanner field of view is 160 mm on every plane, and only 0 to 4% of
series are smaller than the crop. In the primary trial's preview the sagittal
window is the tightest fit (soft tissue reaches both edges; the knee is about
125 to 130 mm front to back), but the joint, condyles and notch are inside
every tile. A watch item, not a fix: if T6 is weak on PF OA or Effusion, the
front of the knee in sagittal is the first place to look.

**How it will be judged:** fold 0's REAL AUC against T3's 0.868 (one model),
remembering the 58 move about 0.02; its derived AUC is on a different split,
so not comparable with T3's. Other teams' single models of this design scored
0.91 to 0.92; ours will not match that on the first try, and the gap is itself
information.

#### Fold 0: REAL AUC 0.885 from one model

| Epoch | Loss | Derived AUC (fold 0, 870) | REAL AUC | Minutes |
|---|---|---|---|---|
| 0 | 0.968 | 0.734 | 0.765 | 11.5 |
| 1 | 0.896 | 0.788 | 0.837 | 10.7 |
| 2 | 0.844 | 0.815 | 0.848 | 10.7 |
| 3 | 0.806 | 0.827 | 0.870 | 10.7 |
| 4 | 0.761 | 0.841 | 0.884 | 10.7 |
| 5 | 0.722 | 0.843 | 0.883 | 10.7 |
| 6 | 0.690 | 0.845 | 0.888 | 10.7 |
| **7** | **0.676** | **0.846** | **0.885** | 10.8 |

| Finding | T3 | T6 fold 0 | Change |
|---|---|---|---|
| ACL | 0.903 | 0.931 | +0.028 |
| MCL | 0.939 | 0.900 | -0.039 |
| Medial Meniscus | 0.875 | 0.879 | +0.004 |
| Lateral Meniscus | 0.755 | 0.840 | +0.085 |
| Medial OA | 0.974 | 0.964 | -0.010 |
| Lateral OA | 0.783 | 0.812 | +0.029 |
| PF OA | 0.830 | 0.786 | -0.044 |
| Effusion | 0.871 | 0.873 | +0.002 |
| Synovitis | 0.740 | 0.785 | +0.045 |
| Baker's | 0.973 | 0.967 | -0.006 |
| Contusion | 0.879 | 0.933 | +0.054 |
| Fracture | 0.896 | 0.954 | +0.058 |
| **Macro** | **0.868** | **0.885** | **+0.017** |

**How to read it, honestly:**
- **+0.017 on the 58 is not "clearly better" by itself.** It is just inside the
  noise of about 0.02, so by the rule set before the run (14.14: "only if it
  beats T3 clearly") the 58 alone do not decide it.
- **Three other signs all point the same way:**
  - **It did not overfit.** The derived AUC rose every epoch and the last
    epoch was the best; T1 to T5 all peaked at epoch 4 or 5 and then got worse.
    Random windows are doing the job augmentation should.
  - **One model matches our best three-model ensemble** (E2: 0.891).
  - **The gains sit where the design should help:** Lateral Meniscus +0.085,
    Fracture +0.058, Contusion +0.054, Synovitis +0.045, ACL +0.028; 8 of 12
    findings up.
- **PF OA fell 0.044 and MCL 0.039.** PF OA is the watch item from the tight
  sagittal crop (the front of the knee); on 21 positives it may be noise, but
  it is the finding to check first in the other folds.
- **10.7 minutes an epoch, 87 minutes in all** (estimated 10 to 15 a epoch).
  One step was skipped at the start on a numerical overflow: normal while the
  mixed-precision scaler calibrates.
- The derived AUC (0.846) is measured on fold 0's 870 studies, not T3's 434, so
  it is not comparable with T1 to T5.

**The tie-breaker is the leaderboard**, which scores about 390 hidden studies,
nearly seven times the 58: one submission of fold 0 alone, compared with T3's
0.893. That decides whether folds 1 to 4 (about 6 GPU hours) are worth it.

**The leaderboard: 0.911.** Above T3's 0.893 (+0.018) and above our best
three-model ensemble (0.907), from one model. Both yardsticks now agree in
sign and size (+0.017 on the 58, +0.018 on the board), so by the rule set
before the score, folds 1 to 4 go ahead. The submission recomputed fold 0's
REAL AUC exactly (0.885, every finding identical) from DICOM with Internet off,
so the v7 preparation, both series, the span and WindowNet are verified end to
end. REAL AUC again ran below the board (+0.026, as T3's +0.025).

#### Folds 1 to 4: every fold alike, and their average 0.900

| Fold | Best epoch | Derived AUC (its own 870) | REAL AUC (58) | Minutes |
|---|---|---|---|---|
| 0 | 7 | 0.846 | 0.885 | 87 |
| 1 | 5 | 0.858 | 0.891 | 80 |
| 2 | 5 | 0.858 | 0.886 | 79 |
| 3 | 7 | 0.863 | 0.891 | 79 |
| 4 | 7 | 0.858 | 0.888 | 79 |
| **Folds 1 to 4 averaged** | | | **0.900** | |

- **The recipe is stable:** five models trained on different four-fifths of
  the data land within 0.006 of each other on the 58 (0.885 to 0.891). T3,
  T4 and T5 differed from each other by more than that.
- **Averaging four folds gives 0.900,** above every single model and above
  our old best ensemble (E2, 0.891): the first REAL AUC at 0.90.
- **Eight epochs is about right.** Folds 1 and 2 peaked at epoch 5 and stayed
  flat (0.857 to 0.858); folds 3 and 4 were still creeping up by 0.001 at the
  end. More epochs would add little.
- **PF OA: corrected the next day.** Fold 4 scored 0.830 (T3: 0.830), and I
  read fold 0's 0.786 as one fold's noise. The submission's table then showed
  all five: 0.786, 0.785, 0.792, 0.795, 0.830. Four of five sit near 0.79, and
  the five-fold average is 0.807, below T3. **PF OA is consistently weaker in
  T6**, which fits the tight sagittal window at the front of the knee (13.x /
  14.14 watch item), though that cause is not yet tested. Mistake 37: the
  training script printed per-finding scores for the last fold only;
  train_windows v2 prints every fold.
- Occasional steps skipped on overflow (one or two an epoch in some epochs):
  mixed precision re-calibrating, harmless at this rate.
- 5.3 hours for four folds (about 80 minutes each).

**All five together (make_submission v10, 58-study check):** every fold's
REAL AUC reproduced exactly, and the five-fold average scores **REAL AUC
0.901**. Per finding, averaged: ACL 0.928, MCL 0.941, Medial Meniscus 0.897,
Lateral Meniscus 0.855, Medial OA 0.972, Lateral OA 0.820, PF OA 0.807,
Effusion 0.897, Synovitis 0.830, Baker's 0.967, Contusion 0.945, Fracture
0.957. **Public leaderboard 0.916** (fold 0 alone 0.911, +0.005): the best
so far. The five-fold average adds on both yardsticks (+0.016 on the 58,
+0.005 on the board).


### 14.15 T7: slice density

**Why density, not resolution.** Option B was "resolution and slice density".
The other team's own measurements separate the two: their 384 px model
scored 0.917 on the 58 and their 336 px model 0.920, with the same slices, so
more pixels alone were not the lever, at about 30% more compute. Their best
models took more slices per series than we do (18 fluid-sensitive sagittal
slices against our 12). So T7 changes one thing: **18 slices per series
instead of 12**, over the same middle 70%, everything else as T6.

**What it changes for the model.** A typical knee series has about 30 slices,
so 12 over the middle 70% keep roughly every second one: a "2.5-D window of
three neighbouring slices" in T6 actually spans about five scanner slices,
around 1.5 to 2 cm. With 18, neighbouring kept slices are about one scanner
slice apart, and a window is three genuinely adjacent slices. Thin things (a
meniscal tear, ACL fibres) change from slice to slice, so that is where
density should help, if anywhere.

**The size problem, and preprocess v9.** Three planes of 18 slices at 336 px
are 26.9 GB, over Kaggle's 20 GB limit per notebook. `CACHE_PLANES` lets one
notebook store only some planes: sagittal + coronal (17.9 GB, files
`cache_SC_*`) in one, axial (9 GB, `cache_A_*`) in another, the same for the
secondary series. So four preprocessing notebooks instead of two. Each series
is still prepared on its own (its own crop and brightness scaling), so
splitting planes across notebooks changes nothing in the pictures.

**train_windows v4** finds every attached cache, joins them by series group
and plane, and refuses them if they differ in how they were made (slices,
size, crop, span, crop centre) or list the studies in a different order.
Old single caches (v7) still work. The submission needs no change: it
prepares each study from DICOM with the checkpoint's settings, 18 slices.

**Cost:** training steps are unchanged (12 random windows per study), but
validation and the submission read every window: 96 per study instead of 60,
so an epoch takes roughly 13 minutes instead of 10.7 (an estimate).

**Tested (279):** splitting the primary series over two notebooks, joining
them in training, refusing mismatched or duplicate caches, and the submission
reproducing each fold's REAL AUC. Breaking the join on purpose (reading the
wrong plane of a split cache) fails the end-to-end test.

**How it will be judged, set before the run:** fold 0 uses the same 870
held-out studies and labels as T6's fold 0, so the derived AUC is directly
comparable this time. T7 goes on to folds 1 to 4 if fold 0's derived AUC is
at least **0.856** (T6: 0.846, +0.010) and its REAL AUC is not below 0.865.

#### Fold 0: the rule is not met

| Fold 0 (same 870 held-out studies) | T6, 12 slices | T7, 18 slices | Change |
|---|---|---|---|
| Derived AUC (870) | 0.846 | 0.849 | +0.003 (rule: at least 0.856) |
| REAL AUC (58) | 0.885 | 0.890 | +0.005 |

| Finding | T6 fold 0 | T7 fold 0 | Change |
|---|---|---|---|
| ACL | 0.931 | 0.934 | +0.003 |
| MCL | 0.900 | 0.916 | +0.016 |
| Medial Meniscus | 0.879 | 0.940 | +0.061 |
| Lateral Meniscus | 0.840 | 0.827 | -0.013 |
| Medial OA | 0.964 | 0.961 | -0.003 |
| Lateral OA | 0.812 | 0.816 | +0.004 |
| PF OA | 0.786 | 0.804 | +0.018 |
| Effusion | 0.873 | 0.856 | -0.017 |
| Synovitis | 0.785 | 0.769 | -0.016 |
| Baker's | 0.967 | 0.966 | -0.001 |
| Contusion | 0.933 | 0.930 | -0.003 |
| Fracture | 0.954 | 0.958 | +0.004 |

- **By the rule set before the run, T7 stops here.** On the steadier yardstick
  (870 studies) density moved the score by 0.003; on the 58 by 0.005. Both are
  inside their noise.
- **One finding moved a lot: Medial Meniscus, 0.879 to 0.940** (26 positives),
  exactly where three truly adjacent slices should help with thin tears. On 58
  studies a single finding's change of 0.06 is suggestive, not proof, and
  Effusion and Synovitis fell by about as much as PF OA rose.
- 11.7 minutes an epoch (estimated about 13), 94 minutes in all; like T6,
  still creeping up at the last epoch.

**Decision:** T6 stays the model; T7's other folds are not trained. Slice
density joins the list of image-side changes that did not move a strong model
measurably (T3, T4). What T7 fold 0 may still offer is a *different* view
for an ensemble; that can be checked cheaply on the 870 held-out studies from
the two runs' saved predictions, without any training.

**The ensemble check (`07_compare_oof.py`, CPU, CSVs only).** It scores T6
fold 0, T7 fold 0 and their average on exactly the same 870 held-out studies
(and on the 58), and runs a **paired bootstrap**: redraw the 870 studies
with replacement 2,000 times and recompute every score on each redraw. Paired,
because both models are always scored on the same redrawn studies, which
cancels most of the noise a single score carries. It also reports how alike
the two runs rank the studies: an average can only help where they disagree.
**The rule, set before running it:** T7's other four folds are trained as
ensemble members only if the average beats the better single run on the 870
by at least 0.005 and the bootstrap's 95% interval for that gain stays above
zero. Tested on synthetic runs: two with independent mistakes (the average
helps, and the check says so) and two identical ones (it cannot, and the
check says so); its AUC matches scikit-learn's, ties included.

**The result (E4): close T7.**

| On fold 0's 870 held-out studies | Derived AUC |
|---|---|
| T6 fold 0 | 0.8457 |
| T7 fold 0 | 0.8486 |
| **Average of the two** | **0.8508** |
| Average minus T7 (paired bootstrap) | +0.0022, 95% interval [-0.0003, +0.0050]; ahead in 95% of redraws |
| T6 minus T7 | -0.0028, 95% interval [-0.0077, +0.0024] |

- **Probably real, but small.** The average is ahead in 95% of redraws, so
  the gain is likely genuine, but at about 0.002 it is far below the 0.005
  the rule asked for. Training T7's other four folds (about 6 GPU hours) for
  that is poor value, so by the rule T7 is closed.
- **The two runs think alike:** they rank the studies with a Spearman
  correlation of 0.934, which is why averaging adds so little. Density
  changed the pictures, not the model's opinion.
- **The 58 had misled on Medial Meniscus.** On the 58 T7 looked 0.061 better
  (0.879 to 0.940). On the 870 the two are identical (0.897 and 0.898). The
  one "exciting" per-finding change was the 58's noise, exactly what the
  about-0.02 warning is for. On the 870 T7's clearer gains are Lateral
  Meniscus (+0.019) and Fracture (+0.017), both still small.
- The lesson for method: saved held-out predictions plus a paired bootstrap
  settle in two minutes of CPU what the 58 could not, for free. Every future
  comparison should be made this way first.

---

## Chapter 15. Stage 4: the submission

### 15.1 How a code competition works

You do not upload predictions. You submit a **notebook**. When you submit, Kaggle
re-runs it with the **hidden** test set swapped in, with **Internet off**. So the
notebook must:
- need nothing from the Internet (the model is rebuilt from our saved checkpoint,
  not downloaded);
- make no assumption about which or how many studies there are;
- survive a study it cannot read.

### 15.2 What it does

1. Load the checkpoint, rebuild the identical network, and check the label order
   matches.
2. For every test study, run **exactly the same preparation code** as training.
   The DICOM-reading block is a copy, and a test fails if the copies differ.
3. Mirror left knees, if the model was trained that way.
4. Predict in batches of 8. Worker processes read DICOMs while the GPU predicts.
5. Any study with no readable image gets **0.5** for every finding. For AUC, 0.5
   sits in the middle of the ranking and claims nothing.
6. Copy `sample_submission.csv`'s columns **in its order**, check there are no
   gaps or duplicates, and write `submission.csv`.

**Why copy the sample's column order:** a submission with two columns swapped
still scores, but it scores the wrong findings, and it looks exactly like a bad
model. Nothing crashes to warn you.

**A subtle detail:** the worker processes are started **before** the model touches
the GPU. Copying a process that already holds a GPU connection is a known cause of
hangs.

### 15.3 The first submission run, and a 14-minute search

The first run (v2) on the 3 public test studies was correct: 3 rows, 13 columns,
every knee's side found (2 by position, 1 by tag), no unreadable study. But it
took **14.1 minutes**, when preparing a study takes about 1.5 seconds.

The cause was how the scripts **looked for their input files**. Each lookup was
written `sorted(root.rglob(name))`. `rglob` walks every folder under the inputs,
and `sorted` makes it finish the whole walk before returning the first hit. The
inputs include the DICOM folders: about 29,000 of them (4,407 studies, 24,371
series). On a laptop that walk takes a fraction of a second (measured: 0.2 s for
150,000 files). On Kaggle the inputs are **network storage**, where listing one
folder is a round trip, so three walks at roughly 10 ms per folder is about 14
minutes. That per-folder cost was an estimate that fitted the timing, so
version 3 was made to print how long its search takes.

**Measured on the next run (v3):** `inputs found in 1.4 s`, and the whole run took
**0.1 minutes** instead of 14.1. The predictions were identical to v2 to the last
digit, which confirms the fix changed only the speed.

**Internet must be off, and Kaggle checks.** The first attempt to submit was
refused because the notebook had been saved with Internet on (the training
notebook needs it on, so the setting is easy to carry over). With Internet off,
a notebook can only use what is attached to it, which is the point: the result
must come from the model, not from anything fetched during the hidden run.
Ours needs nothing online, because the weights come from the training notebook's
saved output and the network is built with `pretrained=False`. Saved again with
Internet off (the owner's Version 3), it produced the same output, with inputs
found in 0.8 s.

### 15.4 The first leaderboard score

Submitted as *"Baseline v1: ResNet18 + gated attention over 3 planes x 24 slices
(160px), left knees mirrored. Trained on report-derived labels (reader v8, F1
0.650), 12 epochs, best epoch 4. REAL AUC 0.749 on 58 held-out. Scripts:
preprocess v2, train v2, submit v3."* Descriptions carry what changed, our own
score and the script versions, so any submission can be traced and rebuilt.

**Public leaderboard: 0.754.** Our own measurement on the 58 was 0.749.

- **Our yardstick works.** Two independent measurements, 58 studies we held out
  and about 30% of the hidden test, agree to within 0.005. That is closer than
  either one's noise, so some luck is involved, but it means the REAL AUC can be
  trusted to judge changes without spending one of the five daily submissions on
  each. (The public board uses only about 30% of the test; the final ranking uses
  the other 70%, so the public score is itself an estimate.)
- **We are far from the top.** On the same day the leading teams scored 0.956 to
  0.959, after 64 to 206 submissions each. A gap of about 0.2 AUC is not closed by
  fewer epochs or averaging a few models, which typically add a few hundredths.
  It says the approach has a limit somewhere much more basic.

**Where the gap is.** My first inference, from our own numbers, was that the
**labels** are the ceiling: our reader agrees with the expert labels at F1 0.650,
and the findings with the weakest labels are also the model's weakest. **What
other teams have since published in the competition forum makes that only half
right:**

- **Image models can exceed their labels by a lot.** One team at 0.903 reports,
  on the same 58, a report-label target AUC of 0.696 for Effusion but an image
  model AUC of 0.901. The image side is not just copying the labels.
- **Better labels alone did not move a strong model.** The same team found that
  public LLM labels with better target AUC gave no convincing gain in their
  pipeline.
- **The strong pipelines differ from ours mostly on the image side:** crops
  around the knee at 336 pixels (we use 160 for the whole image); several
  sequence slots per study (we take one series per plane; the "non-FS" group mixes
  T1, PD and T2); DINOv2/DINOv3 backbones pretrained on huge image collections;
  five-fold cross-validation; 50-epoch schedules; and ensembles of many models.
- **A public notebook scores 0.940,** and about 200 teams sit at 0.941 running
  forks of it. So most of the leaderboard's top band is one shared recipe, not
  independent work.
- **Report silence is real:** reports say nothing about about half the
  expert-positive Synovitis cases, and Fracture appears in 7% of reports but 31% of
  expert labels. Treating silence as "absent" teaches the reporting habit, not the
  finding.

So the gap has two parts, labels and image pipeline, and the image pipeline is
probably the larger. This is recorded as a correction, not quietly rewritten:
the lesson is that one's own numbers explain one's own model, not other people's.

**Update after the second training run (Section 14.10):** for *our* model the
labels were a large part of the gap after all: better labels alone lifted the
REAL AUC from 0.749 to 0.874. The forum team's "better labels did not help" was
measured on a model already at 0.903. Both lessons hold: other people's numbers
describe their regime, and ours has to be measured. The image pipeline remains
the next lever, from a much higher starting point.

**The second leaderboard score: 0.886.** The T2 model, submitted with the same
submission script (v3) and the description *"Labels v2: baseline model retrained
on language-model labels ... Only the labels changed ..."*, scored 0.886 on the
public board, up from 0.754.

| Model | REAL AUC (58) | Public leaderboard | Difference |
|---|---|---|---|
| T1, rule-reader labels | 0.749 | 0.754 | +0.005 |
| T2, language-model labels | 0.874 | **0.886** | +0.012 |
| T3, 224 px cache (Section 14.11) | 0.868 | **0.893** | +0.025 |
| Ensemble T2 + T3 (Section 15.5) | 0.885 | **0.904** | +0.019 |
| Ensemble T2 + T3 + T4 (Section 14.12) | 0.891 | **0.907** | +0.016 |
| T6 fold 0, one model (Section 14.14) | 0.885 | **0.911** | +0.026 |
| T6, five folds averaged (Section 14.14) | 0.901 | **0.916** | +0.015 |

Twice now the REAL AUC has predicted the public score to within about 0.01, well
inside either number's noise (the public board is about 30% of the hidden test).
The distance to the leaders (0.956 to 0.959 when last checked) is now about 0.07.

**The fix (v3 of preprocess, train and submission):** search the shallowest
folders first, stop at the first hit, and never enter `train_series/` or
`test_series/`. Tests plant a file only inside a DICOM folder and check the
search does not find it. Nothing needs re-running: the files found, and so every
output, are the same. It matters for the hidden test run and for the efficiency
track, which rewards runtime.

### 15.5 Ensembles: several models, one submission (make_submission v7)

**The idea.** Two models trained differently make partly different mistakes.
Averaging their probabilities cancels some of those mistakes, so an ensemble
usually scores a little better than either model alone (typically around 0.01
for two similar models; an estimate from common practice, to be measured).
T2 (whole images, 160 px) and T3 (224 px crop) are about equally good but saw
the data differently: a natural first pair, and it costs no training.

**What v7 does:**
- It uses **every** attached `knee_model_best.pt`, not just the first found.
  The same model attached twice counts once.
- Each checkpoint carries how its images were prepared (slices, size, crop,
  geometry, mirroring). Models with the same preparation share one pass over
  the DICOMs; a different preparation gets its own pass. So T2 sees whole
  images at 160 px and T3 its 224 px crop, exactly as each was trained.
- The final probability is the **plain mean** of the models that could read a
  study; a study no model could read still gets 0.5.
- **Before predicting the test set it scores each model and the ensemble on the
  58** (`CHECK_ON_REAL`, about a minute). That tells you whether the ensemble
  helps before spending a submission, and it is also a consistency check: each
  model's REAL AUC recomputed here must match the one saved at training time,
  or this script prepares images differently from training (flagged if the gap
  exceeds 0.01).

**Attaching an older model.** Kaggle attaches one version per notebook, and T2
and T3 are two versions of the same training notebook. So the older one is
turned into a private dataset: open that training version, Output, *New
Dataset* (Private), then attach it like any input. Once a notebook's output has
a dataset, Kaggle offers *Add version* instead; **never** use it for a different
model: attaching a dataset takes its newest version, so the old model would be
silently replaced. Download the model file and upload it as a new private
dataset instead. Which Kaggle version holds which model is tabled in
`docs/EXPERIMENTS.md` ("Which Kaggle version holds what"): Kaggle versions,
script versions and experiment names are three different numbering systems.

**Tests:** in the synthetic end-to-end run a second model is trained on whole
images; the submission with both finds two models and two preparations, skips a
duplicate, and writes exactly the average of the two single-model submissions;
and each model's recomputed REAL AUC equals the one in its checkpoint to three
decimals (250 tests in total).

**The result: REAL AUC 0.885, public leaderboard 0.904**, both +0.011 over the
better single model (T2's 0.874 on the 58; T3's 0.893 on the board). Unlike T3 against T2, the two yardsticks agree in sign and
in size, and per finding the ensemble is above both members on five (Lateral
Meniscus, Lateral OA, Effusion, Baker's, Contusion) and below both on none, the
signature of averaging two models whose mistakes partly differ. The submission
also recomputed each member's REAL AUC exactly as saved in training (0.874 and
0.868), which verifies that test images are prepared exactly like training
images, for both preparations.

**Two bugs the tests caught first**, both the same lesson (mistake 34): the
worker processes that read DICOMs are *copies of the program at the moment the
pool starts*. First I passed each pass's settings through a variable set after
the pool had started; the workers would never have seen it. Then the pool was
started before the function the workers run had been defined: the workers
could not find it, died, and the run waited forever, which on Kaggle would burn
the 9-hour limit. Found by attaching a debugger to the stuck processes; now the
settings travel with each study, and a test checks the order.

**Weighting the members (make_submission v11).** A plain mean gives every
attached checkpoint one vote. With T6's five folds plus T2, T3 and T4 that
would hand T6 five-eighths of the average only because it was cut into five
pieces. `WEIGHTING = "group"` (the default) averages the folds of one training
run first and then treats that run as one member, like any other model;
`"model"` is the old behaviour. The check on the 58 prints the ensemble both
ways, so the choice is made on evidence. A test checks the arithmetic,
including a fold that could not read a study.

**The check (E3): T6's five folds plus T2, T3 and T4.** Every member's REAL AUC
reproduced exactly. Each group one vote (the pre-chosen weighting): **0.902**;
each model one vote: 0.906; T6 alone: 0.901. Per finding the old models help
PF OA (0.807 to 0.821), ACL, MCL, Effusion and Baker's, and cost Lateral
Meniscus (0.855 to 0.812), Contusion, Fracture and Synovitis.

**Reading it honestly:** +0.001 and +0.005 are both far inside the 58's noise,
so the 58 cannot tell these apart. The rule set before the run was "submit
only if the group-weighted ensemble beats 0.901", with no margin, so a
difference of 0.001 technically met it while meaning nothing (mistake 38).
Picking the "each model" weighting because it scored higher on the 58 would be
choosing on the 58; the leaderboard (about 390 studies) is the tie-breaker, so
the pre-chosen group weighting is submitted once, and Version 10 (0.916) stays
the reference.

**The leaderboard: 0.916, exactly T6 alone.** The old models add nothing
measurable on either yardstick, cost about 20 extra minutes of test-time
preparation (two more ways of reading every scan), and trade some findings
for others. Decision: **T6 alone (Version 10) is the submission**; T2, T3
and T4 are retired from the ensemble. The weighting code stays for future
members that are genuinely different.

**What next, from the per-finding table.** On PF OA (0.807) and Lateral OA
(0.820) the five-fold model scores **below its own labels** (0.825 and 0.868
against the experts on the 58), so better labels would not lift them: the
images are the limit there. The first suspect for PF OA is the tight sagittal
crop at the front of the knee, so before any retraining `06_check_crop.py`
(CPU, a few minutes, reads the cache only) measures in what share of studies
knee tissue runs into each edge of the picture, front edge first, and saves a
picture of the most-cut sagittal slices. If the front is often cut: a wider or
front-shifted sagittal crop and one fold. If not: resolution is the next suspect.

**The crop check (D2): the front of the knee is cut in 37% of side views.**

| Plane | Front | Back | Patient's right / foot side | Patient's left / hip side |
|---|---|---|---|---|
| Sagittal (left edge = front) | **36.9%** | 17.8% | foot side 95.1% | hip side 94.6% |
| Coronal | | | 13.8% / 92.4% | 16.2% / 95.0% |
| Axial (top edge = front) | **5.1%** | 5.9% | 6.6% | 7.0% |

(Top and bottom of side and front views always cut through the thigh and shin
bones: expected.) The picture of the eight worst side views shows bone running
into the front edge and no kneecap: the crop sat far behind the joint.

**Why:** v4 to v7 centred the crop on the middle of all bright tissue. In a
side view the calf and thigh muscles behind the knee are much bulkier than the
thin region in front of it, so that middle lies behind the joint and the window
slides backwards. Axial views, where the tissue surrounds the knee evenly, are
fine (5%), which is why PF OA was weakened rather than lost.

**The fix, v8:** `CROP_CENTRE = "image"` centres the crop on the scanner's own
image centre (radiographers centre the scan on the joint; the design other
teams measured did the same). It is carried from the cache config through the
checkpoint to the submission, and `"knee"` reproduces v7. Trial first: a
50-study v8 cache, checked with `06_check_crop` v2 against the same 50 studies
of the v7 cache (its new `LIMIT` setting).

**A testing lesson on the way (mistake 39).** Breaking the submission on
purpose (always centring on the tissue) at first did NOT fail the end-to-end
test: the synthetic scans were uniform noise, so both centres cut the same
window. A parity check can only catch a difference its test data can show.
The test scans now put the tissue off-centre in half the studies and crop 8 of
12 mm; the same sabotage now fails (0.512 against a saved 0.568).

**The trial (D3): re-centring only moves the cut.** The same 50 studies,
prepared both ways:

| Crop centred on | Side-view front cut | Side-view back cut | Axial front | Axial back |
|---|---|---|---|---|
| the tissue (v7, T6's cache) | 42% | 14% | 6% | 2% |
| the scanner's image centre (v8 trial) | 20% | **52%** | 2% | **26%** |

The rule set before the trial (front under 15% with the back under 20%) is
**not met**: the front improved but not enough, and the back got much worse.
The reading: at 140 mm the knee's front-to-back extent does not fit in about
half of side views, so wherever the window goes something is cut. The back
matters too: a Baker's cyst sits behind the knee (T6 scores it 0.967, with
the back cut in 14% of studies). **Decision: v8 is not adopted.** The default
goes back to `CROP_CENTRE = "knee"` (the T6 cache); `"image"` stays as an
option. The next candidate is a wider crop for side views only.

### 15.6 What the strong pipelines actually are (competitor review, 27 Sep)

After T5, three public GitHub repos by other competitors were read (to learn,
not to copy; nothing of theirs is in this repository). One of them measured the
public 0.94 stack on the same 58 gold studies, with clean hold-out predictions.
It **corrects** the forum summary in 15.4, which listed "DINOv2/DINOv3
backbones" among what the strong pipelines use:

| Model (other teams' measurements) | Gold-58 macro AUC | Public LB |
|---|---|---|
| DINOv2 baseline, their own labels | 0.813 | |
| DINOv2 slot model, 20-member public ensemble | 0.840 | |
| RadImageNet arm | 0.854 | |
| One CoAtNet 2.5-D attention-MIL checkpoint ("Raptor") | 0.912 to 0.920 | |
| Three CoAtNet checkpoints + a residual-gated CoAtNet | 0.930 | 0.939 |
| Ours: T3 (ResNet18) / T5 (DINOv2-small) / ensemble E2 | 0.868 / 0.818 / 0.891 | 0.893 / - / 0.907 |

**What this says:**
- **T5 was not a bug.** DINOv2 lands around 0.81 to 0.84 for everyone; ours
  (0.818) is where theirs are. The strong family is a different one.
- **The strong family differs from ours in several ways at once:**
  - **2.5-D windows:** three *adjacent* slices stacked as the three colour
    channels, so the 2-D network sees a little depth. We copy one grey slice
    into all three channels.
  - **More pixels on the knee:** 140 mm at 336 to 384 px (0.36 to 0.42 mm per
    pixel). Ours: 160 mm at 224 px (0.71 mm per pixel).
  - **More views:** five slots (fluid and non-fluid sagittal, fluid and
    non-fluid coronal, axial), 44 to 64 slices a study.
  - **One attention per finding:** twelve separate attention distributions over
    the windows. Ours shares one, so the slices that best show an ACL and the
    slices that best show a Baker's cyst compete for the same weights.
  - **Random windows in training:** 12 random windows per study per step
    (different every epoch, which also works as augmentation); 24 to 62 evenly
    spaced at test time. Ours: the same 72 slices every epoch, with only a
    brightness jitter.
  - **A conv/attention hybrid backbone** (CoAtNet-RMLP-2 at 384 px).
    Swapping backbones *within* this pipeline was worth about 0.001 on their
    leaderboard, so the pipeline matters more than the exact backbone.
- **No mirroring.** Their test of mirroring left knees was clearly negative
  (-0.097 on a 2,000-study subset). They read it as a training side effect plus
  wrong sides, not a verdict on the idea. Our own side rule, measured where it
  is used, is 98.0% correct (13.6), so wrong sides are not a problem for us.
  Mirroring stays a setting to test in a new pipeline, not an assumption.
- **Labels:** the best public label table agrees with gold at 0.899; theirs
  0.855; ours (labels_llm) 0.837. Better labels helped a strong model by only
  +0.006 (Synovitis +0.067). **Five public label tables contain the gold labels
  verbatim**, so any external table must be checked before a gold-58 number
  computed with it can be trusted.
- **Gold-58 noise:** their standard error estimate is about 0.02, the same as
  ours. Changes of 0.01 cannot be ranked on the 58.

**Honest summary:** our experiments have been changing one part at a time
around a representation (one grey slice, 224 px, shared attention, fixed
slices) that other teams' measurements put about 0.05 below the proven family.
Single changes of that kind moved us by less than the noise, which is why
T3, T4 and T5 read as null or negative.

### 15.7 Breaking 0.916: the programme (29 Sep)

**The target, honestly.** The owner's aim is 0.965. That is above every team on
the board (the leaders were at 0.956 to 0.959, after 64 to 206 submissions each,
on a public split of only about 400 studies). A perfect 1.0 is not reachable
by anyone, because the expert labels themselves contain disagreement. So the
programme promises a method, not a number: find every real source of gain,
measure each one with a rule set before it runs, and keep only what passes.

**A claim we could not confirm.** Another competitor's public write-up says the
expert labels were made by two musculoskeletal radiologists plus an
adjudicator, with severity-thresholded criteria and "on the fence" cases graded
negative, and that report labels agree with them only about 82% of the time. The
competition's Data tab (pasted by the owner, 29 Sep) says **nothing** about who
labelled or how. So the claim is unverified. Our own 58 lean its way (graded
answers ranked better in L11, Effusion most of all), but that is the same panel
that suggested the idea. **Severity-matched training targets therefore stay a
candidate, behind the ideas below, not the lead.**

**What the Data tab does add** (recorded in `docs/COMPETITION.md`):
- about 1,300 test studies, so the public board scores about 400;
- prevalence is not guaranteed to match across train, public and private;
- every DICOM keeps 86 allowlisted metadata tags.

**The programme, cheapest first:**

| Step | What | Why it could help | Judged by (rule set now) | Cost |
|---|---|---|---|---|
| M1 | `08_meta_and_stack.py` Part 1-2: which header tags survive; age alone as a predictor | if age is present, it is a strong prior for osteoarthritis, and PF OA and Lateral OA are our weakest findings | information only: it decides whether patient facts join S1 | CPU minutes |
| S1 | same script, Part 3: a second-stage logistic regression per finding over all twelve T6 predictions (plus patient facts if present), cross-fitted by fold | findings travel together (effusion and synovitis, OA across compartments) | adopted only if derived AUC on the 4,349 gains >= 0.005 with the 95% interval above zero **and** the 58 do not fall | CPU minutes |
| T9 | T6 retrained with **self-teaching**: target = 0.5 x report label + 0.5 x T6's held-out prediction (`train_windows v5`, `TEACHER_WEIGHT = 0.5`), fold 0 first | T6 (0.90 on the 58) already beats its labels (0.84); a teacher can supply what reports leave out (Fracture: 31% of expert labels, 7% of reports) | folds 1-4 only if T9 fold 0 beats T6 fold 0 on the 58 by >= 0.01, paired, interval above zero. Its derived AUC is flattered (the teacher saw this fold's labels), so it is not used | 1.5 GPU h, then 5.5 |
| B1 | a bigger backbone at 384 px (ConvNeXt-Small, or CoAtNet as the leaders use) | the leaders' single model scores 0.91-0.92 on the 58, ours 0.885-0.891 | fold 0 against T6 fold 0 on the 870 (same labels, so fair): >= +0.005, interval above zero | about 3.5 GPU h a fold |
| L2 | severity-matched targets (needs a graded full label run) | only if the protocol claim is confirmed, or B1 and T9 are exhausted | set when it is scheduled | 13 + 8.5 GPU h |
| F | final assembly: every passing idea, several seeds, test-time augmentation | reliable small gains | leaderboard, two final picks | last week |

Dropped, with the evidence: longer training (T6's folds were flat by epochs 5 to
8) and more slices (T7).

**Two lessons from building S1**, before it ever ran on real data:
- **Pooling cross-fitted folds costs AUC that does not exist.** Each fold is
  scored by its own stacker, and each stacker has its own offset and scale.
  Ranking all folds together mixes five scales. On synthetic data, a stacker
  given nothing but a finding's own prediction lost 0.004 pooled and nothing
  fold by fold. The real submission uses one stacker, so the comparison is now
  made fold by fold (mistake 41).
- **A stacker dilutes findings whose own head is already right.** Each finding's
  model also receives eleven other inputs, and on a few hundred rows their
  small, noisy weights cost 0.01 to 0.02 on the findings that had nothing to
  borrow. Each finding's own prediction is now scaled up before fitting, so the
  penalty barely touches it: trust your own head, and borrow only when the data
  insists. Measured fold by fold on the synthetic set, the remaining cost is
  under 0.01 on 80 rows per fold. The real folds have about 870.

**First results (29-30 Sep):**

| Step | Result | Verdict |
|---|---|---|
| M1 | 4,407 headers read, 0 unreadable, 83 distinct tags. **Age: 0%** (stripped everywhere), height and weight 0%. Sex 90%, field strength 95% (1.5 T 2,543; 3 T 1,601), vendor and model 100%, and **PatientID** present | no age, so no age prior. PatientID raised a new question (below) |
| S1 | cross-finding: derived **-0.0020** [-0.0027, -0.0013], the 58 +0.0007 [-0.0050, +0.0070]. With sex and field strength: derived -0.0016, the 58 -0.0036 | **FAIL, closed.** T6's twelve heads share one backbone, so what findings share is already inside the model. A second stage has nothing left to add |
| T9 fold 0 | REAL AUC **0.902** (T6 fold 0: 0.885, **+0.017**), rising every epoch (0.802 to 0.903), best at epoch 7. Per finding: ACL 0.940, MCL 0.932, Medial Meniscus 0.904, Lateral Meniscus 0.889, Medial OA 0.980, Lateral OA 0.851, PF OA 0.798, Effusion 0.856, Synovitis 0.834, Baker's 0.962, Contusion 0.926, Fracture 0.953. Derived 0.867 (flattered, not used). Mean training target 0.373 with the teacher against 0.298 from reports alone. 94 min | **one model now matches T6's five-fold ensemble (0.901).** The rule also needs the paired interval above zero: `07_compare_oof.py v2` (BASELINE T6 fold 0, JUDGE the 58) runs next |

**A new check from M1: one patient, several studies?** The headers keep
PatientID. If one patient has several studies (both knees, or a repeat scan),
two things could be flattered:
- **every REAL AUC so far**, if any of the 58 share a patient with a study we
  trained on;
- **every derived AUC**, if a patient's studies sit in different folds.

`08_meta_and_stack.py v2` counts both, printing counts only and never an ID.
If the 58 are linked to training studies, the numbers above would need
re-reading. It is cheap enough to settle before any more GPU time.

**The paired check (30 Sep): T9 PASSES.** `07_compare_oof v2`, judged on the 58:
T9 fold 0 minus T6 fold 0 = **+0.0166**, 95% interval **[+0.0051, +0.0291]**,
ahead in 100% of 2,000 redraws. The rule asked for at least 0.01 with the
interval above zero, so **T9's folds 1 to 4 are trained next.**
- **Gains are broad:** T9 is ahead on 9 of 12 findings on the 58. The largest
  are Lateral Meniscus (+0.049), Synovitis (+0.049), Lateral OA (+0.039), MCL
  (+0.032), Medial Meniscus (+0.025) and Medial OA (+0.016). It is behind on
  Effusion (-0.017), Contusion (-0.007) and Baker's (-0.005), all small.
- **Averaging T6 with T9 is worse than T9 alone** (the 58: -0.0066
  [-0.0144, +0.0007]), so the student replaces its teacher rather than joining
  it in an ensemble. The two rank studies alike (Spearman 0.946), which is
  expected: one learned from the other.
- **Patients (08 v2):** 4,407 distinct PatientIDs for 4,407 studies. No patient
  has two studies, none of the 58 is linked to a training study, and no patient
  spans two folds. Honest limit: if the IDs were re-drawn for every study
  during anonymisation, a real repeat patient would be invisible to this check.
  So it rules out visible linkage, not every linkage.

**Rule for the next step, set now:** T9's five folds are submitted as one
group. They become the entry if the public score beats T6's 0.916. The 58 are
recomputed by the submission as a parity check, as always.

**T9 folds 1-4 (30 Sep):** REAL AUC **0.898, 0.902, 0.900, 0.900**, all best at
the last epoch, 80 min per fold (10 min per epoch). **The four averaged:
0.903.** Per finding (four averaged): ACL 0.924, MCL 0.932, Medial Meniscus
0.910, Lateral Meniscus 0.868, Medial OA 0.986, Lateral OA 0.818, PF OA 0.819,
Effusion 0.889, Synovitis 0.829, Baker's 0.960, Contusion 0.941, Fracture 0.957.

**What this changes: averaging now adds much less.** T6's single folds scored
0.885 to 0.891 and their average 0.901 (+0.012 from averaging). T9's single
folds score 0.898 to 0.902, but four averaged give only 0.903 (+0.003). The
students all learned from the same teacher, T6's five-fold ensemble, so they
share its mistakes, and averaging has less to cancel. So a large part of T9's
single-model gain is **the ensemble's knowledge compressed into one model**.
That is valuable (one model does the work of five), but at the five-fold level
the expected gain over T6 is a few thousandths, inside the 58's noise. **The
leaderboard decides**, under the rule already set: T9 becomes the entry if its
public score beats T6's 0.916.

**T9's five folds on the leaderboard (30 Sep): public 0.919** (make_submission
Version 12; T6 five folds 0.916). The rule said T9 becomes the entry if it
beats 0.916, so **T9 is now the entry**. +0.003 is inside the public board's
noise, as the averaging pattern above predicted; the stronger evidence for T9
is the paired check on the 58.

**B1: a bigger model that sees more (built 30 Sep; rule set now).**

| Change from T9 | Why | Rejected alternative |
|---|---|---|
| **ConvNeXt-Small** (49.5 million weights) instead of Tiny (27.8 million): same family and pretraining, 27 blocks in its third stage against 9 | capacity: the leaders' larger models score about 0.02 more on the 58 | CoAtNet, as the leaders use: slower still on a T4, and a new family to debug with three weeks left |
| **384 px on the same 140 mm** (0.36 mm per pixel, from 0.42) | finer detail for small tears and thin cartilage | 448 px: about 1.4 times the cost again, and the caches would pass Kaggle's 20 GB even split by plane |
| **Taught by T9's five folds** (TEACHER_WEIGHT 0.5) | T9 is a better teacher than T6 was | untaught: T9 showed teaching is worth +0.017 on the 58 |
| **Both T4 GPUs** (`train_windows v6`, `MULTI_GPU = True`) | B1 costs about 2.5 times T9 per step; every run so far used one of the two GPUs Kaggle provides | none: a free speed-up. It cannot be tested here (no GPU), so the first epoch's time on Kaggle is its test |

B1 needs **four new caches** (`preprocess_images v9`, `SIZE = 384`,
`N_SLICES = 12`), split by plane because all three planes at 384 px would be
about 23 GB. They are primary sagittal + coronal (about 15.6 GB), primary axial
(about 7.8 GB), and the same two for the secondary series. **Built 1 Oct**
(ledger P19): 15.6 / 7.8 / 15.6 / 7.8 GB in 21 / 16 / 20 / 4 minutes, nothing
unreadable, no wrong plane labels, every primary plane in 100% of studies.

**B1's first run died silently (1 Oct).** `train_windows v6` on two GPUs found
every input, printed "training on 2 GPUs", and then printed nothing for 65
minutes until Kaggle reported "Kernel died". T6's epochs took 10 to 12 minutes,
so epoch 0 never finished. A dead kernel with no Python error usually means
the machine killed the process, most often for running out of RAM. A GPU
out-of-memory normally raises an error. But the log cannot tell slow from
starved: the script printed only once per epoch (mistake 42).

`train_windows v7` makes the next run diagnose itself:
- a progress line every 25 steps (speed, minutes left in the epoch, peak GPU
  memory per card, RAM in use), flushed at once;
- `TRIAL_STEPS`: one short epoch validated on 40 studies, minutes instead of hours;
- `GRAD_CHECKPOINT`: recompute activations in the backward pass for far less
  GPU memory at about 30% more time. A test shows the gradients are identical.

The plan: a 40-step trial on two GPUs. If it dies, the last progress line shows
which memory was filling, and the next trial isolates the cause (one GPU, or
checkpointing on). B1's rule is unchanged.

**The 40-step trial (v7, 1 Oct) explains the crash, and shows a second problem.**
- **RAM climbs about 0.2 GB per step** (3.5 to 8.7 to 11.3 GB over 40 steps,
  then 14.4 after validation). At that rate the 31 GB machine is full after
  about 150 steps, which is where the first run died (65 minutes at this
  speed). Cause found.
- **25.8 s per step**: 434 steps make about 3 hours per epoch, 25 hours per
  fold. T7 (four fresh split caches, ConvNeXt-Tiny, one GPU) ran 11.7
  minutes per epoch, so the slowdown comes from what B1 changed (network,
  384 px, two GPUs), not from split caches as such. Validation was slow too
  (98 studies in 4.9 minutes).
- **The GPUs were nearly empty** (peak 4.3 and 3.6 of 15 GB), so GPU memory is not
  the limit. The trial's AUC (0.56) is meaningless: 40 steps is 9% of an
  epoch, still in the learning-rate warm-up.

`train_windows v8` adds `SPEED_CHECK`. It reads 10 real batches with no GPU
work (data speed and RAM growth), then trains on one fixed random batch already
on the GPU (network speed), for ConvNeXt-Small and -Tiny on one and two GPUs. It
prints which half is the limit and the minutes per epoch for each choice, in a
few minutes instead of a 3-hour epoch.

**GPU quota at zero (1 Oct).** The week's 30 GPU hours are spent, mostly by T9's
five folds, B1's dead run and the trial; it resets in about 29 hours. Until then
no training or GPU submission can run. Three consequences:
- **Finals selected now**, needing no GPU: make_submission Version 12 (T9,
  0.919) and Version 10 (T6, 0.916), so the entry is safe whatever follows.
- **The data half of the speed check runs on CPU** (`train_windows v9`,
  `SPEED_NETWORK = "gpu"`: in a notebook without a GPU it times reading the
  caches and the RAM growth, then stops). That half is the suspect for the RAM
  leak, so it is answered before the reset.
- **The budget to the deadline is about three resets of 30 hours** (the next
  three weeks, the last one cut short on 22 October). B1 must fit inside it: if
  ConvNeXt-Small cannot run near T6's speed, B1 becomes ConvNeXt-Tiny at
  384 px (about 2 hours per fold), which still tests the finer images.

**The speed check (v9, 4 Oct) found the cause: the second GPU.**

| Part, ConvNeXt at 384 px | s/step | Minutes per epoch (training) |
|---|---|---|
| Reading the caches (4 workers, no GPU work) | **0.1** (RAM 1.2 to 1.9 GB) | not the limit |
| ConvNeXt-Small, one GPU | **1.7** (GPU peak 7.4 of 15 GB) | about 13 |
| ConvNeXt-Small, two GPUs | **23.3** | about 168 |
| ConvNeXt-Tiny, one GPU | 1.2 | about 9 |
| ConvNeXt-Tiny, two GPUs | 23.0 | about 167 |

- **Splitting each step across both T4s made it 14 times slower**, for either
  backbone. Each piece is two studies, so DataParallel copies the whole model
  to the second card and gathers the results every quarter-step. On these
  machines that copying costs far more than the second card saves. RAM rose
  only in the two-GPU runs, so the leak that killed B1a most likely came from
  the same place. That is an inference from these numbers, not yet confirmed.
- **Reading the data is not the problem** (0.1 s/step, RAM nearly flat), so the
  384 px caches are fine as built.
- **On one GPU ConvNeXt-Small is affordable:** about 13 minutes of training per epoch,
  about 2.5 hours per fold with validation (an estimate). T6 took 1.5 hours.
- `train_windows v10` turns `MULTI_GPU` off by default. It had been on since v6
  as a "free speed-up" that was never measured (mistake 43). B1 fold 0 runs
  next on one GPU. Its rule is unchanged.

**B1 fold 0 (5 Oct): REAL AUC 0.902, the same as T9 fold 0, with different strengths.**
On one GPU (`train_windows v10`): 2.3 s/step, 22.5 minutes per epoch, 181
minutes in all. RAM stayed flat at about 3 GB throughout, which confirms
that the earlier leak came from the two-GPU split. REAL by epoch: 0.808,
0.875, 0.890, 0.902, 0.897, 0.901, **0.902** (epoch 6, kept), 0.901.
Derived 0.865 (flattered by the teacher, not used).

| Finding (the 58) | T9 fold 0 | B1 fold 0 | Change |
|---|---|---|---|
| PF OA | 0.798 | 0.828 | **+0.030** |
| Effusion | 0.856 | 0.877 | +0.021 |
| Synovitis | 0.834 | 0.847 | +0.013 |
| MCL | 0.932 | 0.943 | +0.011 |
| Lateral Meniscus | 0.889 | 0.826 | **-0.063** |
| Contusion | 0.926 | 0.908 | -0.018 |
| ACL, Medial Meniscus, Medial OA, Lateral OA, Baker's, Fracture | | | within 0.006 |

Same total, different mistakes: PF OA, the weakness the finer images were
meant to help, gained the most. Equal totals with different strengths are
what averaging can use, and B1's rule judges exactly that (the average of B1
and T9 against T9, on the 58, at least +0.01). The verdict is pending.

**B1's verdict (5 Oct): FAIL. Its other folds are not trained.** `07_compare_oof v3`,
`CHALLENGER = "average"`, judged on the 58: the average of B1 fold 0 and T9 fold 0
minus T9 fold 0 = **+0.0039**, 95% interval [-0.0024, +0.0103], ahead in 90% of
redraws. The rule asked for at least +0.01 with the interval above zero.
- On the 870 the average is ahead by +0.0015 [+0.0000, +0.0030], in 98% of
  redraws. That is probably real, but far too small to pay for about 12 GPU hours.
- **Why so little:** the two models rank the studies almost alike (Spearman 0.953 on
  the 58, 0.961 on the 870). B1 learned half its targets from T9, so it
  inherited T9's opinions, just as T9 inherited T6's (0.946). Teaching makes each
  student stronger but less different from its teacher, and an average gains only
  from differences. The bigger network and finer images did not change that.
- **Lateral Meniscus -0.063 on the 58 was noise:** on the 870, B1 is ahead on it
  (0.862 against 0.854). This is the 58's noise warning again (the Medial Meniscus
  case in E4 was the same).

**The public 0.943 stack, and a decision (5 Oct).** The owner pointed to two
public notebooks scoring 0.943. Kaggle is blocked from the build environment,
but another competitor's public audit of the same stack describes it: an
ensemble that re-runs **other teams' trained models**, mostly one author's
CoAtNet checkpoints ("Raptor" MaxSpan, WideDense, Native384) plus forks of the
"DINOsaur" notebooks. The "fast 2xT4" notebook is a faster runner for the same
models. **Decision (owner): learn ideas only. The entry stays our own models.**
The rejected alternatives were a public-stack run as one of the two final picks,
or building on the stack. Either would raise the leaderboard number, but would
not be our work to explain or publish.

**One idea from it is worth testing ourselves:** their models read **64 slices
from 2-98% of each series**; ours read **12 slices from 15-85%**. In a sagittal
series the outer slices hold the far medial and lateral sides of the knee
(meniscal bodies, compartment edges), and we cut 15% off each end. T7 changed
the density inside the same span, so the edges have never been tested. It is
queued as **S2** (new caches with `SPAN = (0.02, 0.98)`), with its rule set
when it is scheduled.

**Test-time mirroring (TTA), built now, with its rule set before it runs.**
Mirroring a whole study (sagittal slice order reversed; coronal and axial
images flipped left-right, which is the existing `canonicalise` function)
turns a right knee into what a left knee looks like. The model trained on
both sides unmirrored, so a mirrored study is a view it knows. `make_submission`
averages each model's plain and mirrored predictions (`TTA_MIRROR`, v13).
- **The test:** `train_windows v11`, `EVALUATE = True`, scores T9's five
  fold models on their own held-out studies (all 4,349) and on the 58, plain
  and mirrored. The plain scores must reproduce the derived AUC each
  checkpoint saved at training, which checks that the split, caches and
  models are the same.
- **The rule:** TTA goes into the submission only if the derived gain, fold by fold, is
  **at least +0.002 with the paired 95% interval above zero**, and the 58 do not
  fall. On 4,349 studies the interval is about plus or minus 0.0012, so +0.002
  is a real, measurable gain. It costs about 30 GPU minutes, and TTA costs no
  training.

**Test-time mirroring: FAIL (6 Oct).** `train_windows v12`, `EVALUATE`, T9's five folds.
The plain scores reproduced each checkpoint's saved derived AUC exactly
(0.8668, 0.8771, 0.8820, 0.8732 for the folds shown), so the split, caches
and models were the same as in training.
- **Derived, 4,349 studies, fold by fold:** plain 0.8753, mirrored alone 0.8744,
  plain + mirrored 0.8757: **+0.0004** [+0.0000, +0.0009], ahead in 98%. The rule
  needed +0.002. Per finding the gains are all within 0.003 (Fracture +0.003).
- **The 58:** plain 0.9038, with mirroring 0.9063 (+0.0025 [-0.0015, +0.0069]),
  within the noise.
- **Why:** the model scores a mirrored knee almost exactly as the original
  (0.8744 against 0.8753). It trained on left and right knees unmirrored, so it
  has already learned both orientations, and the mirrored copy brings almost no
  new information. Submissions stay plain. (The first attempt never left
  Kaggle's queue: 8 hours with no output and almost no quota used.)

**S2: does reading the outer slices help? (rule set now)** The one idea
taken from the public stack. Ours reads 12 slices from 15-85% of each series;
S2 reads **16 slices from 2-98%**, which keeps the spacing between slices about
the same (96% / 16 against 70% / 12). Only the coverage changes. Everything
else is T9's recipe, **including its teacher (T6's five folds)**, so S2 fold 0
and T9 fold 0 differ in the slices alone and learn identical targets. That
makes the 870 a fair yardstick.
- **Caches:** four new notebooks (`preprocess_images v9`, `N_SLICES = 16`,
  `SIZE = 336`, `SPAN = (0.02, 0.98)`, split by plane: about 15.9 GB for
  sagittal + coronal and 8 GB for axial per series).
- **The rule:** S2's folds 1-4 are trained only if S2 fold 0 beats T9 fold 0 on the
  870 by **at least +0.005**, paired, with the interval above zero (`07_compare_oof`,
  `JUDGE = "derived"`, `CHALLENGER = "run"`), and does not fall on the 58. E4's
  870 interval was about plus or minus 0.0025, so +0.005 is twice the noise.

**S2 fold 0 (6 Oct): FAIL. The outer slices add nothing.** Same recipe, teacher
and targets as T9, with only the coverage changed (16 slices from 2-98%). It ran
at 1.0 s/step, 11 minutes per epoch, 89 minutes in all, with RAM flat. Best
epoch 7: **derived 0.864 against T9 fold 0's 0.8668 on the same 870 (about -0.003)**,
REAL 0.898 against 0.902. The rule needed at least +0.005 on the 870. A gain
below zero cannot meet it whatever the interval, so the paired run was not
needed. PF OA, the finding the coverage was meant to help, did not move (0.794
against 0.798). Per finding on the 58, everything else is within the 58's noise
(Medial Meniscus +0.009, MCL +0.020; Lateral Meniscus -0.026, Lateral OA -0.031).
The cut at 15-85% was not hiding anything the model could use.

**Where the gap is, and a change of direction (6 Oct).** Since T6, only
self-teaching has passed its rule; B1, test-time mirroring and S2 all failed.
The public board's top is now 0.964 (about 400 studies, after many submissions
each, so partly luck that will not carry to the private split). Another team's
measurements on the same 58 show where the distance comes from:

| | the 58 | public |
|---|---|---|
| our T9, one fold (five folds) | 0.902 | 0.919 |
| their best single CoAtNet | 0.912 to 0.920 | |
| their four models averaged | 0.930 | 0.939 |

Their best single model is only 0.01 to 0.02 ahead of ours; **most of their
lead comes from averaging models that make different mistakes.** Ours make the
same ones: T9 was taught by T6 and B1 by T9, so they rank studies almost
identically (Spearman about 0.95), and averaging them added little (B1 + T9:
+0.004). **Decision (owner): no more small refinements of T9. Build models
that disagree with it, and average.**

**G1: the same network, trained on different labels, with no teacher.**

| Change from T9 | Why | Rejected alternative |
|---|---|---|
| **Qwen3-14B graded labels** (`labels_llm2.csv`, L12) instead of Qwen3-8B's (`labels_llm.csv`) | different label errors give different model errors; and graded, they scored **0.863** on the 58 against 0.837 (+0.026 [+0.008, +0.044], L11, information only) | the rule reader's labels: different, but far weaker (0.760) |
| **graded targets** (`GRADED = True`): asserted major 0.95, no size 0.90, minor 0.85 | a small effusion should rank below a large one; this is the order L11 measured | grades as a second set of outputs: more to build and test with two weeks left |
| **no teacher** (`TEACHER_WEIGHT = 0`) | a model taught by T9 copies T9, which is exactly what made B1's average weak | taught by T9: stronger alone, but no use in an average |
| everything else T9's (ConvNeXt-Tiny, 336 px caches, 8 epochs) | one change of purpose at a time; reuses the caches, so no new preprocessing | |

**L11's own rule said no full run.** That rule asked whether the 14B labels
should *replace* the 8B ones (the ungraded score had to gain 0.02, and lost
0.005). The full run is now made for a different purpose, a second, different
model, and G1's rule below decides whether it earns a place. This is recorded
as an override, not hidden.

**Cost.** The label run takes about 13 GPU hours (two sessions: it stops at
the time budget, saves, and the next session resumes; `labels_llm v8`). G1
fold 0 takes about 1.6 hours and folds 1-4 about 6.5. That is about 21 of the
week's 24 hours, which are lost at the 10 October reset if unused.

**L12 session 1:** 3,056 of 4,407 reports read in the 8-hour budget, none unreadable, at 9.4 seconds a report (10.9 near the end, because reports are read shortest first). The 36 expert studies read so far score 0.825 ungraded and **0.853 graded**, the same pattern as L11's trial. The remaining 1,351 reports take about 4.5 hours, one session.

**L12 complete:** session 2 resumed from the 3,056 answers and read the last 1,351 in 4.6 hours. All 4,407 studies are labelled, none unreadable. On all 58 expert studies the full run reproduces L11's trial exactly (ungraded 0.832, **graded 0.863**), as the same reader should. About 12.6 GPU hours in all. G1 fold 0 trains next.

**G1 fold 0 (15 Oct): FAIL, closed.** Alone it scored **0.876** on the 58 (T9 fold 0 0.902; the untaught T6 fold 0 0.885). Its mistakes did differ from T9's: the two rank studies with Spearman 0.90, against about 0.95 for a taught pair, and it was better on Effusion (0.892 against 0.856), Baker's and Contusion. But the **average of G1 and T9 scored 0.8957 against T9's 0.9020: -0.0064 [-0.016, +0.002]**, where the rule needed +0.01 with the interval above zero. The held-out 870 agree (-0.0076, interval below zero). Synovitis alone fell from 0.834 to 0.771 in the average.

**What G1 teaches.** Disagreement is necessary for an average to help, but not enough: the members must also be nearly as strong as each other. G1 gave up 0.026 to be different and gained less than that back. The leaders' averaged models are each 0.91 to 0.92 on the 58, about as strong as one another, which is why theirs add up. A useful second model has to be different *and* about 0.90 on its own, and with the graded labels an untaught model is not. Building one (a different, larger network family) would cost more GPU time than the week left holds, so **T9 stays the entry**.

**Final submissions (15 Oct, owner):** make_submission **Version 12** (T9 five folds, public 0.919) and **Version 10** (T6 five folds, public 0.916) are ticked as the two final picks. Experiments stop here.

**The paper (15 Oct).** A manuscript for Radiology: Artificial Intelligence leads with the label source and the negative results. Checked against the CLAIM 2024 checklist, it lacked a table of each partition's make-up (item 36), per-finding intervals (38), a failure analysis (39) and subgroup results (30, 37). `09_cohort_and_errors.py v1` (CPU, no GPU quota) answers all four from T9's saved predictions and one DICOM header per study. Its failure analysis asks a question the paper needs: do the model's misses on the 58 fall where the reports were silent? It prints and saves aggregates only.

**C1, its result (16 Oct).** The five-fold entry scores **0.904 [0.869, 0.932]** on the 58. Its errors sit where reports and experts disagree: it missed **16% (4 of 25)** of expert positives the report never mentioned against **2% (5 of 203)** the report stated, and **15% (13 of 85)** of the negatives a report called present raised a false alarm, against under 1% of the rest. The model learned the reports' view, including where the reports were wrong; that is the paper's central finding. The 58 are also enriched: fractures are stated in 31% of their reports against 6% of the training pool's. Subgroups by sex, field strength and vendor differ by at most 0.027 on the held-out folds.

**The private leaderboard (25 Oct).** T9 (Version 12) scored **0.901** on the private split (about 900 studies) and T6 (Version 10) **0.897**; rank 4,131 of 6,425 that day, **4,035 of 6,425** in the final standings (recorded 31 Dec). The winner scored 0.960 and the median team 0.925. Three things the private scores settle. First, the public split did not mislead us about order: every version lost 0.009 to 0.020 going to the private split, and the two splits rank all nine versions the same way except Versions 4 and 5, which swap by 0.001. Second, the label change held: 0.745 to 0.874 on the private split (+0.129), against 0.754 to 0.886 on the public. Third, once five folds are averaged, self-teaching is worth about 0.003 to 0.004, not the 0.017 one fold showed: +0.003 on the 58 (0.901 to 0.904), +0.003 public and +0.004 private. Averaging folds and self-teaching fix partly the same errors. The gap to the leaders, about 0.03 on the 58 and 0.06 on the private split, was never closing. The entry was not competitive; what it measured about labels is what the paper reports.

**Library versions (25 Oct).** No script logged its library versions, so the paper cannot state them from the record. `kaggle/10_versions.py v2` (GPU T4 for seconds, no inputs: the CPU image ships a different PyTorch build) prints them and a sentence for the manuscript. Run it in the same Kaggle environment as the training notebooks: if those are pinned to an original environment, pin the scratch notebook to the same; if they use the latest environment, the paper must name the image date. bitsandbytes was pip-installed at run time by `labels_llm`, so its exact version is not recoverable unless that run's log shows it. **Result:** in the pinned GPU environment the runs used: Python 3.13.15, PyTorch 2.11.0 (CUDA 12.8, cuDNN 9.19), torchvision 0.26.0, timm 1.0.29, Transformers 5.16.1, Accelerate 1.14.0, pydicom 3.0.2, OpenCV 4.14.0, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1. The first run used Accelerator None and reported the CPU image (torch 2.11.0+cpu), which is why v2 insists on a GPU.

**The ledger supplement (25 Oct).** The paper's Supplemental Material is this ledger in cleaned form: Tables S1 (labelling runs), S2 (exploratory models, before rules), S3 (every rule-judged change), S4 (all nine submissions, public and private) and S5 (runs that produced no result). For each rule in S3 the git history gives the commit that first recorded the rule and the one that first recorded its result: the rule came first every time, by 9 minutes (E3) to 9 days (G1). E3 is reported as the exception it was: its rule fixed the weighting but no minimum gain. CLAIM item 42 is met by it.

**G1's rule, set before it runs.** Folds 1-4 are trained only if the **average
of G1 fold 0 and T9 fold 0 beats T9 fold 0 on the 58 by at least 0.01**,
paired bootstrap, interval above zero (`07_compare_oof v3`, `CHALLENGER =
"average"`, `JUDGE = "real"`). The derived AUC cannot judge G1, because its
held-out labels are not T9's. The comparison is fair only on the same folds,
so `train_windows v13` refuses a label file that misses any study.

**B1's rule, set before it runs.** B1 is meant to join T9, so it is judged the way it
would be used: the **average of B1 fold 0 and T9 fold 0 must beat T9 fold 0 on
the 58 by at least 0.01**, paired bootstrap, interval above zero
(`07_compare_oof v3`, `CHALLENGER = "average"`). Only then are its folds 1-4
trained. If B1 alone beats T9 by that margin, the average almost certainly does
too; if B1 merely copies T9, the average cannot pass.

---

# PART V. ENGINEERING DISCIPLINE

## Chapter 16. How we test and validate

### 16.1 Layers of checking

| Layer | What it catches | Example |
|---|---|---|
| **Automated tests** (257, run locally) | logic errors, before Kaggle | slice order, flips, laterality, masking, negation |
| **Synthetic end-to-end run** | pieces that do not fit together | all three image scripts on fake DICOMs laid out like the competition |
| **Drift tests** | copies of shared code, or of this guide, diverging | the volume block must be identical in preprocess and submission; this guide and its web page must share chapters and date |
| **Trial runs on real data** | environment and data surprises | `LIMIT = 50`; stopping after epoch 0 |
| **Built-in self-checks** | wrong assumptions at scale | the position rule re-checked on 2,282 studies |
| **Measurement against the 58** | whether labels and model are actually right | F1 per finding; REAL AUC per finding |
| **Hypothesis switches** | plausible guesses that are wrong | all three contradicted |

### 16.2 Why synthetic data

Rule 2.4.b forbids copying competition data, so the tests build **fake DICOM
files** with known properties (a bright stripe on one side, deliberately reversed
file order, a knee placed at x = -80 mm with no side tag) and assert the pipeline
does the right thing. Because we built the fakes, we know the right answer.

### 16.3 What the tests pin down (selection)

- A sagittal stack comes out in the same order whichever way the scanner points
  the normal.
- Slices are ordered by position, not by file name.
- An image whose row direction points the "wrong" way is flipped, and exactly
  mirrored.
- "SAG T2 FS" is **not** read as a side: Turkish *sağ* (right) loses its accent
  and becomes "sag", the universal abbreviation for sagittal.
- "BRIGHT" does not count as "right".
- The position rule: -76 mm is right, +78 mm is left, 5 mm is unknown.
- A written side beats position, and both are recorded.
- Mirroring twice gives back the original.
- The model's output is finite with missing planes, and **a missing plane's
  pixels cannot change the output at all**.
- The label reader: every negation mechanism, pseudo-negation, compound words,
  word boundaries, Greek normalisation, context suppression.
- The whole preprocess, then train, then submit chain runs on a synthetic mount
  and produces a submission with the right rows and columns.

### 16.4 The two bugs the end-to-end test caught before Kaggle

1. The plane-coverage report used `>>` (bit shift) on a pandas column, which
   pandas does not support. The full preprocessing run would have **crashed at
   its final report after 34 minutes of work**.
2. On tiny data every AUC can be undefined, so no epoch ever beat the starting
   "best", and **no checkpoint was saved**. The first epoch is now always saved.

---

## Chapter 17. Every mistake so far, and what it taught

The mistakes are the most educational part of the build. Each one is a pattern
you will meet again.

| # | Mistake | How it showed | Lesson |
|---|---|---|---|
| 1 | Summing a mostly-empty column | "ACL 0.5%" when the truth was "58 labelled studies" | Count empty cells separately. Missing data can look like rare data |
| 2 | `Path.suffix` on dotted UIDs | files "had" 38-digit extensions | Know your data's naming before using convenience functions |
| 3 | "Is this prose?" by length | a 64-character UID passed as a report | Prose has spaces; test the property you actually mean |
| 4 | Hard-coded mount path | `FileNotFoundError` on the first run | Search for a file that only exists in the right place |
| 5 | English "not" missing from negation | "is not torn" read as a tear | Test the obvious phrasings in every language, English included |
| 6 | OA as whole phrases | Medial OA found in 0.7% vs 26% true | Model the way people actually write, not the textbook term |
| 7 | Turkish negator at the end | every Turkish denial read as positive | Languages differ in *structure*, not just vocabulary |
| 8 | Normality assertions ignored | "LCL und MCL intakt" not read as negative | "Normal" is also a way of saying "no" |
| 9 | Missing word boundaries | "sin" inside "sinovitis", "normal" inside "abnormal" | Boundaries on both sides, always |
| 10 | Turkish/German morphology, three times | suffixes broke matches in three different term types | Fix a recurring class in one place, not phrase by phrase |
| 11 | Greek micro sign vs mu | Greek reports matched nothing | Identical-looking characters can differ; normalise text |
| 12 | Macro F1 over 10 findings in one run and 12 in the other | an improvement of 0.10 looked like 0.006 | Compare like with like; "found nothing" scores 0 |
| 13 | Chained notebook cells | `NameError` after a kernel restart | Self-contained scripts; one cell |
| 14 | F1-only hypothesis verdict | a clear improvement called "inconclusive" | Check your test can detect the effect you are looking for |
| 15 | Suppressed matches counted as vocabulary gaps | 500 fake "Contusion gaps" | Keep categories that mean different things apart |
| 16 | Stale browser tab | an old script re-run, old numbers | Print a version line first |
| 17 | `>>` on a pandas column (twice: preprocess v2, then train v8) | caught by the end-to-end test, both times | Run the whole chain on fake data before the real one; a recurring slip is why that test exists |
| 18 | Undefined AUC meant no checkpoint was saved | caught by the end-to-end test | Handle the degenerate case explicitly |
| 19 | Side known for only 52% of knees | trial laterality report | Look for the information in several places and cross-check them |
| 20 | Cache size stated as 1 GB | the real run wrote 8.1 GB | Cross-check an estimate against the trial you already have |
| 21 | The web guide drifted from this document within a day | three chapter titles differed | Two copies of the truth disagree; a test now compares them |
| 22 | `sorted(rglob(...))` to find three files | submission took 14.1 min for 3 studies | On network storage a search is a walk: stop at the first hit, stay out of the data folders, and time the step you suspect |
| 23 | Submission notebook saved with Internet on | Kaggle refused to submit it | The Internet setting belongs to each notebook: on for training (to fetch ImageNet weights), off for submission |
| 24 | Said sending reports to an outside AI service was a rules risk (2.4.b) | the host posted that it is allowed (2.6.b) | Read the host's clarifications in the forum before building on your own reading of a rule |
| 25 | Said the labels were "the most likely ceiling" | forum results show image models exceeding their labels, and better labels alone not helping | Your own numbers explain your own model; check what others have measured before ranking the work |
| 26 | Let the language model load wherever it fitted | 1,447.6 s per report, about 20 h for 58, with no warning | A silent fallback is a bug: check the hardware before starting and where things landed after loading, and refuse to continue on the slow path |
| 27 | One fixed batch size for reports sorted by length | out of GPU memory on the second batch | Memory need grows with batch size times length: leave headroom, and shrink the batch when it overflows instead of crashing |
| 28 | Any CSV with a study id and label columns counted as a label source | the submission file was listed, scored as all `nan` | Say what a thing is, not what it looks like: exclude files that hold test studies by name |
| 29 | Retried a failed GPU batch from inside the error handler | each retry had less memory free (797 to 15 MB) until one report could not fit; a 4-hour run crashed | An exception keeps the failed attempt alive while it is handled: leave the handler, free memory, then retry. And never let one item end a long run |
| 30 | Attached the notebook's latest version (the trial) instead of the crashed full run to resume from | the first log line said `58 already read`, not about 3,000; the run re-read 4,349 reports, about 4 hours more than needed | Kaggle attaches the latest version unless you pick one; read the resume count on the first line before walking away, and make the script say which file it resumed from |
| 31 | Predicted little or no gain from better labels | T2 gained +0.125 REAL AUC from the labels alone | A forum team's null result came from a model already at 0.903; results transfer between regimes badly. Predict, then measure, and record when the prediction was wrong |
| 32 | Proposed keeping consecutive slices around the centre of the stack | caught on reflection, before any code: sagittal slices step from side to side, so a central block drops both menisci and compartments | Check an idea against the anatomy before building it; a plan that sounds general can be wrong for one plane |
| 33 | Named the cause (a wrong CSV plane label) from one preview image, and built the fix before confirming it | the v5 check found 0 wrong labels and the picture did not change | A picture shows *that* something is wrong, not *why*. Confirm the cause with a diagnostic (here `04_inspect_series.py`) before building a fix. The real cause: an oblique ACL series chosen for being listed first |
| 34 | Started the worker pool before what the workers need existed (a settings variable, then the function itself) | the test hung; a debugger on the stuck processes showed the workers had died unable to find `work` | Worker processes are copies taken when the pool starts: define and prepare everything they use first. A hung job is worse than a crash, so a test now checks the order |
| 35 | Called DINOv2 "a stronger backbone" before measuring it on our data, and guessed 15 to 20 minutes an epoch | T5 scored REAL AUC 0.818 against ResNet18's 0.868, at 24.3 minutes an epoch | A result someone else got with their whole recipe is not a property of one part of it. Name the experiment by what changes ("a different backbone"), not by the hoped-for outcome |
| 36 | Validated the position side rule only on studies that already had a written side | found by reading another team's header study, 27 Sep. Measured where it is used: 98.0% correct, about 40 knees wrong, so no harm done this time | A check must be run where the rule is used. Agreement measured on the easy cases says nothing about the cases the rule exists for. And a scare from another team's data is a reason to measure, not a result |
| 37 | Read one fold's PF OA (0.830) as the pattern and called fold 0's 0.786 noise | the submission's table showed four of five folds near 0.79 and the average at 0.807, below T3's 0.830 | Judge a pattern on every fold, not the one that happens to be printed. The training script now prints every fold's per-finding scores (train_windows v2) |
| 38 | Set a decision rule with no margin ("submit if the ensemble beats 0.901") | the ensemble scored 0.902: the rule fired on a difference of 0.001, which is noise | A rule needs a margin at least as large as the yardstick's noise (about 0.02 on the 58), or it decides by chance. When the 58 cannot decide, say so and use the bigger yardstick |
| 39 | Relied on an end-to-end parity test whose synthetic scans could not tell two crop centres apart | a deliberate bug (the submission ignoring the crop centre) passed the test | A check only catches a difference its test data can show. Break the code on purpose and make sure the test fails; if it does not, change the test data |
| 40 | Recommended "better labels" as the likely source of the remaining gap without checking what the guide already recorded | Section 15.6 held another team's measurement: much better labels moved a strong model by only +0.006 | Before recommending an experiment, look up what has already been measured about it, and state the expected size of the gain beside the cost |
| 41 | Scored cross-fitted stackers by pooling all their folds into one ranking | caught on synthetic data before any run: a stacker using only each finding's own prediction lost 0.004, which a monotone rescaling cannot do within one fold | When different folds are scored by different fitted models, compare fold by fold; pooled rankings mix the models' scales and invent a loss (or a gain) |
| 42 | Sent a run about 2.5 times heavier than any before onto two GPUs, with a script that printed only once per epoch | it died after 65 minutes with no line at all, so slow and out of memory could not be told apart | A long run must report from its first minutes: speed and memory every few steps, and a short trial switch before the full run of any new setup |
| 43 | Made splitting across two GPUs the default (v6) as a "free speed-up" without timing it | the speed check measured each step 14 times slower on two GPUs (23.3 s against 1.7); together with mistake 42 it cost a dead run, a slow trial and a week's last GPU hours | A speed-up is a hypothesis until it is timed. Measure it against the plain setup before it becomes a default |
| 44 | Proposed G1 as "about 8 GPU hours on the existing labels" without checking that the 14B labels existed for every study | L11 was a trial: only the 58 had been read. Caught before any GPU time, but the true cost is about 21 hours, not 8 | Before quoting an experiment's cost, check that every input it needs exists at full size, and look in the ledger for how each was made |
| 45 | Quoted two sentences of a real report in a code comment and a test, and used real-looking study and series IDs in a test and two notes | a scan on 31 Dec, after the repository was already public | Invent every example. A private repository can become public, and git history keeps what a later commit removes. Scan before changing who can see it |

---

# PART VI. WHERE WE ARE

## Chapter 18. Status

| Stage | State | Key number |
|---|---|---|
| Reconnaissance | done | 58 labelled of 4,407 |
| Labels from reports (v8) | saved on Kaggle | macro F1 **0.650** on the 58 |
| Preprocessing (v2) | saved on Kaggle | 4,407 studies, 0 errors, side known for 98.3% |
| Training (v2) | done | best epoch 4: derived AUC 0.800, **REAL AUC 0.749** |
| Training on language-model labels (v4) | done | best epoch 5: **REAL AUC 0.874** (+0.125, labels alone) |
| Submission of that model (v3) | submitted | **public leaderboard 0.886** (was 0.754) |
| Preprocessing v6 (224 px, fixed grid, crop, series chosen by geometry) | **both caches built** (27 and 22 min) | primary: all planes, 136 oblique choices avoided; secondary: sagittal 96.7%, coronal 73.7%, axial 19.4% |
| T4: second series per plane (train v8, submit v8) | trained | REAL AUC **0.863** (T3 0.868), derived 0.828 (T3 0.843): no better alone |
| T7: T6 with 18 slices per series (preprocess v9, train_windows v4) | fold 0 trained; **closed** (alone +0.003, averaged with T6 +0.002 on 870) | fold 0 derived AUC 0.849 (T6 0.846; needed 0.856), REAL 0.890 (T6 0.885) | goes on if fold 0 derived AUC >= 0.856 (T6 0.846) |
| T6: 2.5-D windows, ConvNeXt-Tiny, five folds (preprocess v7, train_windows v1, submit v10) | **done, submitted** | five folds averaged: REAL AUC **0.901**, public leaderboard **0.916**: **the best so far** | compare fold 0 with T3's REAL AUC 0.868 |
| T5: DINOv2-small backbone (train v9, submit v9) | trained | REAL AUC **0.818**, derived 0.783 (T3 0.868 / 0.843): **clearly worse**; ensemble check next |
| Ensemble T2 + T3 + T4 (submit v8) | done, submitted | REAL AUC **0.891**, public leaderboard **0.907** (best until T6) |
| Ensemble T2 + T3 (make_submission v7) | done, submitted | REAL AUC **0.885**, public leaderboard **0.904**: the best so far |
| Training T3 on the v6 cache (train v7) | done, submitted | REAL AUC **0.868**, public leaderboard **0.893** (T2: 0.874 / 0.886): about the same, the best public score so far |
| Submission (v3) | submitted | **public leaderboard 0.754** (REAL AUC was 0.749); leaders at 0.956 to 0.959 (Section 15.4) |
| Language-model labels (labels_llm v6) | **all 4,407 done**, 0 unreadable | macro F1 **0.751**, target AUC **0.837** on the 58 (rule reader 0.650 / 0.760) |
| Label reader v7: Qwen3-14B in 4 bits, graded answers (Section 12.10) | trial done; **failed its rule, closed** | target AUC **0.832** on the 58 against v6's 0.837 (paired -0.005 [-0.021, +0.013]; needed +0.02); graded 0.863, a lead only |
| Programme to break 0.916 (Section 15.7): M1 + S1 (08_meta_and_stack v1), T9 self-teaching (train_windows v5) | M1 done (no age); **S1 failed, closed**; **T9 fold 0 REAL 0.902, PASSED** its paired rule (+0.0166 [+0.0051, +0.0291]); **folds 1-4 done** (0.898-0.902); **five folds: public 0.919, now the entry**; B1, TTA, S2 and **G1 failed** (G1 + T9 average -0.006 on the 58) | then submit T9's five folds; the entry if the public score beats 0.916 |

The estimate before training was a REAL AUC between 0.60 and 0.75; the baseline
landed at 0.749, and the public leaderboard confirmed it at 0.754. The pipeline
works end to end and our own measurement predicts the leaderboard. Retraining on
the language-model labels raised the REAL AUC to 0.874 and the public
leaderboard confirmed it at 0.886. The distance to the top has shrunk from about
0.2 to about 0.07.

## Chapter 19. What to try next, roughly in order of value

**Current order (29 Sep): the programme in Section 15.7** (M1, S1, T9, B1, then
L2 and the final assembly). The list below is the earlier ranking, kept as the
record of how we got here.

**Re-ranked after the forum reading (Section 15.4).** Each change is judged by the
REAL AUC first, since it tracked the leaderboard to within 0.005, then confirmed
by a submission. One change at a time, and every result goes into
`docs/EXPERIMENTS.md`.

1. **Done: language-model labels.** REAL AUC 0.749 to 0.874, public leaderboard
   0.754 to 0.886 (Sections 14.10 and 15.4). From here on, `labels_llm.csv` is
   the default label file, and 0.874 / 0.886 is the baseline to beat.
   **Tried: label reader v7** (Qwen3-14B, graded answers; Section 12.10): no
   better than v6 on the 58 (0.832 against 0.837), so it was closed after a
   30-minute trial. Grades ranked better (0.863), which is a lead, not a result.
2. **Rebuild the image input** (preprocessing v4 built, Section 13.9):
   - **T3: more pixels on the knee.** 224 pixels on a fixed 0.71 mm grid, cropped
     around the knee, instead of the whole image shrunk to 160. Trial, full run,
     then train v5 on it with nothing else changed.
   - **T4: a second series per plane** (the non-fat-suppressed one), from a
     second notebook running the same script with `SLOT_GROUP = "secondary"`.
     Trained (Section 14.12): REAL AUC 0.863, no better than T3 alone.
   - Slices stay 24 evenly spaced (the "consecutive slices" idea was withdrawn:
     mistake 32).
3. **Tried: DINOv2-small instead of ResNet18 (T5, Section 14.13):** REAL AUC
   0.818 against 0.868, derived 0.783 against 0.843: worse on both. ResNet18
   stays. A second try at the full learning rate is possible later but costs
   about 5 GPU hours.
4. **Train properly (five folds now built into T6, Section 14.14):** five-fold cross-validation, early stopping (the two runs
   peaked at epochs 4 and 5 of 12), and handling report silence explicitly (masking or
   down-weighting "not mentioned" instead of treating it as nearly absent).
5. **Ensembles:** first T2 + T3 (make_submission v7, Section 15.5), then the five
   fold models, then models from different recipes. A reliable last gain.
6. **Efficiency track:** keep the submission fast; ours runs in 0.1 minutes on the
   public studies (Section 15.3).

**What we will not do:** fork the public 0.940 notebook as our entry. It would
lift the score, but it would be someone else's work: nothing we could explain,
defend or publish as our contribution. Reading it to learn is fine; the
competition allows it and it is how the field learns.

## Chapter 20. Risks and honest limits

- **We are about 0.05 AUC behind the leaders** (0.907 against 0.956 to 0.959
  on the public board when last checked; it was 0.2 before the language-model
  labels).
- **Our yardsticks cannot see small changes.** The 58 track the public board to
  within about 0.02, and T3 against T2 moved them in opposite directions. Only
  changes worth more than about 0.02 can be judged; smaller ones need more
  validation data (cross-validation) before they can be trusted. With under four weeks to the deadline, only large changes are worth
  our GPU time.
- **Label noise still limits the model.** The language-model labels are right
  about 75% of the time by F1 (the rule reader's were 65%), and swapping them in
  was worth +0.125. The model averages away random errors, not systematic ones.
- **The 58 informed the label prompt.** The language model's definitions were
  written from what we learned on the 58. The public leaderboard (0.886 against
  a REAL AUC of 0.874) shows this did not flatter the score, but a paper must
  still say it.
- **The 58 are a small, noisy yardstick.** An AUC difference of a few hundredths
  on one finding is usually not real (Section 8.4).
- **The 58 have been looked at a lot.** We read their errors to improve the
  reader, so reader scores on them are optimistic. For the image model we have
  kept them out of every decision, and that must stay true.
- **Site differences.** 16 sites mean different scanners, sequences and
  languages. The hidden test may weight them differently.
- **Resolution.** 160 pixels and 24 slices may be too coarse for small tears.
- **The top band is one recipe.** About 200 teams sit at 0.941 on forks of one
  public notebook. Their public score says little about the private 70%, and a
  per-label weighting tuned on the public split may not hold. Our own number is
  worth more to us than their rank.
- **Time.** Five submissions a day, a 22 October deadline, and about 30 GPU hours
  a week. Changes should be chosen by expected value, not curiosity.

---

# PART VII. OWNING IT

## Chapter 21. Your thought process, polished

### 21.1 What you did well, in best-practice terms

| Your instinct | Its name in the field | Why it matters |
|---|---|---|
| "How do we test, how do we see if it is accurate?" | validation-first development | you asked for measurement before code, the right order |
| "No downloads, work where the data lives" | compute-to-data | the only viable approach at 569 GB |
| "Only .py files, paste into one cell" | reproducible, self-contained artefacts | exactly what the winner's obligations require |
| "Should I overwrite the cell or add one?" | single source of truth | two copies of the truth eventually disagree |
| "Is the multi-cell labels notebook right?" | clean re-run from scratch | the only run that proves anything is one from an empty state |
| "I don't want to look like I vibe coded this" | understanding debt | the right worry: code you cannot explain, you cannot fix |

### 21.2 Your original request, refined

What you asked at the start (paraphrased):

> "Help me build this, beginner-friendly, with best practices, and show me how to
> test that it is accurate."

A sharper version that gets better help from any engineer or AI:

> "Goal: a valid Kaggle submission for RSNA knee abnormalities by 22 October,
> ranked by macro AUC over 12 findings. Constraints: Kaggle-only compute, no data
> downloads, each notebook one pasteable .py file, private repo. Definition of
> done for each step: it runs from a clean notebook, prints its version, and
> reports a number I can compare with the last run. Before building anything,
> tell me how we will know if it is wrong. Explain every decision for a beginner,
> including the alternative you rejected and why."

What changed: a **goal with a metric**, explicit **constraints**, a **definition
of done**, and a request for the **failure test first**. Those four things turn
"help me" into a specification.

### 21.3 Habits to keep

1. **Ask "how would we know if this is wrong?"** before accepting any result.
2. **Change one thing at a time**, so a score change has one cause.
3. **Paste whole outputs**, and say which number surprises you.
4. **Distrust good news more than bad news.** A sudden jump usually means leakage
   or a bug.
5. **Write the reason down** when you choose something. Future you will not
   remember it.

## Chapter 22. Questions you should be able to answer

**Q: Why not just train on the 58 labelled studies?**
A: Fifty-eight is far too few to learn twelve findings from 3-D images, and it is
the only honest yardstick we have. Train on it and nothing is left to measure
with.

**Q: Where do the training labels come from?**
A: From the radiology reports, read two ways. The baseline used a multilingual
rule-based reader (negation, hedging, normality assertions, section filtering,
context suppression): macro F1 0.650 against the 58. An open language model
(Qwen3-8B, run inside Kaggle) now reads all 4,407 reports: macro F1 0.751,
target AUC 0.837 against the rule reader's 0.760.

**Q: Why two readers, rules and a language model?**
A: The rule reader came first: free, offline, and every label traces to the
words that produced it. The language model reads negation, hedging and ten
languages better (better on 10 of 12 findings), but its errors are harder to
inspect. Keeping both lets us measure each against the 58 and train on either
with one setting changed, so the effect of the labels alone can be measured.

**Q: How do you know the labels are good enough?**
A: They are measured against the 58 every round, with counts shown beside rates.
They are imperfect (F1 0.650); the image model is trained with soft targets that
reflect how certain each label is.

**Q: What does the model actually look at?**
A: One fluid-sensitive series in each of three planes, 24 slices each, resized to
160 x 160, all oriented consistently, with left knees mirrored to look like right
knees.

**Q: How do you know which knee it is?**
A: The DICOM tag or description when present. Otherwise the knee's x position:
DICOM x increases towards the patient's left and the knee sits off the midline.
That rule agreed with the written side on 98.8% of 2,282 studies.

**Q: Why no flip augmentation?**
A: Flipping swaps medial and lateral, which would corrupt four of the twelve
labels.

**Q: Why attention?**
A: A finding may be on 2 of 72 slices. Averaging would dilute it; attention
learns which slices matter.

**Q: Why sigmoid outputs?**
A: The findings co-occur. Each needs its own independent probability.

**Q: How do you choose the best model without leaking the 58?**
A: Checkpoints are chosen on a 434-study split with derived labels. The 58 are
only reported, never used to choose.

**Q: Why not train until the loss is zero, or for more epochs?**
A: The loss is measured against our derived labels, which are partly wrong, so
driving it to zero means memorising the mistakes too. With soft targets it
cannot reach zero anyway (a 0.95 target leaves about 0.2 even when fitted
perfectly). Our first run showed it: the loss fell every epoch (1.074 to
0.708), but the REAL AUC peaked at epoch 3 to 4 and fell to 0.720 by epoch 11.
The aim is a high AUC on scans the model has never seen; more epochs only help
alongside things that slow memorisation (augmentation, bigger inputs, a lower
learning rate), which is why top teams can train for 50.

**Q: What are the loss, derived AUC and REAL AUC each for?**
A: Three numbers, three jobs. The training loss (3,915 studies, derived
labels) checks that the model is learning at all. The derived AUC (434
held-out studies, derived labels) picks which epoch to keep: large enough to be
fairly steady, and using it costs nothing honest. The REAL AUC (58 studies,
expert labels) is only reported; it is the closest thing to the leaderboard but
too small and too precious to choose with. The derived AUC depends on which
labels were used, so it cannot be compared between runs with different labels;
the REAL AUC can.

**Q: What is the metric, in plain words?**
A: For each finding: if you pick one scan with it and one without, how often does
the model score the right one higher? Average that over the twelve findings.

**Q: What is the biggest weakness?**
A: The image input: one series per plane, shrunk to 160 pixels and 24 slices,
where leading teams crop the knee at 336 pixels and use several series. Labels
were the biggest weakness until the language-model labels lifted the REAL AUC
from 0.749 to 0.874. And the real yardstick is only 58 studies.

## Chapter 23. Protecting the work and publishing it

### 23.1 What protects it now

- **The GitHub repository is public; the rest is not.** It was private during
  the competition and is public now that it has ended, so the code, the ledger
  and this guide can be read by anyone there. `COPYRIGHT.md` still reserves all
  rights: readable is not the same as free to copy. Kaggle notebooks are private
  unless you choose to publish them; the claude.ai copy of the web guide is
  private to your account and the Vercel copy has a password (next point). The
  notebook copying described in the forum (a public notebook republished byte
  for byte with the credits removed) can only happen to **published** notebooks.
- **The live guide sits behind a password.** This no longer keeps the content
  secret, because the same HTML file is in the public repository; the gate stays
  until you decide to remove it. The web guide is also served from
  Vercel, so it opens on any device without a claude.ai login. Vercel builds it
  from the repository on every push to `main`: `docs/vercel.json` copies
  `docs/knee-build-guide.html` to `index.html` and publishes **only** that file
  (not the Markdown, not the ledger). `docs/middleware.js` runs before every
  request and asks for a username and password (HTTP Basic authentication); the
  page is not sent until they match. They are stored in the Vercel project's
  Environment Variables, never in git, and if they are missing the site refuses
  everyone instead of opening up (it *fails closed*). Every response also tells
  search engines not to index it. *Rejected alternatives, during the
  competition:* a public site (the guide is the whole method, and rule 3.6
  restricted sharing it);
  Vercel's built-in password protection (a paid add-on); a password box written
  in the page's own JavaScript (the page is already in the browser by then, so
  anyone can read it with View Source). `tests/test_guide_site.py` checks that
  only the guide is published and that the gate refuses a missing, wrong or
  garbled login and an unconfigured site; breaking the gate on purpose makes it
  fail. Basic authentication is only as strong as the password and HTTPS, which
  Vercel always uses: choose a long password and share it only with the team.
  **Live at https://rsna-knee-abnormality-detection-gui.vercel.app/** (also the repository's About link). Checked on 2026-09-25: a
  private browser window was asked for the password before anything loaded.
  **There is no sign-out, by design of Basic authentication.** The browser
  remembers the login and resends it with every request until the browser is
  fully quit (a private window: until every private window is closed; a phone:
  often days; a browser-saved password: indefinitely). To sign **everyone** out,
  change `GUIDE_PASSWORD` in Vercel and redeploy. On a shared computer, use a
  private window and do not save the password. *Decision (2026-09-25):* keep
  this rather than build a sign-in page with a time limit and a Sign out link,
  because the owner is the only reader and a standard browser feature is less to
  get wrong than custom login code. Revisit when the guide is shared with anyone
  else, especially on shared machines.
- **Publishing changes the terms.** Code posted publicly on Kaggle during the
  competition is deemed open-source licensed (rule 3.6). After that, others may
  copy it lawfully with attribution; your protection becomes credit, not
  exclusivity. So post nothing on Kaggle without deciding to.
- **A dated record of authorship.** Every git commit carries a timestamp, and
  Kaggle keeps every saved version. Together they show when each part was
  written, and by whom. Keep committing.
- **An explicit notice.** `COPYRIGHT.md` states ownership and lists what changes
  it: publishing on Kaggle, and winning (a prize-winning submission must be
  licensed CC-BY-NC 4.0 under rule 2.5).

### 23.2 Preparing for a journal paper

**What we could honestly claim.** Not "we beat the leaderboard": at 0.754 we do
not, and a paper claiming a method is best needs to show it. The stronger angle is
the question this build keeps measuring: **how the quality of report-derived
labels, and what reports leave unsaid, limits image models trained on them**,
across 12 findings and about ten languages. The label comparison against the 58
(rule reader, open language model, public label sets), report silence per
finding, and how each label source carries through to image-model performance
are all measurements we are set up to make.

**What reviewers will require:**
- **A reporting checklist.** Radiology AI journals expect CLAIM (the Checklist for
  Artificial Intelligence in Medical Imaging, updated 2024); prediction-model work
  also uses TRIPOD+AI.
- **Honest evaluation.** The 58 are a development panel (we tuned the rule reader
  on them), so they cannot be called an independent test. Confidence intervals on
  every number (Section 8.4). The leaderboard's hidden test is the only
  independent measurement, and only the host holds its labels.
- **Reproducibility.** Versioned scripts, open models, the experiment ledger
  (`docs/EXPERIMENTS.md`) and this guide are the raw material for the Methods.
- **Data terms.** The data belongs to RSNA under the competition rules and the
  RSNA MIRA licence: never redistribute it, cite it as RSNA asks, and check the
  rules on publication (and any wait until the competition ends) before submitting.
  The data is de-identified; journals still ask how ethics approval was handled.

**Possible venues** (to be chosen once there is a result worth writing up):
*Radiology: Artificial Intelligence* (RSNA's own AI journal), *European
Radiology*, *Skeletal Radiology*, *Journal of Imaging Informatics in Medicine*,
*npj Digital Medicine*.

## Chapter 24. Glossary

| Term | Meaning |
|---|---|
| **ACL / PCL / MCL / LCL** | anterior cruciate / posterior cruciate / medial collateral / lateral collateral ligament |
| **AMP** | automatic mixed precision: faster GPU maths in 16-bit where safe |
| **Anisotropic voxels** | 3-D pixels that are longer in one direction (here 0.28 x 0.28 x 3.5 mm) |
| **Attention (gated)** | learned weighting of many inputs by importance, with a gating factor |
| **AUC-ROC** | the probability that a random positive is ranked above a random negative |
| **Axial / Coronal / Sagittal** | top-down / front-on / side-on slicing planes |
| **Baker's cyst** | fluid-filled cyst behind the knee |
| **Basis** | our recorded reason for each derived label |
| **Batch** | examples processed together in one step |
| **Basic authentication** | the browser's own username-and-password box; the server sends nothing until the login matches |
| **BCE** | binary cross-entropy, the loss for yes/no probabilities |
| **Checkpoint** | a saved copy of the model's weights and settings |
| **Code competition** | submissions are notebooks re-run by Kaggle on hidden data |
| **Condyle** | rounded end of a bone (femoral condyles) |
| **Contusion** | bone bruise without a fracture line |
| **CNN** | convolutional neural network |
| **DICOM** | the standard medical-imaging file format: pixels plus tagged header |
| **Derived label** | a label produced by our report reader rather than by an expert |
| **Dropout** | randomly zeroing values during training to reduce overfitting |
| **Early stopping** | keeping the epoch with the best validation score instead of the last one |
| **Ensemble** | several models whose predictions are averaged |
| **Cross-validation (k-fold)** | splitting the training data into k parts and training k models, each checked on the part it did not see |
| **Development panel** | labelled cases used while building, so their scores are optimistic; not an independent test |
| **DINOv2 / DINOv3** | large image networks pretrained without labels on huge image collections |
| **Open-weight model** | a model whose weights are published, so anyone can run exactly the same one |
| **Effusion** | excess joint fluid |
| **Epoch** | one pass over the training data |
| **F1** | harmonic mean of precision and recall |
| **Fat suppression / fluid-sensitive** | sequences where fat is dark and fluid bright |
| **Feature vector** | a list of numbers summarising an input (512 per slice here) |
| **Field of view (FOV)** | how many millimetres of patient an image covers; knees are usually 140 to 180 mm |
| **Pixel spacing** | millimetres per pixel, from the DICOM `PixelSpacing` tag; v4 resamples every image to 0.71 mm |
| **Hedge** | wording that expresses uncertainty ("possible", "likely") |
| **ImageNet** | 1.2 million labelled photos used to pretrain image networks |
| **Leakage** | evaluation information entering training |
| **LPS** | DICOM patient axes: x to Left, y to Posterior, z to Superior |
| **Macro average** | the unweighted mean over categories |
| **Memmap** | a file used as an array, read piece by piece from disk |
| **Meniscus** | C-shaped fibrocartilage pad between femur and tibia |
| **Negation scope** | the span of text a negator applies to |
| **OA** | osteoarthritis |
| **Osteophyte** | a bone spur at a joint margin, a sign of OA |
| **Overfitting** | memorising training data instead of learning the pattern |
| **Plane embedding** | a learned tag telling the model which plane a slice came from |
| **Report silence** | the report says nothing about a finding the experts saw on the images |
| **pos_weight** | the up-weighting of positives for rare findings in the loss |
| **Precision / Recall** | correctness of positive calls / coverage of true positives |
| **Pretraining / transfer learning** | starting from weights learned on another task |
| **Pseudo-negation** | a phrase containing a negator that asserts the opposite |
| **Target AUC** | the AUC of a label source itself against the expert labels: how well the labels order the studies |
| **ResNet18** | an 18-layer residual CNN with 11.7 million parameters |
| **Series / Study / Instance** | one sequence / one exam / one slice, in DICOM |
| **Sigmoid** | squashes a number to 0..1; one per finding here |
| **Soft target** | a training target between 0 and 1 expressing confidence |
| **Synovitis** | inflammation of the joint lining |
| **T1 / T2 / PD** | MRI weightings that set which tissues are bright |
| **Tibial plateau** | the flat top of the tibia |
| **Trochlea** | the groove at the front of the femur where the patella slides |
| **Weak supervision** | training on approximate labels from a cheaper source |
| **Weight decay** | gently shrinking weights to discourage over-complex solutions |

---

## Appendix A. Kaggle settings at a glance

| Notebook | Accelerator | Internet | Inputs | Runtime |
|---|---|---|---|---|
| labels_from_reports | None (CPU) | Off | competition | ~3 min |
| preprocess_images | None (CPU) | Off | competition | v2: ~34 min full; v6 (224 px): 27 min full (set `LIMIT = None`) |
| preprocess_images_2 (same script, `SLOT_GROUP = "secondary"`) | None (CPU) | Off | competition | 22 min full; writes `cache2_*` |
| labels_llm | GPU T4 x2 | **On** (model download) | competition (+ labels notebook, public label sets to compare; + an earlier labels_llm version to resume) | trial ~10 min; full run about 6.5 h |
| train_image_model | GPU | **On** | competition + labels notebook + preprocess notebook (+ preprocess_images_2 for `SECOND_SERIES`) | 3.6 min per epoch at 160 px, 7.4 at 224; v8 with two series about 15 (an estimate) |
| make_submission | GPU | **Off** | competition + training notebook(s); older models as private datasets | v6: 0.2 min on the public 3 studies; v7 adds about a minute per preparation for the check on the 58 |
| 03_which_knee (diagnostic) | None (CPU) | Off | competition | ~5 min |
| 04_inspect_series (diagnostic) | None (CPU) | Off | competition | about 1 min; `STUDY_INDEX` picks the study |

## Appendix B. Commit history, as a story

| Commit | What happened |
|---|---|
| `5101e13` | repository scaffolded |
| `c8cb770` | made Kaggle-native: no downloads |
| `8403b14`, `5ffceb4` | find the data instead of assuming its path; recon bugs fixed by running it |
| `a67273d` | replaced guesses about the data with measurements (the 58-label discovery) |
| `2fa243f` | first report-label pipeline (the earlier library) |
| `a643ce5`, `a3e606d` | fresh start: pasteable scripts 01 and 02 |
| `4340d0b`, `0f71a94`, `684a47b` | label reader built and improved; misleading metric corrected |
| `71cfd45` | the three chained label cells consolidated into one script |
| `48c14a5` | Greek, context suppression, Synovitis as radiologists write it |
| `5fa4e7c` | labelling hypotheses tested instead of assumed |
| `95b803c` | image pipeline: preprocess, train, submit |
| `d6905a9` | diagnostic to find which knee |
| `154a3f0` | side from the knee's position |
| `5e8662e` | cache size corrected to 8 GB |
| `fc68cad`, `613ddfb` | this guide, then its web version |
| (next) | the living-document rule: CLAUDE.md and the sync test |
