# =============================================================================
# LABELS FROM REPORTS, READ BY A LANGUAGE MODEL  -  one self-contained script
#
# Paste the WHOLE thing into ONE cell and run.
#
# Kaggle settings:  Accelerator GPU T4 x2,  Internet ON (to download the model)
#   + Add Input -> the competition
#   Optional, for comparison:
#   + Add Input -> Your Work -> labels_from_reports   (our rule reader, v8)
#   + Add Input -> Datasets -> any public report-label set (e.g. pilkwang's)
#
#   + Add Input -> Your Work -> labels_llm   (v6's output: the labels we train on now.
#                                              The trial compares against it.)
#
# Runtime: TRIAL (GOLD_ONLY = True) reads only the 58 expert-labelled reports:
# about 20 to 30 minutes including the model download. It prints its own speed,
# so the full run's time is known before you commit GPU hours to it.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# The rule reader (labels_from_reports.py) agrees with the expert labels at
# macro F1 0.650. This asks an openly available language model to read every
# report instead, then measures it against the same 58 expert labels with the
# same yardstick, beside the rule reader and any public label set attached.
#
# For each finding the model records what the REPORT says: present,
# uncertain, absent, or not_mentioned. Keeping "not mentioned" separate from
# "absent" matters: reports are silent on about half the expert-positive
# Synovitis cases, and treating silence as "absent" teaches the model the
# radiologist's reporting habit instead of the finding.
#
# WHY AN OPEN MODEL RUN INSIDE KAGGLE
#
# The host has confirmed that sending report text to a commercial AI service
# is allowed (rule 2.6.b). We run an open model here anyway, for two reasons:
#   free       no API key, no bill
#   repeatable anyone can re-run exactly this model, now or in five years.
#              A commercial model version can be retired; for a journal paper
#              that makes the labels impossible to reproduce.
# Qwen3 is released under Apache 2.0, which satisfies rule 3.6.c.
#
# WHAT v7 CHANGES (v6 made labels_llm.csv, which every model so far trained on)
#   a larger reader  Qwen3-14B instead of Qwen3-8B, stored in 4 bits so it fits
#                    two T4s (16 bits would need about 30 GB, more than both hold).
#   graded answers   "present" is split into present_major (moderate, large,
#                    complete, severe, or no size given) and present_minor (trace,
#                    small, mild, partial, low-grade). Only ORDER matters to AUC, so
#                    a small effusion can now rank below a large one; v6 tied them.
#   a new file name  labels_llm2.csv and labels_llm2_raw.jsonl, so v6's answers are
#                    never mistaken for v7's when both are attached. Each answer
#                    records which reader wrote it, and only matching answers resume.
#   a verdict        the trial compares itself with v6 on the 58 using a PAIRED
#                    bootstrap and applies a rule set BEFORE the first run:
#                    the full run is worth its GPU hours only if v7's macro target
#                    AUC beats v6's by at least MIN_GAIN and the 95% interval of
#                    the gain stays above zero.
#
# WHAT v8 CHANGES: nothing in how reports are read (the same reader, so every
# v7 answer resumes). The default is now the FULL run (GOLD_ONLY = False): the
# graded labels are needed for all 4,407 to train G1, a model meant to make
# different mistakes from T9 (guide 15.7). v7's own rule failed on the ungraded
# score; the full run is made for G1, and G1's rule decides whether it is kept.
# It takes about 13 GPU hours, so TWO sessions: the first stops at
# TIME_BUDGET_MIN and saves; attach that version to the next and it continues.
# =============================================================================

SCRIPT_VERSION = "labels_llm.py  v8  (2026-10-06)"

# =============================================================================
# SETTINGS - the only lines you should normally change
# =============================================================================
GOLD_ONLY = False           # v8: all 4,407 (for G1). True = TRIAL, the 58 expert-labelled only.
MODEL_ID = "Qwen/Qwen3-14B" # v6 used "Qwen/Qwen3-8B" (set LOAD_4BIT = False for it)
LOAD_4BIT = True            # 14B in 16 bits is about 30 GB: too big for two T4s
BATCH = 16                  # reports per step; more is faster until memory runs out
MAX_NEW_TOKENS = 400        # the graded JSON answer needs about 260
GPU_WEIGHT_GIB = 9          # model weights allowed per T4 (of ~14.5): the rest is working memory
TIME_BUDGET_MIN = 480       # stop reading after this long and save. Kaggle cuts runs at 540,
                            # and a run that is cut off may lose its output entirely.
MIN_GAIN = 0.02             # THE RULE (set before the first run): v7 must beat v6's macro
                            # target AUC on the 58 by this much, interval above zero
BOOTSTRAP = 2000            # redraws of the 58 for the paired comparison
OUTPUT = "labels_llm2.csv"
RAW = "labels_llm2_raw.jsonl"
PROMPT_VERSION = "v7-graded"
READER = f"{MODEL_ID} {'4-bit' if LOAD_4BIT else '16-bit'} prompt {PROMPT_VERSION}"

import json
import os

# Lets PyTorch grow memory blocks instead of leaving unusable gaps between
# them; the out-of-memory error in v2 suggested it. Must be set before torch
# touches the GPU, so it sits at the very top. (Two names: old and new torch.)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
WORKING = Path(os.environ.get("KNEE_WORKING", "/kaggle/working"))
ID = "StudyInstanceUID"
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
# Two extra questions, not scored by the competition, asked so we can TEST
# whether the expert labels count meniscal degeneration as a tear.
EXTRA = ["Medial Meniscus degeneration", "Lateral Meniscus degeneration"]
FIELDS = LABELS + EXTRA
STATUSES = ("present_major", "present_minor", "uncertain", "absent", "not_mentioned")

# =============================================================================
# WHAT EACH FINDING MEANS
#
# These definitions ARE the labelling convention, so they carry what we have
# measured about how the expert labels were made (build guide, Chapter 12):
#   - small or trace effusions count (suppressing them was contradicted)
#   - synovitis is not inferred from an effusion alone (also contradicted)
#   - marrow oedema from osteoarthritis or a fracture is not a contusion
#     (that rule raised Contusion precision from 0.45 to 0.59)
# Changing a definition changes the labels: test it against the 58 first.
# =============================================================================
DEFINITIONS = {
    "ACL": "Anterior cruciate ligament injury: complete or partial tear, rupture, "
           "sprain, discontinuity, or a torn ACL graft. An intact or normal ACL is absent.",
    "MCL": "Medial collateral ligament injury of any grade: sprain, partial or complete "
           "tear, or thickening with surrounding (periligamentous) oedema from injury.",
    "Medial Meniscus": "Tear of the medial (internal) meniscus of any type: horizontal, "
                       "radial, complex, flap, bucket-handle, root, or signal reaching the "
                       "articular surface. Degeneration WITHOUT a described tear is NOT this; "
                       "record it under 'Medial Meniscus degeneration'.",
    "Lateral Meniscus": "Tear of the lateral (external) meniscus of any type, as for the "
                        "medial meniscus. Degeneration WITHOUT a described tear is NOT this; "
                        "record it under 'Lateral Meniscus degeneration'.",
    "Medial OA": "Osteoarthritis or cartilage degeneration of the medial tibiofemoral "
                 "compartment (medial femoral condyle, medial tibial plateau): chondral "
                 "thinning, fissuring, defect or loss, chondromalacia or chondropathy of any "
                 "grade, osteophytes, joint-space narrowing, subchondral sclerosis or cysts.",
    "Lateral OA": "The same for the lateral tibiofemoral compartment (lateral femoral "
                  "condyle, lateral tibial plateau).",
    "PF OA": "The same for the patellofemoral compartment (patellar facets, trochlea). "
             "Chondromalacia patellae counts. 'Tricompartmental' osteoarthritis means all "
             "three OA findings are present.",
    "Effusion": "Joint effusion or increased joint fluid, INCLUDING small, mild, minimal or "
                "trace amounts. Only 'no effusion' or an explicitly physiological/normal "
                "amount of fluid is absent.",
    "Synovitis": "Synovitis or synovial thickening/proliferation/inflammation, including "
                 "Hoffa's fat pad oedema or inflammation (Hoffitis) and effusion-synovitis. "
                 "Do NOT infer synovitis from an effusion alone.",
    "Baker's": "Popliteal (Baker's) cyst of any size, including a ruptured one.",
    "Contusion": "Bone contusion or bone bruise: traumatic bone marrow oedema. Marrow "
                 "oedema the report attributes to osteoarthritis, a fracture or an "
                 "insufficiency fracture is NOT a contusion.",
    "Fracture": "Any fracture: acute, stress, insufficiency or subchondral insufficiency "
                "fracture, avulsion (e.g. Segond), osteochondral fracture, or fracture line.",
    "Medial Meniscus degeneration": "Degeneration, mucoid or intrasubstance signal (grade 1 "
                                    "or 2) of the medial meniscus WITHOUT a described tear.",
    "Lateral Meniscus degeneration": "The same for the lateral meniscus.",
}

SYSTEM_PROMPT = (
    "You are an experienced musculoskeletal radiologist. You will read one knee MRI "
    "report, in any language, and record for each finding what the REPORT states.\n\n"
    "For each finding answer exactly one of:\n"
    "  present_major  the report states it and describes it as moderate, large, severe, "
    "complete, full-thickness or high-grade, or gives no size or grade at all\n"
    "  present_minor  the report states it but describes it as trace, minimal, small, mild, "
    "partial, early, low-grade or grade 1 to 2\n"
    "  uncertain      the report hedges: possible, suspected, probable, cannot be excluded\n"
    "  absent         the report says it is not there, or that the structure is normal or intact\n"
    "  not_mentioned  the report says nothing about it\n\n"
    "Read only what the radiologist found. The clinical question, indication or history "
    "is not a finding: a request such as 'meniscal tear?' says nothing about the result.\n\n"
    "Findings:\n"
    + "\n".join(f"- {name}: {text}" for name, text in DEFINITIONS.items())
    + "\n\nReply with JSON only, no other text, with exactly these keys:\n"
    + json.dumps({"language": "<report language>", **{f: "<status>" for f in FIELDS}})
)


def build_messages(report):
    text = str(report if isinstance(report, str) else "")[:6000]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Report:\n<<<\n{text}\n>>>"}]


# =============================================================================
# READING THE ANSWER
#
# Models do not always reply with clean JSON: they wrap it in ``` fences, add
# a thinking block, or say "Not mentioned" instead of "not_mentioned". The
# parser accepts those and nothing looser. A reply it cannot read is recorded
# as a failure, never guessed at.
# =============================================================================
_SYNONYMS = {
    "present": "present", "yes": "present", "positive": "present", "true": "present",
    "uncertain": "uncertain", "possible": "uncertain", "equivocal": "uncertain",
    "suspected": "uncertain", "probable": "uncertain",
    "absent": "absent", "no": "absent", "negative": "absent", "false": "absent",
    "normal": "absent",
    "present major": "present", "major": "present", "present minor": "present", "minor": "present",
    "not_mentioned": "not_mentioned", "not mentioned": "not_mentioned",
    "notmentioned": "not_mentioned", "unknown": "not_mentioned", "none": "not_mentioned",
    "n/a": "not_mentioned",
}


def _key(value):
    key = re.sub(r"[-_()]", " ", str(value).strip().lower())
    return re.sub(r"\s+", " ", key).strip(" .")


def _status(value):
    key = _key(value)
    return _SYNONYMS.get(key) or _SYNONYMS.get(key.replace(" ", "_"))


def _grade(value):
    """'major', 'minor', or '' (not present, or present with no grade given)."""
    return {"present major": "major", "major": "major",
            "present minor": "minor", "minor": "minor"}.get(_key(value), "")


def parse_output(text):
    """Model reply -> {field: status} plus 'language', or None if unreadable."""
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    blocks = re.findall(r"\{.*\}", text, flags=re.S)
    if not blocks:
        return None
    try:
        raw = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    lookup = {str(k).strip().lower().replace("'", "").replace("’", ""): v for k, v in raw.items()}
    out, grade, found = {}, {}, 0
    for field in FIELDS:
        value = lookup.get(field.lower().replace("'", ""))
        status = _status(value) if value is not None else None
        found += status is not None
        out[field] = status or "not_mentioned"
        grade[field] = _grade(value) if status == "present" else ""
    if found < len(LABELS) // 2:     # mostly missing: the reply is not an answer
        return None
    out["grade"] = grade
    out["language"] = str(raw.get("language", "")).strip()[:30]
    return out


# How each status becomes a training label, in the SAME format the rule reader
# writes, so train_image_model.py can use either file unchanged.
BASIS = {"present": "asserted", "uncertain": "hedged",
         "absent": "denied", "not_mentioned": "absent"}


def to_row(study_id, parsed):
    row = {ID: study_id}
    for field in FIELDS:
        if parsed is None:
            row[field], row[f"{field}__basis"], row[f"{field}__grade"] = np.nan, "no_text", ""
            continue
        status = parsed[field]
        row[field] = 1 if status in ("present", "uncertain") else 0
        row[f"{field}__basis"] = BASIS[status]
        # The grade rides in its own column; the basis stays in the format training
        # already understands, so nothing downstream reads grades until told to.
        row[f"{field}__grade"] = (parsed.get("grade") or {}).get(field, "")
    row["llm_language"] = parsed.get("language", "") if parsed else ""
    row["llm_status"] = "ok" if parsed else "failed"
    row["llm_reader"] = READER
    return row


# =============================================================================
# SCORING AGAINST THE 58
#
# Two numbers per finding, because they answer different questions:
#   F1          as a yes/no label, how right is it? (comparable with the rule reader)
#   target AUC  does the label ORDER the studies correctly? Statuses become
#               scores (present 1, uncertain 0.6, silent 0.25, absent 0), and AUC
#               is computed exactly like the competition metric. This is the
#               "report target AUC" the leading teams quote.
# Plus SILENCE: of the studies the experts called positive, how many reports
# say nothing at all? No reader can recover those from text.
# =============================================================================
BASIS_SCORE = {"asserted": 1.0, "hedged": 0.6, "implied_by_effusion": 0.6,
               "mentioned_only": 0.3, "absent": 0.25, "no_text": 0.25,
               "suppressed": 0.1, "denied": 0.0}
# v7's graded score, fixed before the first run: major above minor above hedged.
# An asserted finding with no grade recorded sits between the two.
GRADE_SCORE = {"major": 1.0, "minor": 0.8, "": 0.9}


def graded_scores(frame, finding):
    """Like BASIS_SCORE, but an asserted finding scores by its grade."""
    score = frame[f"{finding}__basis"].map(BASIS_SCORE).astype(float)
    grade_column = f"{finding}__grade"
    if grade_column in frame:
        asserted = frame[f"{finding}__basis"] == "asserted"
        grades = frame[grade_column].fillna("").astype(str).map(GRADE_SCORE).fillna(0.9)
        score = score.where(~asserted, grades)
    return score


def auc(truth, score):
    truth, score = np.asarray(truth, float), np.asarray(score, float)
    keep = ~(np.isnan(truth) | np.isnan(score))
    truth, score = truth[keep], score[keep]
    pos, neg = score[truth == 1], score[truth == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # Probability a random positive outranks a random negative; ties count half.
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def f1(truth, predicted):
    truth, predicted = np.asarray(truth, float), np.asarray(predicted, float)
    keep = ~(np.isnan(truth) | np.isnan(predicted))
    t, p = truth[keep] == 1, predicted[keep] == 1
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    return (2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def macro(truth, scores, rows=None):
    """Mean target AUC over findings; truth and scores are (studies, findings) arrays."""
    values = []
    for j in range(truth.shape[1]):
        t, s = truth[:, j], scores[:, j]
        if rows is not None:
            t, s = t[rows], s[rows]
        values.append(auc(t, s))
    values = np.array(values, float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def paired_gain(truth, new, old, n_boot=2000, seed=0):
    """new minus old macro AUC on the same studies, with a paired bootstrap 95% interval.

    Paired: both are scored on the SAME redrawn studies each time, which cancels
    most of the noise the 58 add to each score on its own.
    """
    rng = np.random.default_rng(seed)
    gain = macro(truth, new) - macro(truth, old)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(truth), len(truth))
        draws.append(macro(truth, new, rows) - macro(truth, old, rows))
    # A redraw with no scoreable finding (one class only) has no answer: drop it
    # rather than count it as a loss.
    draws = np.array(draws)
    draws = draws[np.isfinite(draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return gain, float(low), float(high), float(np.mean(draws > 0))


def verdict(gain, low, min_gain=0.02):
    """THE RULE: a gain at least min_gain AND an interval whose low end is above zero."""
    return "PASS" if gain >= min_gain and low > 0 else "FAIL"


def source_scores(frame, finding):
    """Scores for one finding from any label file: basis column if present, else the value."""
    basis = f"{finding}__basis"
    if finding not in frame and basis not in frame:
        return pd.Series(np.nan, index=frame.index)
    if basis in frame:
        return frame[basis].map(BASIS_SCORE).astype(float)
    return pd.to_numeric(frame[finding], errors="coerce")


def find_files(names, root=None, max_depth=6):
    """Every file under the inputs whose name matches, never inside the DICOM folders."""
    hits, level = [], [Path(root or INPUT_ROOT)]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            hits += [Path(e.path) for e in entries if e.is_file() and names(e.name)]
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    return hits


def label_sources(exclude):
    """Other label files attached as inputs: any CSV with the study id and most labels."""
    found = {}
    for path in find_files(lambda n: n.lower().endswith(".csv")):
        # Submissions have the same columns as labels but hold TEST studies, so
        # they can never be scored against the 58 (v3 listed one, all "nan").
        if path.name in exclude or path.name in ("train.csv", "test.csv", "sample_submission.csv",
                                                  "submission.csv", "train_series.csv",
                                                  "test_series.csv"):
            continue
        try:
            head = pd.read_csv(path, nrows=0)
        except Exception:
            continue
        if ID in head.columns and sum(f in head.columns for f in LABELS) >= 8:
            found[f"{path.parent.name}/{path.name}"] = pd.read_csv(path, dtype={ID: str})
    return found


# =============================================================================
# THE LABELLING LOOP
#
# Every answer is appended to RAW (labels_llm2_raw.jsonl) as it arrives, so a run that hits
# Kaggle's 9-hour limit loses nothing: attach that run's output to the next
# run and it continues where the last one stopped.
# =============================================================================
def load_done(raw=None, reader=None, report=print):
    """Answers saved by earlier runs of THIS reader (same model, precision and prompt).

    v7 writes to a new file name, and every answer carries the reader that wrote
    it: attaching v6's output for comparison must never make v7 skip reports
    because v6 already read them, with v6's answers.
    """
    raw, reader = raw or RAW, reader or READER
    done = {}
    for path in find_files(lambda n: n == raw) + [WORKING / raw]:
        if path.exists():
            mine = other = 0
            for line in path.read_text().splitlines():
                record = json.loads(line)
                if record.get("reader") == reader:
                    done[record[ID]] = record
                    mine += 1
                else:
                    other += 1
            # Named on the first lines of the output, so a wrongly attached version
            # is visible at once (v6 once resumed from the wrong one: mistake 30).
            report(f"  resuming from {path}: {mine} answers by this reader"
                   + (f", {other} by another reader ignored" if other else ""))
    return done


def label_frame(frame, generate, done, log_path, batch=8, progress=print, deadline=None):
    """Ask `generate` (list of message lists -> list of reply strings) about every report.

    Stops before starting a batch once `deadline` (a time.time() value) has
    passed, so the run ends cleanly and its output is saved; the next run,
    with this one's output attached, continues where it stopped.
    """
    todo = frame[~frame[ID].isin(done)]
    # Similar lengths together: less padding, faster batches.
    todo = todo.assign(_len=todo["Report"].fillna("").str.len()).sort_values("_len")
    started = time.time()
    last_time, last_done = started, 0
    with open(log_path, "a") as log:
        for start in range(0, len(todo), batch):
            if deadline is not None and time.time() > deadline:
                progress(f"  time budget reached after {start} of {len(todo)} reports: stopping to save")
                break
            chunk = todo.iloc[start:start + batch]
            replies = generate([build_messages(r) for r in chunk["Report"]])
            for study_id, reply in zip(chunk[ID], replies):
                record = {ID: study_id, "reply": reply, "parsed": parse_output(reply),
                          "reader": READER}
                done[study_id] = record
                log.write(json.dumps(record) + "\n")
            log.flush()
            finished = min(start + batch, len(todo))
            if finished in (batch, 3 * batch) or finished % 200 < batch or finished == len(todo):
                now = time.time()
                rate = (now - started) / finished
                # Reports are sorted shortest first, so the recent speed predicts the
                # rest better than the whole-run average (v6 said "77 min to go" at
                # report 3,408 when the recent speed implied about 2 hours).
                recent = (now - last_time) / (finished - last_done)
                last_time, last_done = now, finished
                progress(f"  {finished}/{len(todo)} reports   {rate:.1f} s each ({recent:.1f} recently)   "
                         f"about {recent * (len(todo) - finished) / 60:.0f} min to go")
    return done


UNREADABLE = ""   # a reply that parse_output rejects: recorded as a failure


def split_on_oom(run, items, is_oom, on_split=print, cleanup=lambda: None, shrink=lambda size: None):
    """run(items) -> list of results; halve the batch and retry when memory runs out.

    Reports are sorted shortest first, so batches get longer as the run goes
    on, and memory use grows with batch size x length. v2 crashed on its
    second batch this way. A fixed batch size cannot suit both ends, so the
    batch shrinks only for the reports that need it.

    v5 retried INSIDE the `except` block. While an exception is being
    handled, Python keeps the failed attempt's whole call stack alive,
    including its gigabytes of GPU tensors, so every retry started with less
    memory than the last (797, 317, 157, 77, then 15 MB free) until not even
    one report fitted. The retry now happens after the handler has exited and
    `cleanup` has returned the memory.
    """
    failed = False
    try:
        return run(items)
    except Exception as error:
        if not is_oom(error):
            raise
        failed = True
    # Outside the handler: the failed attempt is unreachable now, so this frees it.
    cleanup()
    if len(items) == 1:
        # One report still too long even with memory freed: record it as
        # unreadable and keep going, rather than lose a multi-hour run.
        on_split("  one report does not fit in GPU memory even alone; recorded as unreadable")
        return [UNREADABLE]
    half = len(items) // 2
    on_split(f"  out of GPU memory on {len(items)} reports; retrying as {half} + {len(items) - half}")
    shrink(half)
    return (split_on_oom(run, items[:half], is_oom, on_split, cleanup, shrink)
            + split_on_oom(run, items[half:], is_oom, on_split, cleanup, shrink))


def capped_groups(items, cap):
    """items in groups of at most `cap` (None: one group)."""
    cap = cap or len(items) or 1
    return [items[i:i + cap] for i in range(0, len(items), cap)]


def local_model_dirs(model_id):
    """Attached copies of THIS model only: a Qwen3-8B copy must not stand in for Qwen3-14B."""
    wanted = model_id.split("/")[-1].lower()
    return [p.parent for p in find_files(lambda n: n == "config.json")
            if any(part.lower() == wanted for part in p.parent.parts)]


def load_model(model_id):
    """Local copy if one is attached as an input, otherwise download (Internet ON)."""
    import torch

    # A model that does not fit on the GPUs is quietly split onto the CPU,
    # where it runs hundreds of times slower and nothing says so. v1 did
    # exactly that: 1,448 seconds per report, about 20 hours for 58. So the
    # hardware is checked first and the placement is checked after loading.
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"GPUs: {len(gpus)} {gpus}")
    if not gpus:
        raise RuntimeError("No GPU. Settings -> Accelerator -> GPU T4 x2. "
                           "On the CPU this model needs about 20 hours for 58 reports.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = local_model_dirs(model_id)
    source = str(local[0]) if local else model_id
    print(f"model: {source}   reader: {READER}")
    if not local:
        import shutil
        free = shutil.disk_usage(Path.home()).free / 1e9
        print(f"  downloading; free disk for the download cache: {free:.0f} GB"
              + ("   <- the 14B download is about 30 GB" if free < 35 else ""))
    extra = {}
    if LOAD_4BIT:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            import subprocess
            import sys
            print("  installing bitsandbytes (4-bit weights; needs Internet ON)")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
        from transformers import BitsAndBytesConfig
        # nf4: 4-bit numbers spaced for weights that are roughly bell-shaped;
        # the arithmetic still happens in 16 bits.
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.padding_side = "left"          # generation needs padding on the left
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float16, device_map="auto",   # T4s: fp16, spread over both GPUs
        # Cap the weights on each GPU so every GPU keeps room for working
        # memory. In v2 the second GPU held 23 of 40 layers and ran out.
        max_memory={i: f"{GPU_WEIGHT_GIB}GiB" for i in range(len(gpus))}, **extra)
    model.eval()
    placement = {}
    for device in getattr(model, "hf_device_map", {}).values():
        placement[str(device)] = placement.get(str(device), 0) + 1
    print(f"model placement (layers per device): {placement}")
    if "cpu" in placement or "disk" in placement:
        raise RuntimeError(
            "Part of the model did not fit on the GPU and was put on the CPU or disk, "
            "which is hundreds of times slower. Use Accelerator 'GPU T4 x2' (two GPUs, "
            "about 30 GB together); a single T4 or a P100 has about 15 GB and this model "
            "needs 16.4 GB. Or set MODEL_ID to a smaller model.")

    @torch.no_grad()
    def generate_once(message_lists):
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
                 for m in message_lists]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=tokenizer.pad_token_id)
        new = output[:, inputs["input_ids"].shape[1]:]
        return tokenizer.batch_decode(new, skip_special_tokens=True)

    def is_oom(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)

    def cleanup():
        import gc
        gc.collect()                 # drop the failed attempt's tensors...
        torch.cuda.empty_cache()     # ...and hand their memory back to the GPU

    # Once a group has overflowed, later groups start at the size that fitted:
    # reports only get longer (sorted shortest first), so trying the full size
    # again just fails again. v6 spent the last 1,200 reports failing at 16 first.
    cap = {"size": None}

    def shrink(size):
        cap["size"] = min(size, cap["size"] or size)

    def generate(message_lists):
        replies = []
        for group in capped_groups(list(message_lists), cap["size"]):
            replies += split_on_oom(generate_once, group, is_oom, cleanup=cleanup, shrink=shrink)
        torch.cuda.empty_cache()     # start every batch from a tidy GPU
        return replies

    return generate


# =============================================================================
# RUN
# =============================================================================
print(SCRIPT_VERSION)
comp_hits = find_files(lambda n: n == "train_series.csv", max_depth=4)
if not comp_hits:
    raise FileNotFoundError("Competition data not attached. + Add Input -> the competition.")
COMP = comp_hits[0].parent
train = pd.read_csv(COMP / "train.csv", dtype={ID: str})
gold = train[train[LABELS].notna().any(axis=1)]
frame = gold if GOLD_ONLY else train
print(f"{len(frame)} reports to read" + ("   (TRIAL: the 58 expert-labelled only)" if GOLD_ONLY else ""))

RUN_STARTED = time.time()
print(f"reader: {READER}")
done = load_done()
if done:
    print(f"  {sum(i in done for i in frame[ID])} already read by this reader in an earlier run; continuing")
    # Carry earlier answers into THIS run's output, so each saved version holds
    # everything so far and only the latest ever needs attaching.
    with open(WORKING / RAW, "w") as log:
        for record in done.values():
            log.write(json.dumps(record) + "\n")
before = sum(i in done for i in frame[ID])
READ_STARTED = time.time()
if not frame[ID].isin(done).all():
    generate = load_model(MODEL_ID)
    READ_STARTED = time.time()
    done = label_frame(frame, generate, done, WORKING / RAW, batch=BATCH,
                       deadline=RUN_STARTED + TIME_BUDGET_MIN * 60)
read_now = sum(i in done for i in frame[ID]) - before
if read_now:
    per_report = (time.time() - READ_STARTED) / read_now
    print(f"\nspeed: {per_report:.1f} s per report; all 4,407 would take about "
          f"{per_report * 4407 / 3600:.1f} h" + ("  (more than one session: it resumes)"
                                                 if per_report * 4407 / 60 > TIME_BUDGET_MIN else ""))

complete = bool(frame[ID].isin(done).all())
labels = pd.DataFrame([to_row(i, done[i]["parsed"]) for i in frame[ID] if i in done])
labels.to_csv(WORKING / OUTPUT, index=False)
failed = int((labels["llm_status"] == "failed").sum())
print(f"\nsaved {OUTPUT}: {len(labels)} studies, {failed} unreadable replies"
      + (f"   <- look at {RAW}" if failed else ""))
print("languages:", {k: int(v) for k, v in labels["llm_language"].str.lower().value_counts().head(10).items()})
if not complete:
    print(f"""
  INCOMPLETE: {len(labels)} of {len(frame)} reports read before the time budget.
  Do NOT train on this file yet. To continue: new version of this notebook,
  + Add Input -> Your Work -> THIS version, Save & Run All. It picks up here.""")

# =============================================================================
# SCORE against the 58, beside every other label source attached
# =============================================================================
scored = gold[[ID] + LABELS].merge(labels, on=ID, suffixes=("_true", ""))
if len(scored):
    others = label_sources(exclude={OUTPUT})
    others = {name: gold[[ID] + LABELS].merge(frame_, on=ID, suffixes=("_true", ""))
              for name, frame_ in others.items()}
    print("\n" + "=" * 96)
    print(f"  LABEL QUALITY ON THE {len(scored)} EXPERT-LABELLED STUDIES")
    print("=" * 96)
    names = list(others)
    tags = [chr(ord("A") + k) for k in range(len(names))]
    for tag, name in zip(tags, names):
        kind = ("  (our rule reader)" if name.endswith("labels_from_reports.csv")
                else "  (v6: the labels we train on now)" if name.endswith("/labels_llm.csv") else "")
        print(f"  source {tag}: {name}{kind}")
    print(f"  {'finding':17} {'pos':>4} {'silent':>7} {'LLM F1':>7} {'LLM AUC':>8} {'graded':>7}"
          + "".join(f" {tag + ' AUC':>8}" for tag in tags))
    rows = []
    for finding in LABELS:
        truth = scored[f"{finding}_true"]
        status_score = scored[f"{finding}__basis"].map(BASIS_SCORE)
        silent = int(((truth == 1) & (scored[f"{finding}__basis"] == "absent")).sum())
        row = {"finding": finding, "pos": int((truth == 1).sum()), "silent": silent,
               "f1": f1(truth, scored[finding]), "auc": auc(truth, status_score),
               "graded": auc(truth, graded_scores(scored, finding))}
        for name in names:
            other = others[name]
            row[name] = auc(other[f"{finding}_true"], source_scores(other, finding))
        rows.append(row)
        print(f"  {finding:17} {row['pos']:>4} {silent:>4}/{row['pos']:<2} {row['f1']:>7.2f} "
              f"{row['auc']:>8.3f} {row['graded']:>7.3f}" + "".join(f" {row[n]:>8.3f}" for n in names))
    table = pd.DataFrame(rows)
    print("  " + "-" * 94)
    print(f"  {'MACRO':17} {'':>4} {int(table.silent.sum()):>3}/{int(table.pos.sum()):<3} "
          f"{table.f1.mean():>7.3f} {table.auc.mean():>8.3f} {table.graded.mean():>7.3f}"
          + "".join(f" {table[n].mean():>8.3f}" for n in names))
    print("""
  silent     expert-positive studies whose report says nothing: no text reader can find them
  LLM F1     as a yes/no label (present or uncertain = yes). The rule reader scored 0.650
  AUC        target AUC: does the label ORDER studies correctly? Same measure for every source
  graded     the same, with present_major ranked above present_minor (v7's new information)
""")

    # THE RULE: is this reader worth a full run? Paired against v6, on the same studies.
    v6 = [name for name in names if name.endswith("/labels_llm.csv")]
    if v6:
        new = scored.set_index(ID)
        old = others[v6[0]].set_index(ID).reindex(new.index)
        truth = np.column_stack([new[f"{f}_true"].to_numpy(float) for f in LABELS])
        old_s = np.column_stack([source_scores(old, f).to_numpy(float) for f in LABELS])
        new_s = np.column_stack([new[f"{f}__basis"].map(BASIS_SCORE).to_numpy(float) for f in LABELS])
        new_g = np.column_stack([graded_scores(new, f).to_numpy(float) for f in LABELS])
        print(f"  PAIRED COMPARISON WITH v6 ({v6[0]}), {BOOTSTRAP} redraws of the {len(new)} studies")
        gain, low, high, wins = paired_gain(truth, new_s, old_s, BOOTSTRAP)
        print(f"    this reader minus v6:            {gain:+.4f}   95% interval [{low:+.4f}, {high:+.4f}]"
              f"   ahead in {wins:.0%} of redraws")
        g_gain, g_low, g_high, _ = paired_gain(truth, new_g, old_s, BOOTSTRAP)
        print(f"    graded, minus v6 (information):  {g_gain:+.4f}   95% interval [{g_low:+.4f}, {g_high:+.4f}]")
        print(f"\n  VERDICT: {verdict(gain, low, MIN_GAIN)}")
        print(f"    rule, set before the first run: a full run only if this reader beats v6 by at least"
              f" {MIN_GAIN}\n    (it is {gain:+.4f}) and the interval's low end is above zero (it is {low:+.4f})."
              "\n    It judges the ungraded score, the one training would use.\n")
    else:
        print("  No v6 labels attached (+ Add Input -> Your Work -> labels_llm): no verdict.\n")

    # Does the expert label count meniscal DEGENERATION as a tear?
    print("  HYPOTHESIS: meniscal degeneration counts as positive")
    for side in ("Medial", "Lateral"):
        finding, extra = f"{side} Meniscus", f"{side} Meniscus degeneration"
        truth = scored[f"{finding}_true"]
        tear = scored[finding].fillna(0)
        either = ((tear == 1) | (scored[extra].fillna(0) == 1)).astype(float)
        base_auc = auc(truth, scored[f"{finding}__basis"].map(BASIS_SCORE))
        both_auc = auc(truth, np.maximum(scored[f"{finding}__basis"].map(BASIS_SCORE),
                                         scored[f"{extra}__basis"].map(BASIS_SCORE) * 0.9))
        print(f"    {finding:17} tear only: F1 {f1(truth, tear):.2f} AUC {base_auc:.3f}   "
              f"tear or degeneration: F1 {f1(truth, either):.2f} AUC {both_auc:.3f}")

if GOLD_ONLY:
    print("""
Next:
  Paste back the whole output. Do NOT start the full run until the verdict has
  been recorded: a FAIL means the 4,407 are not re-read at all.
""")
elif not complete:
    print("""
Next:
  Paste back the whole output, then continue: new version of this notebook,
  + Add Input -> Your Work -> THIS version, Save & Run All.
""")
else:
    print("""
Next:
  All 4,407 read. Paste back the whole output, then train G1 with train_windows
  (LABELS_FILE = "labels_llm2.csv", GRADED = True), attaching THIS version.
""")
