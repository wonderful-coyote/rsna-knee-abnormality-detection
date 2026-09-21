# =============================================================================
# 04 - FIX THE LABELS
#
# This is a SECOND CELL. Paste it BELOW script 03 in the SAME notebook and run
# it. It reuses everything 03 defined. If you restart the kernel, run 03 first.
#
# Working from your 03 results: macro F1 0.570, TP 108, FP 45, FN 132.
#
# Misses outnumber inventions 3 to 1, so RECALL is the problem, and the misses
# are not spread evenly:
#
#   PF OA       19 FN   recall 0.10
#   Medial OA   15 FN   recall 0.00     <- found nothing at all
#   Lateral OA  11 FN   recall 0.00     <- found nothing at all
#   --------------------------------
#   the three OA findings = 45 of 132 misses, 34% of everything we got wrong
#
# So OA is where the work is. Everything else is a rounding error by comparison.
# That is the habit: fix the biggest measured error, not the most interesting one.
#
# Three changes, each with a reason you can check.
# =============================================================================

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# CHANGE 1 - the English word "not"
#
# From your worked examples:  "Medial meniscus is not torn."  -> we said TORN.
#
# My negation list had "no", "without", "absent", "no evidence of"... and not
# "not". English is 38% of this corpus, so one missing three-letter word was
# flipping findings across more than a third of the data.
#
# This is the whole reason we measure. Nothing crashed. Nothing looked wrong.
# -----------------------------------------------------------------------------
PREPOSITIVE = PREPOSITIVE + [
    "not", "is not", "are not", "was not", "were not", "no definite evidence",
    "rather than", "instead of", "no acute", "no gross", "no focal",
    "there is no", "there are no", "nil", "denies",
]
PRE_RE = _boundary_re(PREPOSITIVE)

# Also: "intact", "preserved", "normal" already worked, but these did not.
NORMALITY = NORMALITY + [
    "not torn", "no tear", "unruptured", "in continuity", "continuous",
    "maintained", "well maintained", "homogeneous", "homogenes",
    "regelrechte artikulationsverhaltnisse", "dentro de limites normales",
    "sin alteraciones", "sin particularidades", "normal sinyal",
]
NORMAL_RE = _boundary_re(NORMALITY)


# -----------------------------------------------------------------------------
# CHANGE 2 - osteoarthritis, rebuilt
#
# THE MISTAKE: I looked for whole phrases like "medial compartment
# osteoarthritis". Radiologists almost never write that. They describe the
# DAMAGE and the PLACE separately:
#
#   "Chondral ulcer of the medial femoral condyle"
#   "Focal osteochondral defect at lateral patellar facet"
#   "Fina ulcera condral ... del condilo femoral medial"
#
# So OA has exactly the same shape as a meniscal tear: a structure plus a
# lesion, in the same sentence. That is how it should have been written.
#
# How wrong was it? Medial OA was found in 0.7% of studies; the truth says
# 26%. Lateral OA: 0.1% found against 19% true - 200x under-detected.
# -----------------------------------------------------------------------------

# The damage half. Cartilage wear, bone spurs, joint space loss, sclerosis.
CARTILAGE = [
    # English
    "chondral defect", "chondral loss", "chondral thinning", "chondral ulcer",
    "chondral fissuring", "chondral irregularity", "osteochondral defect",
    "cartilage loss", "cartilage thinning", "cartilage defect", "cartilage wear",
    "chondromalacia", "chondropathy", "osteophyte", "osteophytes", "spurring",
    "joint space narrowing", "subchondral sclerosis", "subchondral cyst",
    "degenerative change", "degenerative changes", "osteoarthritis", "arthrosis",
    "full thickness cartilage", "partial thickness cartilage",
    # Spanish
    "ulcera condral", "ulceras condrales", "condropatia", "defecto condral",
    "perdida condral", "adelgazamiento condral", "fisuracion condral",
    "osteofito", "osteofitos", "pinzamiento", "esclerosis subcondral",
    "cambios degenerativos", "artrosis", "gonartrosis", "quiste subcondral",
    # Turkish
    "kondral", "kondropati", "kondromalazi", "osteofit", "dejeneratif",
    "artroz", "kikirdak kaybi", "kikirdak incelmesi", "eklem araligi daralmasi",
    "subkondral skleroz", "subkondral kist",
    # German
    "chondropathie", "knorpeldefekt", "knorpelverlust", "knorpelschaden",
    "osteophyt", "osteophyten", "gelenkspaltverschmalerung", "arthrose",
    "subchondrale sklerose", "degenerativ", "chondromalazie", "knorpelglatze",
    # Dutch
    "kraakbeendefect", "kraakbeenverlies", "chondropathie", "osteofyt",
    "gewrichtsspleetversmalling", "artrose", "degeneratief",
    # French / Italian
    "chondropathie", "osteophyte", "arthrose", "pincement",
    "condropatia", "osteofita", "artrosi",
]

MEDIAL_SITE = [
    "medial femoral condyle", "medial tibial plateau", "medial compartment",
    "medial femorotibial", "medial joint", "medial knee compartment",
    "condilo femoral medial", "condilo femoral interno", "meseta tibial medial",
    "compartimento medial", "compartimento femorotibial medial", "femorotibial interno",
    "medial femoral kondil", "medial tibial plato", "medial kompartman",
    "mediale femurkondyle", "medialen femurkondylus", "mediales kompartiment",
    "medialen tibiaplateau", "mediale femurcondyl", "mediaal compartiment",
    "condyle femoral interne", "compartiment interne",
]

LATERAL_SITE = [
    "lateral femoral condyle", "lateral tibial plateau", "lateral compartment",
    "lateral femorotibial", "lateral joint", "lateral knee compartment",
    "condilo femoral lateral", "condilo femoral externo", "meseta tibial lateral",
    "compartimento lateral", "compartimento femorotibial lateral", "femorotibial externo",
    "lateral femoral kondil", "lateral tibial plato", "lateral kompartman",
    "laterale femurkondyle", "lateralen femurkondylus", "laterales kompartiment",
    "laterale femurcondyl", "lateraal compartiment",
    "condyle femoral externe", "compartiment externe",
]

PATELLAR_SITE = [
    "patella", "patellar", "patellar facet", "medial patellar facet",
    "lateral patellar facet", "retropatellar", "patellofemoral", "trochlea",
    "trochlear groove", "femoral trochlea", "kneecap",
    "rotula", "rotuliano", "rotuliana", "femoropatelar", "troclea",
    "patellofemoral eklem", "patellar faset", "troklea",
    "retropatellar", "femoropatellar", "patellarukseite",
    "patellofemoraal", "retropatellair",
]

VOCAB["Medial OA"]["anatomy"] = MEDIAL_SITE
VOCAB["Medial OA"]["pathology"] = CARTILAGE
VOCAB["Lateral OA"]["anatomy"] = LATERAL_SITE
VOCAB["Lateral OA"]["pathology"] = CARTILAGE
VOCAB["PF OA"]["anatomy"] = PATELLAR_SITE
VOCAB["PF OA"]["pathology"] = CARTILAGE


# -----------------------------------------------------------------------------
# CHANGE 3 - meniscal tears that never use the word "tear"
#
# One of your examples predicted "mentioned_only" for a meniscus the truth says
# was torn: the structure was named, no damage word found. That is because the
# standard MRI description of a meniscal tear avoids the word entirely:
#
#   "signal extending to the articular surface"
#   "senal que contacta con la superficie articular"
#   "grade 3 signal"
#
# Signal reaching the joint surface IS the radiological definition of a tear.
# -----------------------------------------------------------------------------
SURFACE_SIGNAL = [
    "extending to the articular surface", "extends to the articular surface",
    "reaching the articular surface", "reaches the articular surface",
    "contacting the articular surface", "contacts the articular surface",
    "communicating with the articular surface", "surfacing signal",
    "grade 3 signal", "grade iii signal", "grade 3 intrasubstance",
    "maceration", "macerated", "bucket handle", "bucket-handle",
    "radial tear", "horizontal tear", "oblique tear", "complex tear",
    "root tear", "parrot beak", "flap tear",
    "contacta con la superficie articular", "alcanza la superficie articular",
    "que contacta con la superficie", "senal grado 3",
    "eklem yuzeyine uzanan", "eklem yuzeyine ulasan", "grade 3 sinyal",
    "bis zur gelenkflache", "zur gelenkflache reichend", "gelenkflachenkontakt",
    "tot aan het gewrichtsvlak", "uitbreiding naar het gewrichtsvlak",
]

for meniscus in ("Medial Meniscus", "Lateral Meniscus"):
    VOCAB[meniscus]["pathology"] = VOCAB[meniscus]["pathology"] + SURFACE_SIGNAL


# -----------------------------------------------------------------------------
# CHANGE 4 - Turkish glues its grammar onto the end of nouns
#
# Caught by the evidence dump below, on its first run. Turkish writes
#
#   "medial femoral KONDILDE kondral kayip"   = chondral loss IN THE condyle
#
# "kondil" (condyle) becomes "kondilde", "kondilin", "kondile" depending on
# grammatical role. My patterns demand a word boundary on BOTH sides, so
# "medial femoral kondil" never matched "medial femoral kondilde" - and Turkish
# is 12% of this corpus.
#
# The fix allows a few trailing letters, but ONLY on terms of six characters or
# more. Short ones like "acl", "mcl" and "lca" keep the strict boundary,
# because letting those absorb a suffix is how "acl" starts matching inside
# unrelated words. The original lesson still holds; it just has an exception
# with a reason.
# -----------------------------------------------------------------------------
def _suffix_tolerant_re(phrases, max_suffix=4, min_word=5):
    """Match anatomy terms despite the grammar glued onto them.

    Two languages break a strict trailing boundary, in opposite places:

      Turkish suffixes the NOUN     "kondil"  -> "kondilde"  (in the condyle)
      German declines the ADJECTIVE "mediale" -> "medialen"  (of the medial...)

    Both are the same shape, so one mechanism handles them: allow a few extra
    letters after EACH word of the phrase. A word must be at least five
    characters to earn that, which keeps "acl", "mcl" and "lca" strict -
    letting a three-letter abbreviation absorb a suffix is exactly how it
    starts matching inside unrelated words.
    """
    patterns = []
    for phrase in sorted({fold(p) for p in phrases}, key=len, reverse=True):
        pieces = []
        for word in phrase.split():
            pieces.append(
                re.escape(word) + (r"\w{0,%d}" % max_suffix if len(word) >= min_word else "")
            )
        patterns.append(r"\s+".join(pieces))
    return re.compile(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)")


# Rebuild the compiled patterns from the updated vocabulary.
COMPILED = {}
for finding, kinds in VOCAB.items():
    COMPILED[finding] = {}
    for kind, terms in kinds.items():
        # Anatomy tolerates suffixes; damage words stay strict, so that
        # "tear" cannot quietly become "tearing down" or similar.
        COMPILED[finding][kind] = (
            _suffix_tolerant_re(terms) if kind == "anatomy" else _boundary_re(terms)
        )
    if "anatomy" in kinds:
        COMPILED[finding]["compound"] = _compound_re(kinds["anatomy"])


# =============================================================================
# EVIDENCE - so a wrong answer explains itself
#
# Last round I had to guess why Contusion invented 11 findings. Guessing is
# the wrong tool. This returns the exact phrase that caused each decision, so
# every mistake below can be read rather than theorised about.
# =============================================================================

def explain(report, finding):
    """Every phrase that fired for this finding, with its verdict."""
    out = []
    for sentence in sentences(report or ""):
        normal_here = asserts_normal(sentence)
        for kind, pattern in COMPILED[finding].items():
            for match in pattern.finditer(sentence):
                if is_negated(sentence, match.start(), match.end()):
                    verdict = "negated"
                elif kind in ("direct", "compound"):
                    verdict = "NORMAL-> negative" if normal_here else "POSITIVE"
                else:
                    verdict = kind
                out.append((match.group(0), kind, verdict, sentence[:110]))
    return out


# =============================================================================
# RE-RUN AND COMPARE
# =============================================================================

before = score.set_index("finding")   # from script 03

records = []
for _, row in train.iterrows():
    result = extract(row["Report"])
    record = {ID: row[ID]}
    for finding in LABELS:
        record[finding] = result[finding][0]
        record[f"{finding}__basis"] = result[finding][1]
    records.append(record)

derived = pd.DataFrame(records)
derived.to_csv("/kaggle/working/labels_rules_v2.csv", index=False)

merged = train[[ID] + LABELS].merge(derived[[ID] + LABELS], on=ID, suffixes=("_true", "_pred"))

print("=" * 82)
print("  BEFORE  ->  AFTER")
print("=" * 82)
print(f"  {'finding':18} {'TP':>8} {'FP':>8} {'FN':>8} {'F1 before':>10} {'F1 after':>9}  ")

rows = []
for finding in LABELS:
    pair = merged[[f"{finding}_true", f"{finding}_pred"]].dropna()
    y_true = pair[f"{finding}_true"].astype(int).to_numpy()
    y_pred = pair[f"{finding}_pred"].astype(int).to_numpy()

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if tp and (precision + recall) else np.nan)
    rows.append({"finding": finding, "n": len(pair), "tp": tp, "fp": fp, "fn": fn,
                 "precision": precision, "recall": recall, "f1": f1})

    old = before.loc[finding]
    def fmt(v):
        return "  --  " if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:6.2f}"
    arrow = ""
    if not np.isnan(f1) and not np.isnan(old.f1):
        arrow = "  UP" if f1 > old.f1 + 0.01 else ("  DOWN" if f1 < old.f1 - 0.01 else "")
    elif not np.isnan(f1) and np.isnan(old.f1):
        arrow = "  NEW"
    print(f"  {finding:18} {int(old.tp):>3}->{tp:<4} {int(old.fp):>3}->{fp:<4} "
          f"{int(old.fn):>3}->{fn:<4} {fmt(old.f1):>10} {fmt(f1):>9}{arrow}")

after = pd.DataFrame(rows)
print()
print(f"  TP  {int(before.tp.sum()):>4} -> {int(after.tp.sum())}")
print(f"  FP  {int(before.fp.sum()):>4} -> {int(after.fp.sum())}")
print(f"  FN  {int(before.fn.sum()):>4} -> {int(after.fn.sum())}")
print(f"  macro F1 {np.nanmean(before.f1):.3f} -> {np.nanmean(after.f1):.3f} "
      f"(over {int(after.f1.notna().sum())}/12 findings)")
print()


# =============================================================================
# READ THE REMAINING MISTAKES
#
# For the two findings that are still worst, print the evidence behind every
# error. This is how you decide what to change next - by reading, not guessing.
# =============================================================================

worst = after.dropna(subset=["f1"]).nsmallest(2, "f1")["finding"].tolist()
worst += [f for f in after[after.f1.isna()]["finding"].tolist() if f not in worst][:1]

labelled = train[train[LABELS].notna().any(axis=1)]
for finding in worst[:3]:
    print("=" * 82)
    print(f"  STILL WRONG: {finding}")
    print("=" * 82)
    shown = 0
    for _, row in labelled.iterrows():
        truth = row[finding]
        if pd.isna(truth):
            continue
        predicted = extract(row["Report"])[finding][0]
        if predicted == truth or shown >= 3:
            continue
        shown += 1
        kind = "FALSE POSITIVE" if predicted == 1 else "MISSED IT"
        print(f"\n  {kind}  (we said {predicted}, truth {int(truth)})")
        evidence = explain(row["Report"], finding)
        if evidence:
            for term, patkind, verdict, context in evidence[:4]:
                print(f"     matched '{term}' [{patkind}] -> {verdict}")
                print(f"        ...{context}...")
        else:
            print("     nothing matched at all - vocabulary gap")
    print()

print("=" * 82)
print("""
If a finding went DOWN, the change hurt it and should be narrowed.
If something shows 'nothing matched at all', that is a vocabulary gap: paste
the context lines back and we add the phrases.

Labels saved to /kaggle/working/labels_rules_v2.csv
""")
