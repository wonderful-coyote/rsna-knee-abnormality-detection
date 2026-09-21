# =============================================================================
# 05 - FIX THE COMPARISON, THEN HARVEST VOCABULARY FROM THE MISSES
#
# THIRD CELL. Paste below 03 and 04 in the same notebook.
#
# -----------------------------------------------------------------------------
# FIRST, A CORRECTION. MY REPORTED NUMBER WAS MISLEADING.
#
# Script 04 printed "macro F1 0.570 -> 0.577" and that looks like the whole
# round achieved nothing. It is not a real comparison.
#
# Before, Medial OA and Lateral OA found ZERO true positives, so their F1 was
# undefined and they were DROPPED from the average. The 0.570 was over 10
# findings. Afterwards they find things, so they joined the average and it
# became over 12. Averaging different sets and calling it a change is wrong.
#
# An extractor that finds nothing scores 0, not "undefined". Scored that way,
# on the same twelve findings both sides:
#
#     0.476  ->  0.577        a gain of 0.10, not 0.006
#
# This is the SAME undefined-F1 trap I built a warning for in script 03, and I
# still walked into it one layer up - in the comparison rather than the table.
# Whenever a metric's denominator can change, print the denominator.
# =============================================================================

import numpy as np
import pandas as pd


def macro_f1_fixed(frame):
    """Macro F1 where 'found nothing' scores 0, not undefined."""
    return frame["f1"].fillna(0.0).mean()


print("=" * 82)
print("  THE HONEST COMPARISON (same 12 findings on both sides)")
print("=" * 82)
print(f"  macro F1  {macro_f1_fixed(before.reset_index()):.3f}  ->  {macro_f1_fixed(after):.3f}")
print(f"  TP {int(before.tp.sum())} -> {int(after.tp.sum())}   "
      f"FP {int(before.fp.sum())} -> {int(after.fp.sum())}   "
      f"FN {int(before.fn.sum())} -> {int(after.fn.sum())}")
print()


# =============================================================================
# CHANGE 1 - compartment headings
#
# From your evidence, a structured report writes:
#
#   "lateral compartment (meniscus, collateral ligament complex, cartilage):"
#   "- moderate chondral thinning with deep fissures"
#
# The place is a HEADING and the damage is the line beneath it. Pairing inside
# a single sentence can never join them, so the finding was missed.
#
# Fix: when a sentence ends in a colon and is short, treat it as a heading and
# glue it onto the next few lines for matching. Bounded to three lines so a
# heading cannot claim the whole rest of the report.
# =============================================================================

HEADING_MAX_CHARS = 90
HEADING_REACH = 3


def pairing_units(report):
    """Sentences, with any preceding heading prepended.

    Returns plain strings so everything downstream is unchanged.
    """
    parts = sentences(report or "")
    units, heading, remaining = [], None, 0

    for part in parts:
        if part.endswith(":") and len(part) <= HEADING_MAX_CHARS:
            heading, remaining = part, HEADING_REACH
            units.append(part)
            continue
        if heading and remaining > 0:
            units.append(f"{heading} {part}")
            remaining -= 1
        else:
            heading = None
            units.append(part)
    return units


# =============================================================================
# CHANGE 2 - vocabulary the evidence named
#
# Every entry below comes from a phrase your run printed, not from guesswork.
# =============================================================================

# "ulceras condrales ... del platillo tibial lateral" - Spanish uses BOTH
# "meseta tibial" and "platillo tibial" for the tibial plateau. I had one.
MEDIAL_SITE = MEDIAL_SITE + [
    "platillo tibial medial", "platillo tibial interno",
    "zona de carga del condilo femoral medial", "condilo femoral interno",
    # "matig mediaal femorotibiaal kraakbeenlijden" - Dutch compartment naming
    "mediaal femorotibiaal", "mediale femorotibiaal", "mediale femorale condyl",
    "mediale femurcondyl", "dragende deel mediale", "mediale gewrichtsspleet",
    "medial femorotibial compartment", "medial weight bearing",
]

LATERAL_SITE = LATERAL_SITE + [
    "platillo tibial lateral", "platillo tibial externo",
    "zona de carga del condilo femoral lateral",
    "lateraal femorotibiaal", "laterale femorotibiaal", "laterale femorale condyl",
    "laterale femurcondyl", "dragende deel laterale", "laterale gewrichtsspleet",
    "lateral femorotibial compartment", "lateral weight bearing",
]

PATELLAR_SITE = PATELLAR_SITE + [
    "de la rotula", "region central de la rotula", "faceta rotuliana",
    "retropatellaire", "patellofemorale gewricht", "patellofemoraal",
    "patellofemoral compartment", "trochlear cartilage",
]

# "tricompartmental moderate chondral thinning" - one word meaning all three.
# Bicompartmental is deliberately NOT included: it does not say WHICH two, and
# guessing a compartment is how you manufacture false positives.
TRICOMPARTMENTAL = [
    "tricompartmental", "tricompartmentaal", "tricompartimental",
    "trikompartmental", "three compartment", "global degenerative",
    "pangonarthrose", "gonartrosis tricompartimental",
]

VOCAB["Medial OA"]["anatomy"] = MEDIAL_SITE
VOCAB["Lateral OA"]["anatomy"] = LATERAL_SITE
VOCAB["PF OA"]["anatomy"] = PATELLAR_SITE
for oa in ("Medial OA", "Lateral OA", "PF OA"):
    VOCAB[oa]["direct"] = VOCAB[oa].get("direct", []) + TRICOMPARTMENTAL

# Dutch cartilage vocabulary the evidence showed and I lacked.
CARTILAGE = CARTILAGE + [
    "kraakbeenlijden", "kraakbeenschade", "kraakbeenverdunning",
    "chondraal defect", "gewrichtsspleetversmalling",
    "fissuren", "deep fissures", "fissuring", "fibrillation",
    "eburnation", "bone on bone", "espesor total", "espesor parcial",
]
for oa in ("Medial OA", "Lateral OA", "PF OA"):
    VOCAB[oa]["pathology"] = CARTILAGE

COMPILED = {}
for finding, kinds in VOCAB.items():
    COMPILED[finding] = {}
    for kind, terms in kinds.items():
        COMPILED[finding][kind] = (
            _suffix_tolerant_re(terms) if kind == "anatomy" else _boundary_re(terms)
        )
    if "anatomy" in kinds:
        COMPILED[finding]["compound"] = _compound_re(kinds["anatomy"])


# Re-define extract so it reads heading-joined units instead of bare sentences.
def extract(report):
    parts = pairing_units(report or "")
    if not parts:
        return {f: (None, "no_text") for f in LABELS}

    out = {}
    for finding in LABELS:
        patterns = COMPILED[finding]
        positive = negative = mentioned = hedged = False

        for sentence in parts:
            normal_here = asserts_normal(sentence)

            for kind in ("direct", "compound"):
                if kind not in patterns:
                    continue
                for match in patterns[kind].finditer(sentence):
                    mentioned = True
                    if is_negated(sentence, match.start(), match.end()):
                        negative = True
                    elif normal_here and not is_hedged(sentence):
                        negative = True
                    else:
                        positive = True
                        hedged = hedged or is_hedged(sentence)

            if "anatomy" in patterns:
                anatomy = list(patterns["anatomy"].finditer(sentence))
                if not anatomy:
                    continue
                mentioned = True
                lesions = list(patterns["pathology"].finditer(sentence))
                if lesions:
                    for lesion in lesions:
                        if is_negated(sentence, lesion.start(), lesion.end()):
                            negative = True
                        else:
                            positive = True
                            hedged = hedged or is_hedged(sentence)
                elif normal_here:
                    negative = True
                elif any(is_negated(sentence, a.start(), a.end()) for a in anatomy):
                    negative = True

        if positive:
            out[finding] = (1, "hedged" if hedged else "asserted")
        elif negative:
            out[finding] = (0, "denied")
        elif mentioned:
            out[finding] = (0, "mentioned_only")
        else:
            out[finding] = (0, "absent")
    return out


# =============================================================================
# THE TOOL THAT MATTERS - read the misses
#
# Synovitis is now the biggest single miss (17 of 113) and has never been
# touched. It is found in 10% of studies where the truth says 47%. I could
# guess at vocabulary, but guessing is what produced the OA failure.
#
# So: print the actual report text for studies the truth says are positive and
# we called negative. Then we READ what radiologists write for it, and add
# exactly that.
# =============================================================================

def show_misses(finding, limit=6, chars=700):
    labelled = train[train[finding].notna()]
    misses = [r for _, r in labelled.iterrows()
              if r[finding] == 1 and extract(r["Report"])[finding][0] != 1]
    print("=" * 82)
    print(f"  {finding}: {len(misses)} missed of {int(labelled[finding].sum())} true positives")
    print("=" * 82)
    for row in misses[:limit]:
        text = " ".join(str(row["Report"]).split())
        print(f"\n--- ...{row[ID][-8:]} " + "-" * 50)
        print(f"  {text[:chars]}")
    print()


def show_false_positives(finding, limit=4, chars=500):
    labelled = train[train[finding].notna()]
    wrong = [r for _, r in labelled.iterrows()
             if r[finding] == 0 and extract(r["Report"])[finding][0] == 1]
    print("=" * 82)
    print(f"  {finding}: {len(wrong)} FALSE POSITIVES - phrase that caused each")
    print("=" * 82)
    for row in wrong[:limit]:
        print(f"\n--- ...{row[ID][-8:]} " + "-" * 50)
        for term, kind, verdict, context in explain(row["Report"], finding)[:3]:
            if verdict in ("POSITIVE", "pathology"):
                print(f"  matched '{term}' [{kind}]")
                print(f"     ...{context}...")
    print()


# =============================================================================
# RE-SCORE, THEN PRINT WHAT WE NEED TO READ
# =============================================================================

records = []
for _, row in train.iterrows():
    result = extract(row["Report"])
    record = {ID: row[ID]}
    for finding in LABELS:
        record[finding] = result[finding][0]
    records.append(record)

derived = pd.DataFrame(records)
derived.to_csv("/kaggle/working/labels_rules_v3.csv", index=False)
merged = train[[ID] + LABELS].merge(derived, on=ID, suffixes=("_true", "_pred"))

rows = []
for finding in LABELS:
    pair = merged[[f"{finding}_true", f"{finding}_pred"]].dropna()
    y_true = pair[f"{finding}_true"].astype(int).to_numpy()
    y_pred = pair[f"{finding}_pred"].astype(int).to_numpy()
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if tp and (p + r) else np.nan
    rows.append({"finding": finding, "tp": tp, "fp": fp, "fn": fn, "f1": f1})
v3 = pd.DataFrame(rows)

print("=" * 82)
print("  v2 -> v3")
print("=" * 82)
print(f"  {'finding':18} {'TP':>9} {'FP':>9} {'FN':>9}   {'F1':>13}")
for _, row in v3.iterrows():
    old = after[after.finding == row.finding].iloc[0]
    def f(x):
        return " --  " if np.isnan(x) else f"{x:.2f}"
    print(f"  {row.finding:18} {int(old.tp):>4}->{int(row.tp):<4} {int(old.fp):>4}->{int(row.fp):<4} "
          f"{int(old.fn):>4}->{int(row.fn):<4}   {f(old.f1):>6} -> {f(row.f1)}")

print(f"\n  TP {int(after.tp.sum())} -> {int(v3.tp.sum())}   "
      f"FP {int(after.fp.sum())} -> {int(v3.fp.sum())}   "
      f"FN {int(after.fn.sum())} -> {int(v3.fn.sum())}")
print(f"  macro F1 (zeros counted) {macro_f1_fixed(after):.3f} -> {macro_f1_fixed(v3):.3f}")
print()

# Now read, do not guess.
show_misses("Synovitis")
show_false_positives("Contusion")

print("=" * 82)
print("""
Paste back the SYNOVITIS misses and the CONTUSION false positives.

Synovitis is the biggest miss and has never been touched - I want to read
what radiologists actually call it before adding a single word.
Contusion has the worst precision (0.46) and I have been guessing about it
for two rounds. The phrases above end that.

Labels saved to /kaggle/working/labels_rules_v3.csv
""")
