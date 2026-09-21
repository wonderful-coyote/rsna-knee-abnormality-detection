# =============================================================================
# 03 - MAKE LABELS FROM THE REPORTS
#
# Paste into ONE cell. CPU, internet off, competition added. ~2 minutes.
#
# This is the script that matters most. We have 58 labelled studies and 4,349
# reports. This turns reports into labels, then MEASURES how good those labels
# are against the 58 real ones.
#
# Script 02 told us what we are dealing with, and three things there changed
# the design:
#
#   English 38%, Spanish 21%, Turkish 12%, German 6%, Dutch 4%.
#   -> vocabulary is built in that order, not the order I guessed.
#
#   Only 46% of reports have a "Findings:" header.
#   -> section detection must be optional, never required.
#
#   69% of reports contain a negation word.
#   -> negation handling is the whole job, not a detail.
#
# And two things the sample reports revealed that no amount of planning
# would have: see NEGATION below.
# =============================================================================

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
ID = "StudyInstanceUID"


def find_competition_dir(root=Path("/kaggle/input")):
    for candidate in root.rglob("train.csv"):
        return candidate.parent
    raise FileNotFoundError("No train.csv under /kaggle/input. Use '+ Add Input'.")


def fold(text):
    """Lowercase, strip accents. 'Señal' -> 'senal', 'Menisküs' -> 'meniskus'."""
    decomposed = unicodedata.normalize("NFD", str(text).lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    # Turkish dotless i does not decompose, so map it explicitly.
    return stripped.replace("ı", "i").replace("İ", "i")


# =============================================================================
# NEGATION - three mechanisms, not one
#
# My first version handled only mechanism 1 and got the other two silently
# wrong on a quarter of the corpus. Your own sample reports exposed both.
#
# 1. PREPOSITIVE ("no tear", "sin rotura", "kein Erguss")
#    The negator comes BEFORE the finding. Scope runs forward.
#
# 2. POSTPOSITIVE ("Retinakuler devamsizlik YOKTUR")
#    Turkish puts the negator at the END: "yok" = does not exist. Scanning
#    forward finds nothing, so every Turkish denial read as a positive - on
#    12% of the corpus. Scope for these runs BACKWARD.
#
# 3. NORMALITY ASSERTION ("LCL und MCL intakt", "meniskus normaldir",
#    "Normal appearance of...", "senal conservada")
#    Nothing is negated at all. The report states the structure is NORMAL.
#    This is how German and Turkish reports mostly say "no abnormality", and
#    it is invisible to any negation-word list.
#
# Getting these wrong does not raise an error. It produces labels that are
# confidently backwards, which is worse.
# =============================================================================

PREPOSITIVE = [
    "sin evidencia de", "sin signos de", "sin datos de", "sin caracteres propios de",
    "no se observa", "no se observan", "no se identifica", "no se aprecia",
    "ausencia de", "no hay", "no existe", "sin", "sem",
    "geen aanwijzingen voor", "geen tekenen van", "geen", "zonder", "niet",
    "no evidence of", "no definite", "no significant", "no signs of",
    "without evidence of", "negative for", "free of", "no", "without", "absent",
    "kein hinweis auf", "keine hinweise auf", "kein nachweis", "ohne nachweis",
    "kein", "keine", "ohne",
    "pas de signe de", "absence de", "sans signe de", "pas de", "sans",
    "assenza di", "non si osserva", "non si evidenzia", "senza",
    "brak", "nie stwierdza sie", "bez",
]

# Turkish and other verb-final constructions: the negator follows the noun.
POSTPOSITIVE = [
    "yoktur", "yok", "saptanmadi", "izlenmedi", "izlenmemistir", "gorulmedi",
    "mevcut degildir", "mevcut degil", "tespit edilmedi", "bulunmamaktadir",
]

# "X is normal" / "X is intact". Not a negation, but means the same thing.
NORMALITY = [
    "normaldir", "normaldedir", "dogaldir", "dogal", "olagandir",
    "normal sinirlarda", "normal goruntulenmistir",
    "intakt", "regelrecht", "regelrechte", "unauffallig", "unauffallige",
    "normal", "normale", "normaal", "normales", "normais",
    "unremarkable", "within normal limits", "within normal limit",
    "normal appearance", "normal in appearance", "preserved", "intact",
    "conservada", "conservado", "conservados", "integro", "integra",
    "morfologia normal", "senal conservada",
    "niet afwijkend", "onbeschadigd",
    "integre", "d'aspect normal",
    "nei limiti", "integro",
]

# Contains a negator but asserts the opposite. Checked before anything else.
PSEUDO = [
    "no se puede descartar", "no puede descartarse", "no se descarta",
    "no impresiona", "sin poder descartar",
    "niet uit te sluiten", "niet uitgesloten",
    "cannot be excluded", "cannot be ruled out", "not excluded", "cannot exclude",
    "nicht auszuschliessen", "nicht ausgeschlossen",
    "ekarte edilemez",
]

# Hedges: treat as present, but flag.
HEDGE = [
    "probable", "posible", "sugestivo", "sugiere", "sospecha",
    "mogelijk", "verdenking", "suspect",
    "possible", "likely", "suspicious for", "suggestive of", "may represent",
    "questionable", "suspect", "favour", "favor",
    "moglich", "verdacht auf", "wahrscheinlich", "dd",
    "supheli", "olabilir", "dusundurmektedir",
]

TERMINATORS = [".", ";", ":", "\n", " pero ", " aunque ", " but ", " however ",
               " maar ", " jedoch ", " aber ", " mais ", " ancak ", " fakat "]

MAX_SCOPE = 120


def _boundary_re(phrases):
    """Alternation with word boundaries on BOTH sides, longest match first.

    Boundaries are not optional. Without them 'no' matches inside 'nodular',
    'sin' inside 'sinovitis', and 'normal' inside 'anormal' - which would flip
    an abnormal finding into a normal one. Longest-first stops 'sin' matching
    before 'sin signos de'.
    """
    ordered = sorted({fold(p) for p in phrases}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)")


PRE_RE = _boundary_re(PREPOSITIVE)
POST_RE = _boundary_re(POSTPOSITIVE)
NORMAL_RE = _boundary_re(NORMALITY)
PSEUDO_RE = _boundary_re(PSEUDO)
HEDGE_RE = _boundary_re(HEDGE)
# 'anormal'/'abnormal' must never count as a normality assertion.
ABNORMAL_RE = re.compile(r"(?<!\w)(?:anormal|abnormal|anormale|anomal)")


def negated_spans(sentence):
    """Character ranges of the sentence that are under negation."""
    pseudo = [(m.start(), m.end()) for m in PSEUDO_RE.finditer(sentence)]
    spans = []

    # 1. prepositive: forward from the cue
    for match in PRE_RE.finditer(sentence):
        if any(a <= match.start() < b for a, b in pseudo):
            continue
        start = match.end()
        end = min(len(sentence), start + MAX_SCOPE)
        for terminator in TERMINATORS:
            position = sentence.find(terminator, start, end)
            if position != -1:
                end = min(end, position)
        spans.append((start, end))

    # 2. postpositive: BACKWARD from the cue to the start of the clause
    for match in POST_RE.finditer(sentence):
        end = match.start()
        start = max(0, end - MAX_SCOPE)
        for terminator in TERMINATORS:
            position = sentence.rfind(terminator, start, end)
            if position != -1:
                start = max(start, position + len(terminator))
        spans.append((start, end))

    return spans


def is_negated(sentence, start, end):
    return any(a <= start < b for a, b in negated_spans(sentence))


def asserts_normal(sentence):
    """Does this sentence say the structure is normal / intact?"""
    if ABNORMAL_RE.search(sentence):
        return False
    return bool(NORMAL_RE.search(sentence))


def is_hedged(sentence):
    return bool(HEDGE_RE.search(sentence))


# =============================================================================
# VOCABULARY
#
# Built in order of how common each language actually is: English, Spanish,
# Turkish, German, Dutch first, then the smaller ones.
#
#   direct    - the phrase alone means the finding is present ("joint effusion")
#   anatomy   - names a structure ("medial meniscus")
#   pathology - names damage ("tear")
#
# anatomy and pathology must appear in the SAME SENTENCE. That matters: a tear
# reported in one sentence must not attach to a structure the next sentence
# calls normal.
# =============================================================================

TEAR = ["tear", "torn", "rupture", "ruptured", "disruption",
        "rotura", "ruptura", "desgarro", "lesion",
        "yirtik", "yirtigi", "rupturu", "ruptur",
        "riss", "rissbildung", "laesion",
        "scheur", "ruptuur", "gescheurd",
        "dechirure", "fissure", "rottura", "lacerazione"]

VOCAB = {
    "ACL": {
        "anatomy": ["anterior cruciate ligament", "acl",
                    "ligamento cruzado anterior", "lca",
                    "on capraz bag", "oca",
                    "vorderes kreuzband", "vkb", "kreuzband", "kreuzbander",
                    "voorste kruisband", "vkb",
                    "ligament croise anterieur", "legamento crociato anteriore"],
        "pathology": TEAR + ["sprain", "esguince", "zerrung"],
    },
    "MCL": {
        "anatomy": ["medial collateral ligament", "mcl",
                    "ligamento colateral medial", "ligamento lateral interno", "lli",
                    "medial kollateral ligaman", "ic yan bag",
                    "innenband", "mediales kollateralband",
                    "mediale collaterale band",
                    "ligament collateral medial", "legamento collaterale mediale"],
        "pathology": TEAR + ["sprain", "esguince"],
    },
    "Medial Meniscus": {
        "anatomy": ["medial meniscus", "medial menisci",
                    "menisco medial", "menisco interno",
                    "medial menisk", "medial meniskus", "ic menisk",
                    "innenmeniskus", "medialer meniskus",
                    "mediale meniscus", "binnenmeniscus",
                    "menisque interne", "menisque medial", "menisco mediale"],
        "pathology": TEAR,
    },
    "Lateral Meniscus": {
        "anatomy": ["lateral meniscus", "lateral menisci",
                    "menisco lateral", "menisco externo",
                    "lateral menisk", "lateral meniskus", "dis menisk",
                    "aussenmeniskus", "lateraler meniskus",
                    "laterale meniscus", "buitenmeniscus",
                    "menisque externe", "menisco laterale"],
        "pathology": TEAR,
    },
    "Medial OA": {
        "direct": ["medial compartment osteoarthritis", "medial femorotibial osteoarthritis",
                   "medial compartment degenerative", "medial compartment arthrosis",
                   "artrosis femorotibial medial", "artrosis femorotibial interna",
                   "gonartrosis medial", "artrosis del compartimento medial",
                   "medial gonartroz", "medial kompartman osteoartrit",
                   "mediale gonarthrose", "innere gonarthrose",
                   "mediale gonartrose", "mediale artrose",
                   "arthrose femoro-tibiale interne", "artrosi femoro-tibiale mediale"],
    },
    "Lateral OA": {
        "direct": ["lateral compartment osteoarthritis", "lateral femorotibial osteoarthritis",
                   "lateral compartment degenerative", "lateral compartment arthrosis",
                   "artrosis femorotibial lateral", "artrosis femorotibial externa",
                   "gonartrosis lateral", "artrosis del compartimento lateral",
                   "lateral gonartroz", "lateral kompartman osteoartrit",
                   "laterale gonarthrose", "aussere gonarthrose",
                   "laterale gonartrose", "laterale artrose",
                   "arthrose femoro-tibiale externe", "artrosi femoro-tibiale laterale"],
    },
    "PF OA": {
        "direct": ["patellofemoral osteoarthritis", "patellofemoral degenerative",
                   "patellofemoral arthrosis", "chondromalacia patellae",
                   "retropatellar osteoarthritis", "patellofemoral chondropathy",
                   "artrosis femoropatelar", "condropatia rotuliana", "condropatia patelar",
                   "patellofemoral osteoartrit", "patellofemoral artroz", "kondromalazi",
                   "retropatellararthrose", "femoropatellararthrose", "chondropathia patellae",
                   "patellofemorale artrose", "retropatellaire artrose",
                   "arthrose femoro-patellaire", "artrosi femoro-rotulea"],
    },
    "Effusion": {
        "direct": ["joint effusion", "knee joint effusion", "effusion", "joint fluid",
                   "derrame articular", "derrame", "hidrartros",
                   "eklem sivisi", "eklemde sivi", "mayi artisi", "mayii artisi",
                   "eklem efuzyonu", "efuzyon",
                   "gelenkerguss", "erguss", "kniegelenkserguss",
                   "gewrichtsvocht", "hydrops", "gewrichtseffusie",
                   "epanchement articulaire", "epanchement", "versamento articolare"],
    },
    "Synovitis": {
        "direct": ["synovitis", "synovial thickening", "synovial proliferation",
                   "sinovitis", "engrosamiento sinovial",
                   "sinovit", "sinoviyal kalinlasma",
                   "synovialitis", "synovialisverdickung",
                   "synovitis", "synoviale verdikking",
                   "synovite", "sinovite"],
    },
    "Baker's": {
        "direct": ["baker cyst", "bakers cyst", "baker's cyst", "popliteal cyst",
                   "quiste de baker", "quiste popliteo", "quistes popliteos",
                   "baker kisti", "popliteal kist",
                   "bakerzyste", "baker-zyste", "poplitealzyste",
                   "bakercyste", "popliteale cyste",
                   "kyste de baker", "kyste poplite", "cisti di baker"],
    },
    "Contusion": {
        "direct": ["bone contusion", "bone bruise", "bone marrow edema",
                   "bone marrow oedema", "marrow contusion", "marrow edema",
                   "contusion osea", "edema oseo", "edema medular oseo",
                   "kemik kontuzyonu", "kemik ilisi odemi", "kemik odemi",
                   "knochenkontusion", "knochenmarkodem", "knochenodem", "bone bruise",
                   "botcontusie", "beenmergoedeem", "botoedeem",
                   "contusion osseuse", "oedeme osseux", "contusione ossea"],
    },
    "Fracture": {
        "direct": ["fracture", "fracture line", "fractured",
                   "fractura", "trazo de fractura",
                   "kirik", "fraktur", "kirik hatti",
                   "frakturlinie",
                   "fractuur", "breuk",
                   "trait de fracture", "frattura"],
    },
}

# German and Dutch glue the structure and the damage into a SINGLE word:
# "Innenmeniskusriss" = Innenmeniskus + Riss, "Kreuzbandruptur" = Kreuzband +
# Ruptur. Word boundaries correctly refuse to match "innenmeniskus" inside
# "innenmeniskusriss", so those reports produced no finding at all.
#
# The fix is NOT to drop the boundaries - that would let "acl" match inside
# "clavicle". Instead we build a third pattern that matches an anatomy term
# immediately followed by a damage stem, and treat a hit as anatomy plus
# pathology in one token.
COMPOUND_STEMS = ["riss", "rissbildung", "ruptur", "rupturen", "laesion", "lasion",
                  "scheur", "ruptuur", "letsel", "schade"]


def _compound_re(anatomy_terms):
    anatomy = sorted({fold(a) for a in anatomy_terms}, key=len, reverse=True)
    stems = sorted({fold(s) for s in COMPOUND_STEMS}, key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(a) for a in anatomy) + r")"
        r"(?:" + "|".join(re.escape(s) for s in stems) + r")(?!\w)"
    )


COMPILED = {}
for finding, kinds in VOCAB.items():
    COMPILED[finding] = {k: _boundary_re(v) for k, v in kinds.items()}
    if "anatomy" in kinds:
        COMPILED[finding]["compound"] = _compound_re(kinds["anatomy"])


# =============================================================================
# SECTIONS
#
# Only 46% of reports have a findings header, so we CANNOT require one. We
# only use headers to EXCLUDE the parts that are definitely not findings:
# the referring question and the scan protocol. Everything else is fair game.
# =============================================================================

EXCLUDE_HEADERS = ["indicacion", "motivo", "antecedentes", "historia clinica",
                   "tecnica", "protocolo", "secuencias",
                   "klinische inlichtingen", "vraagstelling",
                   "diagnostische vraagstelling", "diagnostische vraagstellling",
                   "scanprotocol", "indicatie", "anamnese",
                   "clinical history", "clinical information", "history", "indication",
                   "technique", "protocol", "reason for exam", "clinical question",
                   "fragestellung", "klinik", "technik",
                   "tetkik protokolu", "klinik bilgi", "endikasyon",
                   "renseignements cliniques"]

HEADER_RE = re.compile(r"(?:^|\n)\s*([a-z][a-z \-/]{2,40}?)\s*:", re.MULTILINE)
EXCLUDE_SET = {fold(h) for h in EXCLUDE_HEADERS}


def readable_text(report):
    """Drop only the sections we are sure are not findings."""
    text = fold(report)
    marks = [(m.start(1), m.end(), re.sub(r"\s+", " ", m.group(1).strip()))
             for m in HEADER_RE.finditer(text)]
    if not marks:
        return text

    keep, drop_until = [], 0
    for index, (start, body_start, header) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        if header in EXCLUDE_SET:
            drop_until = end
            continue
        if start >= drop_until:
            keep.append(text[body_start:end])
    lead = text[: marks[0][0]]
    return " ".join([lead] + keep) if keep else lead or text


SENTENCE_RE = re.compile(r"(?<=[.;!?])\s+|\n+|>\s*")


def sentences(report):
    return [s.strip() for s in SENTENCE_RE.split(readable_text(report)) if s.strip()]


# =============================================================================
# THE EXTRACTOR
# =============================================================================

def extract(report):
    """Return {finding: (label, basis)} where label is 1, 0 or None."""
    parts = sentences(report or "")
    if not parts:
        return {f: (None, "no_text") for f in LABELS}

    out = {}
    for finding in LABELS:
        patterns = COMPILED[finding]
        positive = negative = mentioned = hedged = False

        for sentence in parts:
            normal_here = asserts_normal(sentence)

            if "direct" in patterns:
                for match in patterns["direct"].finditer(sentence):
                    mentioned = True
                    if is_negated(sentence, match.start(), match.end()):
                        negative = True
                    elif normal_here and not is_hedged(sentence):
                        negative = True
                    else:
                        positive = True
                        hedged = hedged or is_hedged(sentence)

            if "compound" in patterns:
                for match in patterns["compound"].finditer(sentence):
                    mentioned = True
                    if is_negated(sentence, match.start(), match.end()):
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
                    # "medial meniscus is normal" - explicit denial, no negator.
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
# RUN IT
# =============================================================================

COMP = find_competition_dir()
train = pd.read_csv(COMP / "train.csv")
print(f"extracting from {len(train)} reports...\n")

records = []
for _, row in train.iterrows():
    result = extract(row["Report"])
    record = {ID: row[ID]}
    for finding in LABELS:
        record[finding] = result[finding][0]
        record[f"{finding}__basis"] = result[finding][1]
    records.append(record)

derived = pd.DataFrame(records)
derived.to_csv("/kaggle/working/labels_rules.csv", index=False)

print("=" * 76)
print("  HOW OFTEN EACH FINDING WAS EXTRACTED AS PRESENT")
print("=" * 76)
print(f"  {'finding':20} {'positive':>9} {'rate':>7}   {'denied':>7} {'absent':>7}")
for finding in LABELS:
    basis = derived[f"{finding}__basis"]
    pos = int((derived[finding] == 1).sum())
    print(f"  {finding:20} {pos:>9} {pos/len(derived):>6.1%}   "
          f"{int((basis == 'denied').sum()):>7} {int((basis == 'absent').sum()):>7}")
print()


# =============================================================================
# SCORE IT - the only honest measurement we have
#
# 58 studies. MCL has 9 positives. Every rate below has a confidence interval
# wide enough to drive a bus through, so read the COUNTS, not the percentages.
#
# Definitions, in plain language:
#   TP - report said present, truth says present   (right)
#   FP - report said present, truth says absent    (we invented a finding)
#   FN - report said absent,  truth says present   (we missed one)
#   precision = TP/(TP+FP) - when we say present, how often are we right?
#   recall    = TP/(TP+FN) - of the real ones, how many did we catch?
# =============================================================================

merged = train[[ID] + LABELS].merge(derived[[ID] + LABELS], on=ID, suffixes=("_true", "_pred"))

print("=" * 76)
print("  AGREEMENT WITH THE 58 REAL LABELS")
print("=" * 76)
print(f"  {'finding':20} {'n':>3} {'pos':>4} {'TP':>4} {'FP':>4} {'FN':>4} "
      f"{'prec':>6} {'recall':>7} {'F1':>6}")

rows = []
for finding in LABELS:
    pair = merged[[f"{finding}_true", f"{finding}_pred"]].dropna()
    if pair.empty:
        continue
    y_true = pair[f"{finding}_true"].astype(int).to_numpy()
    y_pred = pair[f"{finding}_pred"].astype(int).to_numpy()

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if tp and (precision + recall) else np.nan)

    rows.append({"finding": finding, "n": len(pair), "pos": int((y_true == 1).sum()),
                 "tp": tp, "fp": fp, "fn": fn,
                 "precision": precision, "recall": recall, "f1": f1})

    def show(value):
        return "   -- " if np.isnan(value) else f"{value:6.2f}"

    print(f"  {finding:20} {len(pair):>3} {int((y_true==1).sum()):>4} "
          f"{tp:>4} {fp:>4} {fn:>4} {show(precision)} {show(recall):>7} {show(f1)}")

score = pd.DataFrame(rows)
print()
print(f"  totals: TP {int(score.tp.sum())}  FP {int(score.fp.sum())}  FN {int(score.fn.sum())}")
print(f"  macro F1 {np.nanmean(score.f1):.3f} over {int(score.f1.notna().sum())}/12 findings")

# A finding with false positives but no true positives has undefined recall,
# so its F1 is blank and it vanishes from the average. Name those explicitly -
# otherwise an extractor that invents findings can look flawless.
hidden = score[score.f1.isna() & ((score.fp > 0) | (score.fn > 0))]
if not hidden.empty:
    print("\n  NOT IN THE AVERAGE BUT STILL WRONG:")
    for _, row in hidden.iterrows():
        print(f"    {row['finding']:20} FP {int(row.fp)}  FN {int(row.fn)}  "
              f"(0 true positives among {int(row.n)})")
print()


# =============================================================================
# LOOK AT WHAT IT DID - three studies, in full
# =============================================================================

print("=" * 76)
print("  WORKED EXAMPLES")
print("=" * 76)
labelled = train[train[LABELS].notna().any(axis=1)]
for _, row in labelled.head(3).iterrows():
    result = extract(row["Report"])
    truth = {f: row[f] for f in LABELS}
    print(f"\n--- study ...{row[ID][-10:]} " + "-" * 40)
    print((row["Report"] or "")[:420].replace("\n", " "))
    print()
    for finding in LABELS:
        predicted, basis = result[finding]
        actual = truth[finding]
        if predicted == 1 or actual == 1:
            mark = "OK " if predicted == actual else "XX "
            print(f"   {mark} {finding:20} predicted {predicted}  truth {actual}  ({basis})")
print()

print("=" * 76)
print("  WHAT TO DO WITH THIS")
print("=" * 76)
print("""
Read FP and FN, not the percentages.

  High FP  -> we invent findings. Usually a negation we are missing, or a
              vocabulary term that is too broad.
  High FN  -> we miss findings. Usually vocabulary we do not have yet,
              most likely in a language we have not covered.

Labels are saved to /kaggle/working/labels_rules.csv either way. Paste the
agreement table back and we fix the worst finding first.
""")
