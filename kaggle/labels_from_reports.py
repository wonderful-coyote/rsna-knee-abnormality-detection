# =============================================================================
# LABELS FROM REPORTS  -  one self-contained script
#
# Paste the WHOLE thing into ONE cell and run. Works from a cold kernel: it
# depends on nothing but the competition data.
#
# Kaggle settings:  Accelerator None (CPU),  Internet off,  + Add Input the competition
# Runtime: about 3 minutes.
#
# This replaces the earlier 03 / 04 / 05 cells. Those chained together - each
# one patched the last - and that broke the moment Kaggle restarted the kernel,
# because the later cells referenced variables the earlier ones had created.
# Chaining was my convenience, not yours. One file has no such failure mode.
#
# -----------------------------------------------------------------------------
# WHAT THIS DOES
#
# train.csv has 4,407 studies and only 58 carry labels. The other 4,349 have a
# free-text radiology report in a dozen languages. This reads those reports and
# turns them into labels, then measures itself against the 58 real ones.
#
# Measured progress so far, on the same twelve findings each time:
#
#     round 3   first version              macro F1 0.476   TP 108  FP 45  FN 132
#     round 4   OA rebuilt, "not"          macro F1 0.577   TP 127  FP 55  FN 113
#     round 6   headings, morphology       macro F1 0.606   TP 132  FP 58  FN 108
#     round 7   Greek, context suppression macro F1 0.644   TP 143  FP 57  FN  97
#     round 8   Hoffa suffixes, hypotheses macro F1 0.650   TP 147  FP 60  FN  93
#               three labelling hypotheses tested: all CONTRADICTED, all left off
#
# -----------------------------------------------------------------------------
# HOW TO READ THE SCORE
#
#   TP  we said present, truth says present    (right)
#   FP  we said present, truth says absent     (we invented a finding)
#   FN  we said absent,  truth says present    (we missed one)
#
#   precision = TP/(TP+FP)   when we claim a finding, how often are we right?
#   recall    = TP/(TP+FN)   of the real findings, how many did we catch?
#
# Read the COUNTS. There are 58 labelled studies and MCL has 9 positives, so
# every percentage here has a confidence interval wide enough to drive through.
#
# A finding that finds NOTHING scores F1 = 0, not "undefined". Treating it as
# undefined drops it from the average and makes a broken extractor look fine -
# it once hid a real 0.10 improvement behind a reported 0.006.
# =============================================================================

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)

SCRIPT_VERSION = "labels_from_reports.py  v8  (2026-09-22)"

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
ID = "StudyInstanceUID"


def find_competition_dir(root=Path("/kaggle/input")):
    """Kaggle mounts competition data at varying depths. Find train.csv."""
    for candidate in root.rglob("train.csv"):
        return candidate.parent
    raise FileNotFoundError("No train.csv under /kaggle/input. Use '+ Add Input'.")


def fold(text):
    """Lowercase, strip accents. 'Senal' matches 'se\u00f1al', 'Menisk\u00fcs' matches 'meniskus'."""
    decomposed = unicodedata.normalize("NFD", str(text).lower())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    # Turkish dotless i does not decompose, so map it explicitly.
    stripped = stripped.replace("\u0131", "i").replace("\u0130", "i")
    # GREEK. Some of these reports are typed with the MICRO SIGN (U+00B5)
    # instead of Greek mu (U+03BC): "\u03b4\u03b9\u03b1\u00b5\u03b5\u03c1\u03b9\u03c3\u00b5\u03b1" rather than
    # "\u03b4\u03b9\u03b1\u03bc\u03b5\u03c1\u03b9\u03c3\u03bc\u03b1". They look identical and are different strings, so a
    # pattern written with real mu matches neither the other. Final sigma is
    # the same problem: "\u03c2" at a word end, "\u03c3" everywhere else.
    return stripped.replace("\u00b5", "\u03bc").replace("\u03c2", "\u03c3")


# =============================================================================
# NEGATION - three mechanisms, because languages deny things differently
#
# 1. PREPOSITIVE   "no tear", "sin rotura", "kein Erguss"
#                  Negator first. Scope runs forward.
#
# 2. POSTPOSITIVE  "Retinakuler devamsizlik YOKTUR"
#                  Turkish puts the negator LAST. A forward scan finds nothing,
#                  so every Turkish denial read as a POSITIVE - across 12% of
#                  this corpus. Scope for these runs backward.
#
# 3. NORMALITY     "LCL und MCL intakt", "meniskus normaldir", "within normal
#                  limits", "senal conservada"
#                  Nothing is negated at all: the report asserts the structure
#                  is fine. This is how German and Turkish mostly say "no
#                  abnormality" and no list of negation words can see it.
#
# None of these fail loudly. They produce labels that are confidently backwards.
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
# Greek. Two Synovitis misses were Greek reports - the "empty" bucket in the
# language survey was never empty, it was non-Latin script that no pattern
# could touch.
PREPOSITIVE = PREPOSITIVE + [
    "\u03b4\u03b5\u03bd", "\u03c7\u03c9\u03c1\u03b9\u03c3", "\u03bf\u03c5\u03b4\u03b5\u03bd", "\u03b1\u03c0\u03bf\u03c5\u03c3\u03b9\u03b1",
]
PREPOSITIVE = PREPOSITIVE + [
    "not", "is not", "are not", "was not", "were not", "no definite evidence",
    "rather than", "instead of", "no acute", "no gross", "no focal",
    "there is no", "there are no", "nil", "denies",
]
POSTPOSITIVE = [
    "yoktur", "yok", "saptanmadi", "izlenmedi", "izlenmemistir", "gorulmedi",
    "mevcut degildir", "mevcut degil", "tespit edilmedi", "bulunmamaktadir",
]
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
NORMALITY = NORMALITY + [
    "\u03c6\u03c5\u03c3\u03b9\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03b1", "\u03c6\u03c5\u03c3\u03b9\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03bf\u03c3", "\u03c6\u03c5\u03c3\u03b9\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03b7", "\u03c6\u03c5\u03c3\u03b9\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03bf",
    "\u03c6\u03c5\u03c3\u03b9\u03bf\u03bb\u03bf\u03b3\u03b9\u03ba\u03bf\u03b9", "\u03b1\u03be\u03b9\u03bf\u03bb\u03bf\u03b3\u03b1 \u03b5\u03c5\u03c1\u03b7\u03bc\u03b1\u03c4\u03b1",
]
NORMALITY = NORMALITY + [
    "not torn", "no tear", "unruptured", "in continuity", "continuous",
    "maintained", "well maintained", "homogeneous", "homogenes",
    "regelrechte artikulationsverhaltnisse", "dentro de limites normales",
    "sin alteraciones", "sin particularidades", "normal sinyal",
]
PSEUDO = [
    "no se puede descartar", "no puede descartarse", "no se descarta",
    "no impresiona", "sin poder descartar",
    "niet uit te sluiten", "niet uitgesloten",
    "cannot be excluded", "cannot be ruled out", "not excluded", "cannot exclude",
    "nicht auszuschliessen", "nicht ausgeschlossen",
    "ekarte edilemez",
]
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

    Boundaries are not optional. Without them "no" matches inside "nodular",
    "sin" inside "sinovitis", and "normal" inside "abnormal" - which flips an
    abnormal finding into a normal one. Longest-first stops "sin" matching
    before "sin signos de".
    """
    ordered = sorted({fold(x) for x in phrases}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(x) for x in ordered) + r")(?!\w)")


def _suffix_tolerant_re(phrases, max_suffix=4, min_word=5):
    """Match anatomy despite grammar glued onto the words.

    Two languages break a strict boundary, at opposite ends:

      Turkish suffixes the NOUN     "kondil"  -> "kondilde"  (in the condyle)
      German declines the ADJECTIVE "mediale" -> "medialen"  (of the medial...)

    Same shape, so one mechanism: allow a few extra letters after each word. A
    word must be five characters to earn that, keeping "acl", "mcl" and "lca"
    strict - letting a three-letter abbreviation absorb a suffix is exactly how
    it starts matching inside unrelated words.
    """
    patterns = []
    for phrase in sorted({fold(x) for x in phrases}, key=len, reverse=True):
        pieces = [
            re.escape(word) + (r"\w{0,%d}" % max_suffix if len(word) >= min_word else "")
            for word in phrase.split()
        ]
        patterns.append(r"\s+".join(pieces))
    return re.compile(r"(?<!\w)(?:" + "|".join(patterns) + r")(?!\w)")


# German and Dutch glue structure and damage into one word: "Innenmeniskusriss"
# is Innenmeniskus + Riss. Boundaries correctly refuse to match the anatomy
# inside it, so a dedicated pattern handles the compound. Dropping the
# boundaries instead would let "acl" match inside "clavicle".
COMPOUND_STEMS = ["riss", "rissbildung", "ruptur", "rupturen", "laesion", "lasion",
                  "scheur", "ruptuur", "letsel", "schade"]


def _compound_re(anatomy_terms):
    anatomy = sorted({fold(a) for a in anatomy_terms}, key=len, reverse=True)
    stems = sorted({fold(s) for s in COMPOUND_STEMS}, key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(a) for a in anatomy) + r")"
        r"(?:" + "|".join(re.escape(s) for s in stems) + r")(?!\w)"
    )


PRE_RE = _boundary_re(PREPOSITIVE)
POST_RE = _boundary_re(POSTPOSITIVE)
NORMAL_RE = _boundary_re(NORMALITY)
PSEUDO_RE = _boundary_re(PSEUDO)
HEDGE_RE = _boundary_re(HEDGE)
# "abnormal" contains "normal" - it must never count as a normality assertion.
ABNORMAL_RE = re.compile(r"(?<!\w)(?:anormal|abnormal|anormale|anomal)")


def negated_spans(sentence):
    """Character ranges of the sentence that sit under a negation."""
    pseudo = [(m.start(), m.end()) for m in PSEUDO_RE.finditer(sentence)]
    spans = []

    for match in PRE_RE.finditer(sentence):          # forward from the cue
        if any(a <= match.start() < b for a, b in pseudo):
            continue
        start = match.end()
        end = min(len(sentence), start + MAX_SCOPE)
        for terminator in TERMINATORS:
            position = sentence.find(terminator, start, end)
            if position != -1:
                end = min(end, position)
        spans.append((start, end))

    for match in POST_RE.finditer(sentence):         # BACKWARD from the cue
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
    if ABNORMAL_RE.search(sentence):
        return False
    return bool(NORMAL_RE.search(sentence))


def is_hedged(sentence):
    return bool(HEDGE_RE.search(sentence))


# =============================================================================
# VOCABULARY
#
# Built in the order these languages actually appear: English 38%, Spanish 21%,
# Turkish 12%, German 6%, Dutch 4%.
#
#   direct     the phrase alone means the finding is present ("joint effusion")
#   anatomy    names a structure ("medial meniscus", "medial femoral condyle")
#   pathology  names damage ("tear", "chondral defect")
#
# anatomy and pathology must appear in the SAME unit, so a tear reported in one
# sentence cannot attach to a structure the next sentence calls normal.
# =============================================================================

TEAR = ["\u03c1\u03b7\u03be\u03b7", "\u03c1\u03b7\u03be\u03b7\u03c3", "\u03c1\u03b7\u03be\u03b5\u03b9\u03c3",          # Greek
        "tear", "torn", "rupture", "ruptured", "disruption",
        "rotura", "ruptura", "desgarro", "lesion",
        "yirtik", "yirtigi", "rupturu", "ruptur",
        "riss", "rissbildung", "laesion",
        "scheur", "ruptuur", "gescheurd",
        "dechirure", "fissure", "rottura", "lacerazione"]

# A meniscal tear is often described without ever using the word. Signal
# reaching the joint surface IS the radiological definition.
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

# Osteoarthritis is damage plus a place, exactly like a meniscal tear. Looking
# for whole phrases such as "medial compartment osteoarthritis" found Medial OA
# in 0.7% of studies against 26% true, and Lateral OA in 0.1% against 19%.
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
CARTILAGE = CARTILAGE + [
    # Greek
    "\u03bf\u03c3\u03c4\u03b5\u03bf\u03c6\u03c5\u03c4\u03b1", "\u03bf\u03c3\u03c4\u03b5\u03bf\u03c6\u03c5\u03c4\u03bf", "\u03b5\u03c0\u03b9\u03c7\u03b5\u03b9\u03bb\u03b9\u03b1 \u03bf\u03c3\u03c4\u03b5\u03bf\u03c6\u03c5\u03c4\u03b1",
    "\u03b1\u03c1\u03b8\u03c1\u03b9\u03ba\u03bf\u03c5 \u03c7\u03bf\u03bd\u03b4\u03c1\u03bf\u03c5", "\u03b5\u03be\u03b1\u03bb\u03b5\u03b9\u03c8\u03b7 \u03c4\u03bf\u03c5 \u03b1\u03c1\u03b8\u03c1\u03b9\u03ba\u03bf\u03c5 \u03c7\u03bf\u03bd\u03b4\u03c1\u03bf\u03c5",
    "\u03b4\u03b9\u03b1\u03b2\u03c1\u03c9\u03c3\u03b7 \u03c4\u03bf\u03c5 \u03b1\u03c1\u03b8\u03c1\u03b9\u03ba\u03bf\u03c5 \u03c7\u03bf\u03bd\u03b4\u03c1\u03bf\u03c5", "\u03b5\u03ba\u03c6\u03c5\u03bb\u03b9\u03c3\u03c4\u03b9\u03ba\u03b7", "\u03b5\u03ba\u03c6\u03c5\u03bb\u03b9\u03c3\u03b7",
    # English terms the misses named
    "chondrosis", "chondral injury", "chondral lesion", "cartilage signal",
    "cartilage fibrillation", "incipient oa", "early degenerative",
    "kraakbeenlijden", "kraakbeenschade", "kraakbeenverdunning",
    "chondraal defect", "gewrichtsspleetversmalling",
    "fissuren", "deep fissures", "fissuring", "fibrillation",
    "eburnation", "bone on bone", "espesor total", "espesor parcial",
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
MEDIAL_SITE = MEDIAL_SITE + [
    "\u03b5\u03c3\u03c9 \u03b4\u03b9\u03b1\u03bc\u03b5\u03c1\u03b9\u03c3\u03bc\u03b1", "\u03b5\u03c3\u03c9 \u03bc\u03b7\u03c1\u03b9\u03b1\u03b9\u03bf \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf", "\u03b5\u03c3\u03c9 \u03ba\u03bd\u03b7\u03bc\u03b9\u03b1\u03b9\u03bf \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf",
    "\u03b5\u03c3\u03c9 \u03bc\u03b7\u03c1\u03b9\u03b1\u03b9\u03bf\u03c5 \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf\u03c5", "\u03b5\u03c3\u03c9 \u03ba\u03bd\u03b7\u03bc\u03b9\u03b1\u03b9\u03bf \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf",
    "platillo tibial medial", "platillo tibial interno",
    "zona de carga del condilo femoral medial", "condilo femoral interno",
    # "matig mediaal femorotibiaal kraakbeenlijden" - Dutch compartment naming
    "mediaal femorotibiaal", "mediale femorotibiaal", "mediale femorale condyl",
    "mediale femurcondyl", "dragende deel mediale", "mediale gewrichtsspleet",
    "medial femorotibial compartment", "medial weight bearing",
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
LATERAL_SITE = LATERAL_SITE + [
    "\u03b5\u03be\u03c9 \u03b4\u03b9\u03b1\u03bc\u03b5\u03c1\u03b9\u03c3\u03bc\u03b1", "\u03b5\u03be\u03c9 \u03bc\u03b7\u03c1\u03b9\u03b1\u03b9\u03bf \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf", "\u03b5\u03be\u03c9 \u03ba\u03bd\u03b7\u03bc\u03b9\u03b1\u03b9\u03bf \u03ba\u03bf\u03bd\u03b4\u03c5\u03bb\u03bf",
    "platillo tibial lateral", "platillo tibial externo",
    "zona de carga del condilo femoral lateral",
    "lateraal femorotibiaal", "laterale femorotibiaal", "laterale femorale condyl",
    "laterale femurcondyl", "dragende deel laterale", "laterale gewrichtsspleet",
    "lateral femorotibial compartment", "lateral weight bearing",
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
PATELLAR_SITE = PATELLAR_SITE + [
    "\u03b5\u03c0\u03b9\u03b3\u03bf\u03bd\u03b1\u03c4\u03b9\u03b4\u03b1", "\u03b5\u03c0\u03b9\u03b3\u03bf\u03bd\u03b1\u03c4\u03b9\u03b4\u03b9\u03ba\u03bf\u03bc\u03b7\u03c1\u03b9\u03b1\u03b9\u03b1", "\u03c0\u03c1\u03bf\u03c3\u03b8\u03b9\u03bf \u03b4\u03b9\u03b1\u03bc\u03b5\u03c1\u03b9\u03c3\u03bc\u03b1",
    "de la rotula", "region central de la rotula", "faceta rotuliana",
    "retropatellaire", "patellofemorale gewricht", "patellofemoraal",
    "patellofemoral compartment", "trochlear cartilage",
]

# One word meaning all three compartments. "Bicompartmental" is deliberately
# absent: it does not say WHICH two, and guessing a compartment manufactures
# false positives.
TRICOMPARTMENTAL = [
    "all three compartments", "three compartments", "all 3 compartments",
    "tricompartmental", "tricompartmentaal", "tricompartimental",
    "trikompartmental", "three compartment", "global degenerative",
    "pangonarthrose", "gonartrosis tricompartimental",
]

VOCAB = {
    "ACL": {
        "anatomy": ["anterior cruciate ligament", "acl",
                    "ligamento cruzado anterior", "lca",
                    "on capraz bag", "oca",
                    "vorderes kreuzband", "vkb", "kreuzband", "kreuzbander",
                    "voorste kruisband", "vkb",
                    "ligament croise anterieur", "legamento crociato anteriore",
                    "\u03c0\u03c1\u03bf\u03c3\u03b8\u03b9\u03bf \u03c7\u03b9\u03b1\u03c3\u03c4\u03bf", "\u03c0\u03c1\u03bf\u03c3\u03b8\u03b9\u03bf\u03c3 \u03c7\u03b9\u03b1\u03c3\u03c4\u03bf\u03c3", "\u03c7\u03b9\u03b1\u03c3\u03c4\u03bf\u03b9 \u03c3\u03c5\u03bd\u03b4\u03b5\u03c3\u03bc\u03bf\u03b9"],
        "pathology": TEAR + ["sprain", "esguince", "zerrung"],
    },
    "MCL": {
        "anatomy": ["medial collateral ligament", "mcl",
                    "ligamento colateral medial", "ligamento lateral interno", "lli",
                    "medial kollateral ligaman", "ic yan bag",
                    "innenband", "mediales kollateralband",
                    "mediale collaterale band",
                    "ligament collateral medial", "legamento collaterale mediale",
                    "\u03b5\u03c3\u03c9 \u03c0\u03bb\u03b1\u03b3\u03b9\u03bf \u03c3\u03c5\u03bd\u03b4\u03b5\u03c3\u03bc\u03bf", "\u03b5\u03c3\u03c9 \u03c0\u03bb\u03b1\u03b3\u03b9\u03bf\u03c3 \u03c3\u03c5\u03bd\u03b4\u03b5\u03c3\u03bc\u03bf\u03c3"],
        "pathology": TEAR + ["sprain", "esguince"],
    },
    "Medial Meniscus": {
        "anatomy": ["medial meniscus", "medial menisci",
                    "menisco medial", "menisco interno",
                    "medial menisk", "medial meniskus", "ic menisk",
                    "innenmeniskus", "medialer meniskus",
                    "mediale meniscus", "binnenmeniscus",
                    "menisque interne", "menisque medial", "menisco mediale",
                    "\u03b5\u03c3\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf", "\u03b5\u03c3\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf\u03c5", "\u03b5\u03c3\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf\u03c3"],
        "pathology": TEAR,
    },
    "Lateral Meniscus": {
        "anatomy": ["lateral meniscus", "lateral menisci",
                    "menisco lateral", "menisco externo",
                    "lateral menisk", "lateral meniskus", "dis menisk",
                    "aussenmeniskus", "lateraler meniskus",
                    "laterale meniscus", "buitenmeniscus",
                    "menisque externe", "menisco laterale",
                    "\u03b5\u03be\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf", "\u03b5\u03be\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf\u03c5", "\u03b5\u03be\u03c9 \u03bc\u03b7\u03bd\u03b9\u03c3\u03ba\u03bf\u03c3"],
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
                   "epanchement articulaire", "epanchement", "versamento articolare",
                   "\u03c3\u03c5\u03bb\u03bb\u03bf\u03b3\u03b7 \u03c5\u03b3\u03c1\u03bf\u03c5", "\u03b1\u03c1\u03b8\u03c1\u03b9\u03ba\u03bf \u03c5\u03b3\u03c1\u03bf", "\u03c5\u03b4\u03c1\u03b1\u03c1\u03b8\u03c1\u03c9\u03c3\u03b7",
                   # "diz eklemi icerisinde yaygin sivi artisi"
                   "sivi artisi", "yaygin sivi", "eklem ici sivi"],
    },
    "Synovitis": {
        "direct": ["synovitis", "synovial thickening", "synovial proliferation",
                   "sinovitis", "engrosamiento sinovial",
                   "sinovit", "sinoviyal kalinlasma",
                   "synovialitis", "synovialisverdickung",
                   "synovitis", "synoviale verdikking",
                   "synovite", "sinovite", "\u03c5\u03bc\u03b5\u03bd\u03b9\u03c4\u03b9\u03b4\u03b1",
                   # Not one of the missed reports used the word "synovitis".
                   # They described Hoffa fat pad impingement, plicae and
                   # capsular change instead.
                   "hoffa", "hoffa fat pad", "fat pad impingement",
                   "infrapatellar fat pad edema", "fat pad oedema",
                   "almohadilla grasa", "pinzamiento de la almohadilla grasa",
                   "sindrome de hoffa", "hoffitis",
                   "synovial plica", "plica sinovial", "medial plica",
                   "capsular thickening", "joint capsule thickening",
                   "engrosamiento capsular", "synovial reaction",
                   "hoffa-kastert", "kapselverdickung",
                   # "infrapatellar yag yastikciginda odematoz gorunum"
                   "infrapatellar yag yastikcigi", "yag yastikcigi", "hoffa yag"],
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
                   "contusion osseuse", "oedeme osseux", "contusione ossea",
                   "\u03bf\u03c3\u03c4\u03b5\u03bf\u03bc\u03c5\u03b5\u03bb\u03b9\u03ba\u03bf \u03bf\u03b9\u03b4\u03b7\u03bc\u03b1", "\u03bf\u03b9\u03b4\u03b7\u03bc\u03b1 \u03bc\u03c5\u03b5\u03bb\u03bf\u03c5"],
    },
    "Fracture": {
        "direct": ["fracture", "fracture line", "fractured",
                   "fractura", "trazo de fractura",
                   "kirik", "fraktur", "kirik hatti",
                   "frakturlinie",
                   "fractuur", "breuk",
                   "trait de fracture", "frattura", "\u03ba\u03b1\u03c4\u03b1\u03b3\u03bc\u03b1",
                   "insufficiency fracture", "insufficient fracture",
                   "stress fracture", "avulsion fracture"],
    },
}
# Osteoarthritis rebuilt as anatomy + pathology.
for _oa, _site in (("Medial OA", MEDIAL_SITE),
                   ("Lateral OA", LATERAL_SITE),
                   ("PF OA", PATELLAR_SITE)):
    VOCAB[_oa]["anatomy"] = _site
    VOCAB[_oa]["pathology"] = CARTILAGE
    VOCAB[_oa]["direct"] = VOCAB[_oa].get("direct", []) + TRICOMPARTMENTAL

for _meniscus in ("Medial Meniscus", "Lateral Meniscus"):
    VOCAB[_meniscus]["pathology"] = VOCAB[_meniscus]["pathology"] + SURFACE_SIGNAL

# =============================================================================
# CONTEXT SUPPRESSION
#
# Every one of the Contusion false positives had the same shape. The phrase
# matched, but the marrow oedema belonged to something else:
#
#   "full thickness cartilage loss ... with subchondral cyst"   -> OA
#   "insufficient fracture of medial femoral condyl with
#    adjacent bone marrow oedema"                               -> fracture
#   "bone contusion with neglected fracture line"               -> fracture
#
# Bone marrow oedema is a CONTUSION only when it stands alone. Beside
# osteoarthritis or a fracture it is part of that finding, and the ground
# truth labels it that way - even where the report says "bone contusion"
# outright. So a match is suppressed when the same unit also asserts one of
# those.
#
# This is a claim about how RSNA labelled, drawn from five of five examples.
# If Contusion precision does not rise next run, the claim was wrong.
# =============================================================================
SUPPRESSED_BY = {
    "Contusion": _boundary_re(
        CARTILAGE + VOCAB["Fracture"]["direct"] + ["fracture line", "subchondral"]
    ),
}

# =============================================================================
# HYPOTHESES ABOUT HOW THE LABELS WERE MADE
#
# Each is a claim about RSNA's labelling convention, suggested by a handful of
# examples. A handful is not enough to change 4,407 labels on, so each one is
# OFF by default and gets TESTED against all 58 labelled studies at the end of
# the run. Only the ones the data supports get switched on next round.
#
#   synovitis_from_effusion    radiologists describe the fluid, not the
#                              inflammation: every readable Synovitis miss
#                              mentions an effusion and none says "synovitis"
#
#   mild_contusion_suppressed  "discreto edema oseo", "tiny bone bruise",
#                              "ήπιο οστεομυελικό οίδημα": trace oedema was in
#                              3 of 5 Contusion false positives
#
#   trace_effusion_suppressed  a small "physiologic" amount of joint fluid is
#                              normal. Raised rounds ago and never tested.
# =============================================================================
FLAGS = {
    "synovitis_from_effusion": False,
    "mild_contusion_suppressed": False,
    "trace_effusion_suppressed": False,
}

MILD = _boundary_re([
    "tiny", "small", "mild", "minimal", "minor", "trace", "subtle", "slight",
    "physiologic", "physiological", "discrete",
    "discreto", "discreta", "leve", "minimo", "minima", "pequeno", "pequena",
    "fisiologico", "fisiologica",
    "hafif", "minimal", "az miktarda", "fizyolojik",
    "gering", "geringer", "geringes", "diskret", "diskreter", "minimaler",
    "gering", "physiologisch", "physiologischer",
    "gering", "klein", "kleine", "beperkt", "fysiologisch",
    "\u03b7\u03c0\u03b9\u03bf", "\u03b7\u03c0\u03b9\u03b1", "\u03bc\u03bf\u03bb\u03b9\u03c3", "\u03bc\u03b9\u03ba\u03c1\u03bf", "\u03bc\u03b9\u03ba\u03c1\u03b7",
])
QUALIFIER_FLAG = {
    "Contusion": "mild_contusion_suppressed",
    "Effusion": "trace_effusion_suppressed",
}
QUALIFIER_REACH = 40  # characters before the match in which a size word counts


def _qualified_as_mild(sentence, start):
    return bool(MILD.search(sentence, max(0, start - QUALIFIER_REACH), start))


COMPILED = {}
for _finding, _kinds in VOCAB.items():
    COMPILED[_finding] = {}
    for _kind, _terms in _kinds.items():
        # Anatomy AND direct terms tolerate suffixes; damage words stay strict.
        #
        # Direct terms were strict until round 7, when the Turkish
        # "yag yastikciginda" (in the fat pad) failed to match "yag yastikcigi"
        # (fat pad). It was the THIRD time Turkish morphology broke a pattern -
        # after the condyle suffix and the German adjective - each time in a
        # different kind of term. The fix belongs in one place, applied to every
        # kind of term that names a thing, rather than patched phrase by phrase.
        #
        # Damage words stay strict on purpose: "tear" must not become "tearing".
        COMPILED[_finding][_kind] = (
            _suffix_tolerant_re(_terms) if _kind in ("anatomy", "direct")
            else _boundary_re(_terms)
        )
    if "anatomy" in _kinds:
        COMPILED[_finding]["compound"] = _compound_re(_kinds["anatomy"])


# =============================================================================
# SECTIONS AND HEADINGS
#
# Only 46% of reports carry a "Findings:" header, so one can never be required.
# Headers are used for two things only:
#
#   EXCLUDE   drop the referring question and the scan protocol. A clinician
#             asking "meniscal tear?" is not a finding, and reading it as one
#             labels a tear the radiologist never described.
#
#   ATTACH    a structured report writes the compartment as a heading and the
#             damage on the line beneath:
#
#                 Lateral compartment (meniscus, ligament, cartilage):
#                 - moderate chondral thinning with deep fissures
#
#             Matching inside one sentence can never join those two, so that
#             whole report style was invisible. Headings are glued onto the
#             following lines, bounded so one heading cannot claim the rest of
#             the document.
# =============================================================================

EXCLUDE_HEADERS = ["indicacion", "motivo", "antecedentes", "historia clinica",
                   "antecedentes clinicos", "tecnica", "protocolo", "secuencias",
                   "klinische inlichtingen", "vraagstelling",
                   "diagnostische vraagstelling", "diagnostische vraagstellling",
                   "scanprotocol", "indicatie", "anamnese",
                   "clinical history", "clinical information", "history", "indication",
                   "technique", "protocol", "reason for exam", "clinical question",
                   "comparison", "exam type", "exam date and time",
                   "fragestellung", "klinik", "technik",
                   "tetkik protokolu", "klinik bilgi", "endikasyon",
                   "renseignements cliniques"]

HEADER_RE = re.compile(r"(?:^|\n)\s*([a-z][a-z \-/]{2,40}?)\s*:", re.MULTILINE)
EXCLUDE_SET = {fold(h) for h in EXCLUDE_HEADERS}

HEADING_MAX_CHARS = 90
HEADING_REACH = 3


def readable_text(report):
    """Drop only the sections we are certain are not findings."""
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


def pairing_units(report):
    """Sentences, with any short preceding heading prepended."""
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
# THE EXTRACTOR
# =============================================================================

def extract(report):
    """Return {finding: (label, basis)} where label is 1, 0 or None.

    basis explains the verdict, which matters when debugging:
      asserted        a damage phrase was found, not negated
      hedged          same, but the report qualified it ("possible", "likely")
      denied          the report explicitly said no, or called it normal
      mentioned_only  the structure was named, no damage word matched.
                      This is the signature of a VOCABULARY GAP.
      absent          nothing about it appears at all
      no_text         the report has no readable findings
    """
    parts = pairing_units(report or "")
    if not parts:
        return {f: (None, "no_text") for f in LABELS}

    out = {}
    for finding in LABELS:
        patterns = COMPILED[finding]
        positive = negative = mentioned = hedged = suppressed = False
        qualifier_on = FLAGS.get(QUALIFIER_FLAG.get(finding, ""), False)

        for sentence in parts:
            normal_here = asserts_normal(sentence)

            suppressor = SUPPRESSED_BY.get(finding)
            suppressed_here = bool(suppressor and suppressor.search(sentence))

            for kind in ("direct", "compound"):
                if kind not in patterns:
                    continue
                for match in patterns[kind].finditer(sentence):
                    mentioned = True
                    if suppressed_here:
                        # Belongs to a co-reported finding, not this one.
                        suppressed = True
                        continue
                    if qualifier_on and _qualified_as_mild(sentence, match.start()):
                        suppressed = True
                        continue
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
                    # The damage word carries the polarity, not the structure:
                    # "menisco lateral ... sin signos de rotura" names the
                    # meniscus plainly while denying the tear.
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
        elif suppressed:
            # Kept apart from mentioned_only on purpose. mentioned_only means
            # "vocabulary gap"; a suppressed match is the opposite - the words
            # were found and deliberately set aside. Mixing them made last
            # round's gap count report 500 Contusion "gaps" that were not.
            out[finding] = (0, "suppressed")
        elif mentioned:
            out[finding] = (0, "mentioned_only")
        else:
            out[finding] = (0, "absent")

    if (FLAGS["synovitis_from_effusion"]
            and out["Effusion"][0] == 1 and out["Synovitis"][0] != 1):
        out["Synovitis"] = (1, "implied_by_effusion")
    return out


def explain(report, finding):
    """Every phrase that fired, with its verdict. Debugging beats guessing."""
    out = []
    for sentence in pairing_units(report or ""):
        normal_here = asserts_normal(sentence)
        for kind, pattern in COMPILED[finding].items():
            for match in pattern.finditer(sentence):
                if is_negated(sentence, match.start(), match.end()):
                    verdict = "negated"
                elif kind in ("direct", "compound"):
                    verdict = "NORMAL -> negative" if normal_here else "POSITIVE"
                else:
                    verdict = kind
                out.append((match.group(0), kind, verdict, sentence[:110]))
    return out


# =============================================================================
# RUN
# =============================================================================

print(SCRIPT_VERSION)   # if this is not the version you expect, reload github.dev
COMP = find_competition_dir()
train = pd.read_csv(COMP / "train.csv")
print(f"reading {len(train)} reports...\n")

records = []
for _, row in train.iterrows():
    result = extract(row["Report"])
    record = {ID: row[ID]}
    for finding in LABELS:
        record[finding] = result[finding][0]
        record[f"{finding}__basis"] = result[finding][1]
    records.append(record)

derived = pd.DataFrame(records)
derived.to_csv("/kaggle/working/labels_from_reports.csv", index=False)


# =============================================================================
# SCORE against the 58
# =============================================================================

merged = train[[ID] + LABELS].merge(derived[[ID] + LABELS], on=ID,
                                    suffixes=("_true", "_pred"))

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
    rows.append({"finding": finding, "n": len(pair), "pos": int((y_true == 1).sum()),
                 "tp": tp, "fp": fp, "fn": fn,
                 "precision": precision, "recall": recall, "f1": f1})
score = pd.DataFrame(rows)

print("=" * 82)
print("  AGREEMENT WITH THE 58 REAL LABELS")
print("=" * 82)
print(f"  {'finding':18} {'n':>3} {'pos':>4} {'TP':>4} {'FP':>4} {'FN':>4} "
      f"{'prec':>6} {'recall':>7} {'F1':>6}   extracted")
for _, row in score.iterrows():
    def show(v):
        return "   -- " if np.isnan(v) else f"{v:6.2f}"
    rate = (derived[row.finding] == 1).mean()
    print(f"  {row.finding:18} {row.n:>3} {row.pos:>4} {row.tp:>4} {row.fp:>4} {row.fn:>4} "
          f"{show(row.precision)} {show(row.recall):>7} {show(row.f1)}   {rate:>6.1%}")

# A finding that found nothing scores 0, not undefined. Undefined drops it from
# the mean and lets a broken extractor look fine.
macro = score["f1"].fillna(0.0).mean()
print()
print(f"  TP {int(score.tp.sum())}   FP {int(score.fp.sum())}   FN {int(score.fn.sum())}")
print(f"  macro F1 {macro:.3f}   (over all 12 findings; a finding that found nothing counts as 0)")

# Only interesting where there WAS something to find.
blind = score[(score.tp == 0) & (score.pos > 0)]
if not blind.empty:
    print("\n  FOUND NOTHING AT ALL:")
    for _, row in blind.iterrows():
        print(f"    {row.finding:18} {int(row.fn)} missed of {int(row.pos)} true positives")
print()

basis_gap = {f: int((derived[f"{f}__basis"] == "mentioned_only").sum()) for f in LABELS}
print("  VOCABULARY GAPS - structure named but no damage word matched:")
for finding, count in sorted(basis_gap.items(), key=lambda kv: -kv[1])[:5]:
    if count:
        print(f"    {finding:18} {count:>5} studies ({count/len(derived):>5.1%})")
print()


# =============================================================================
# DIAGNOSTICS - read the mistakes, do not theorise about them
# =============================================================================

def show_misses(finding, limit=6, chars=700):
    """Report text for studies the truth calls positive and we called negative."""
    labelled = train[train[finding].notna()]
    misses = [r for _, r in labelled.iterrows()
              if r[finding] == 1 and extract(r["Report"])[finding][0] != 1]
    print("=" * 82)
    print(f"  {finding}: {len(misses)} MISSED of {int(labelled[finding].sum())} true positives")
    print("=" * 82)
    for row in misses[:limit]:
        text = " ".join(str(row["Report"]).split())
        print(f"\n--- ...{row[ID][-8:]} " + "-" * 50)
        print(f"  {text[:chars]}")
    print()


def show_false_positives(finding, limit=5):
    """The exact phrase that caused each wrong positive."""
    labelled = train[train[finding].notna()]
    wrong = [r for _, r in labelled.iterrows()
             if r[finding] == 0 and extract(r["Report"])[finding][0] == 1]
    print("=" * 82)
    print(f"  {finding}: {len(wrong)} FALSE POSITIVES - the phrase behind each")
    print("=" * 82)
    for row in wrong[:limit]:
        print(f"\n--- ...{row[ID][-8:]} " + "-" * 50)
        for term, kind, verdict, context in explain(row["Report"], finding):
            if verdict in ("POSITIVE", "pathology"):
                print(f"  matched '{term}' [{kind}]")
                print(f"     ...{context}...")
    print()


# =============================================================================
# TEST THE HYPOTHESES - against all 58, not against the handful that suggested them
#
# A hypothesis drawn from six examples, then checked against the same six, will
# always look right. So each one is checked against every labelled study, and
# the verdict is printed with the raw counts beside it.
#
# One caution that applies to everything in this file: the 58 labelled studies
# are BOTH what we tune against AND what we measure with. After seven rounds of
# tuning, the score above is optimistic. That is acceptable here because the 58
# are the only statement of how RSNA defined each finding - but it means a rule
# should be adopted only when it has a clinical reason, not merely a higher
# number. A rule that fits three examples and has no mechanism is noise.
# =============================================================================

labelled = train[train[LABELS].notna().any(axis=1)].reset_index(drop=True)


def evaluate(finding):
    """TP/FP/FN/F1 for one finding on the labelled studies, current FLAGS."""
    tp = fp = fn = 0
    for _, row in labelled.iterrows():
        truth = row[finding]
        predicted = extract(row["Report"])[finding][0]
        if pd.isna(truth) or predicted is None:
            continue
        tp += int(truth == 1 and predicted == 1)
        fp += int(truth == 0 and predicted == 1)
        fn += int(truth == 1 and predicted == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1}


# --- the direct evidence for synovitis_from_effusion ------------------------
# If Synovitis really rides on Effusion in RSNA's labels, it shows up here in
# the ground truth itself, before any extractor is involved.
eff = labelled["Effusion"]
syn = labelled["Synovitis"]
both = int(((eff == 1) & (syn == 1)).sum())
eff_only = int(((eff == 1) & (syn == 0)).sum())
syn_only = int(((eff == 0) & (syn == 1)).sum())
neither = int(((eff == 0) & (syn == 0)).sum())

print("=" * 82)
print("  GROUND TRUTH: how often do Effusion and Synovitis appear together?")
print("=" * 82)
print(f"                     Synovitis=1   Synovitis=0")
print(f"    Effusion=1      {both:>10}   {eff_only:>11}")
print(f"    Effusion=0      {syn_only:>10}   {neither:>11}")
if both + eff_only:
    print(f"\n    P(Synovitis | Effusion)    = {both / (both + eff_only):.2f}")
if syn_only + neither:
    print(f"    P(Synovitis | no Effusion) = {syn_only / (syn_only + neither):.2f}")
print("    A large gap between those two means one label is strongly tied to the other.")
print()

# --- which labels travel together, in general -------------------------------
pairs = []
for i, a in enumerate(LABELS):
    for b in LABELS[i + 1:]:
        x = labelled[a].to_numpy(dtype=float)
        y = labelled[b].to_numpy(dtype=float)
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() > 5 and x[mask].std() > 0 and y[mask].std() > 0:
            pairs.append((np.corrcoef(x[mask], y[mask])[0, 1], a, b))
print("  Labels that travel together most in the ground truth (correlation):")
for r, a, b in sorted(pairs, reverse=True)[:6]:
    print(f"    {r:+.2f}   {a} & {b}")
print()

# --- the A/B test ------------------------------------------------------------
HYPOTHESES = [
    ("synovitis_from_effusion", "Synovitis"),
    ("mild_contusion_suppressed", "Contusion"),
    ("trace_effusion_suppressed", "Effusion"),
]

print("=" * 82)
print("  HYPOTHESIS TESTS  (each switched on alone, scored on all 58)")
print("=" * 82)
print(f"  {'hypothesis':28} {'finding':10} {'TP':>7} {'FP':>7} {'FN':>7} {'F1':>13}  verdict")
for flag, finding in HYPOTHESES:
    base = evaluate(finding)
    FLAGS[flag] = True
    test = evaluate(finding)
    FLAGS[flag] = False

    # The verdict is driven by NET STUDIES CORRECTED: true positives gained
    # plus false positives removed. It was driven by F1 at first, and that was
    # wrong - F1 is 0 whenever TP is 0, so a hypothesis that removed fourteen
    # false positives and touched no true ones scored 0.00 -> 0.00 and was
    # called "inconclusive". A test that cannot see an obvious improvement is
    # not a test. F1 stays as a guard against a gain that costs more than it
    # buys.
    net = (test["tp"] - base["tp"]) - (test["fp"] - base["fp"])
    delta = test["f1"] - base["f1"]
    if net >= 2 and delta > -0.01:
        verdict = f"SUPPORTED   (+{net} studies)"
    elif net <= -2 or delta <= -0.03:
        verdict = f"CONTRADICTED ({net:+d} studies)"
    else:
        verdict = f"inconclusive ({net:+d})"
    print(f"  {flag:28} {finding:10} "
          f"{base['tp']:>3}->{test['tp']:<3} {base['fp']:>3}->{test['fp']:<3} "
          f"{base['fn']:>3}->{test['fn']:<3} {base['f1']:>5.2f} -> {test['f1']:.2f}  {verdict}")
print("""
  SUPPORTED     at least two more studies come out right, and F1 does not fall
  CONTRADICTED  at least two more studies come out WRONG - not what I guessed
  inconclusive  a difference of one study either way is noise at n=58

  Nothing here changes the saved labels. Paste this table back and we switch
  on only what is supported AND makes clinical sense.
""")


# =============================================================================
# READ NEXT
#
# Effusion has 12 false positives and they have never once been read. The
# trace-effusion hypothesis above is a guess about them; this is the evidence.
# Medial Meniscus has 11 misses, also never read - it is the most common knee
# finding there is, so every miss there costs a lot of training signal.
# =============================================================================

show_false_positives("Effusion")
show_misses("Medial Meniscus")

print("=" * 82)
print("""
Labels saved to /kaggle/working/labels_from_reports.csv

Paste back: the agreement table, the GROUND TRUTH box, the HYPOTHESIS TESTS
table, and the two evidence sections.
""")
