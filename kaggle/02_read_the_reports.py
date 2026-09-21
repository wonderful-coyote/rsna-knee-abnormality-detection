# =============================================================================
# 02 - READ THE REPORTS
#
# Paste this whole file into ONE cell of a new Kaggle notebook and run it.
#
# Kaggle settings:
#   Accelerator : None (CPU)
#   Internet    : off
#   + Add Input : the competition
#
# WHY THIS COMES BEFORE WRITING ANY EXTRACTOR
#
# Script 01 showed that 4,349 of 4,407 studies have no labels, only a report.
# Those reports are our only source of training labels. To pull labels out of
# them we need a vocabulary of medical phrases - in every language present.
#
# We do not yet know which languages are present, or in what proportion.
# Writing a Spanish vocabulary is a day's work; writing it for a language that
# turns out to be 11 reports is a day wasted. So: measure first, build second.
#
# That is a habit worth keeping. Measure the thing before you optimise it.
#
# Runtime: about 1 minute. Nothing is downloaded, nothing is written.
# =============================================================================

import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)


def find_competition_dir(root=Path("/kaggle/input")):
    for candidate in root.rglob("train.csv"):
        return candidate.parent
    raise FileNotFoundError("No train.csv under /kaggle/input. Use '+ Add Input'.")


COMP = find_competition_dir()
train = pd.read_csv(COMP / "train.csv")
reports = train["Report"].fillna("")
print(f"{len(train)} studies, {int((reports.str.strip() != '').sum())} with report text\n")


# -----------------------------------------------------------------------------
# A small helper we will reuse everywhere.
#
# Reports are inconsistently accented: the same word appears as "señal" and
# "senal" depending on the keyboard the radiologist used. Folding accents means
# one pattern matches both. We also lowercase, so "Rotura" and "rotura" match.
# -----------------------------------------------------------------------------
def fold(text):
    """Lowercase and strip accents: 'Señal' -> 'senal'."""
    decomposed = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


# -----------------------------------------------------------------------------
# STEP 1 - WHICH LANGUAGES ARE THESE?
#
# There is no internet, so no language-detection library. We use a transparent
# heuristic instead: count short, extremely common words that are distinctive
# to one language ("het" is Dutch, "der" is German, "que" is Spanish).
#
# This is deliberately simple and you can read every rule. It is NOT accurate
# enough to trust per-report - we only need it to answer "roughly how much of
# each language is there", which is a much easier question.
#
# When the top two languages score close together we report "unclear" rather
# than guessing. Knowing what you do not know is worth more than a tidy number.
# -----------------------------------------------------------------------------
MARKERS = {
    "spanish":    ["que", "del", "los", "las", "con", "sin", "por", "una", "se",
                   "hallazgos", "rodilla", "menisco", "derrame", "rotura", "impresion"],
    "portuguese": ["dos", "das", "nao", "com", "sem", "uma", "achados", "joelho",
                   "derrame", "rotura"],
    "dutch":      ["het", "een", "van", "geen", "met", "niet", "bij", "voor", "wordt",
                   "bevindingen", "knie", "meniscus", "geen"],
    "english":    ["the", "and", "with", "there", "was", "were", "findings",
                   "impression", "knee", "joint", "tear"],
    "german":     ["der", "die", "das", "und", "kein", "keine", "ohne", "bei", "eine",
                   "befund", "knie", "meniskus", "erguss"],
    "french":     ["les", "des", "une", "avec", "sans", "pas", "dans", "est",
                   "genou", "menisque", "epanchement"],
    "italian":    ["del", "della", "con", "senza", "non", "nel", "una", "sono",
                   "ginocchio", "menisco", "versamento"],
    "turkish":    ["ve", "ile", "yok", "var", "bir", "bulgular", "diz", "mevcut",
                   "izlenmektedir", "saptanmadi"],
    "polish":     ["nie", "oraz", "bez", "jest", "sie", "kolano", "staw", "wysiek"],
    "swedish":    ["och", "med", "utan", "inte", "finns", "kna", "fynd"],
}

# Weight the medical words higher: "con" appears in Spanish and Italian, but
# "menisco" plus "derrame" together is a much stronger signal than either alone.
WORD_RE = re.compile(r"[a-z]+")


def detect_language(text):
    """Return (language, confidence). confidence is the winner's share of votes."""
    words = Counter(WORD_RE.findall(fold(text)))
    if not words:
        return "empty", 0.0

    scores = {}
    for language, markers in MARKERS.items():
        scores[language] = sum(words.get(marker, 0) for marker in markers)

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    runner_up_score = ranked[1][1]

    total = sum(scores.values())
    if total == 0:
        return "unknown", 0.0
    # Too close to call: the two leaders are within 20% of each other.
    if runner_up_score > 0.8 * best_score:
        return "unclear", best_score / total
    return best, best_score / total


languages = reports.apply(lambda t: detect_language(t)[0])
confidence = reports.apply(lambda t: detect_language(t)[1])

print("=" * 70)
print("  LANGUAGE MIX (heuristic - treat as approximate)")
print("=" * 70)
counts = languages.value_counts()
for language, count in counts.items():
    bar = "#" * int(60 * count / counts.max())
    print(f"  {language:12} {count:>5}  {count/len(reports):>5.1%}  {bar}")
print()
print(f"median confidence where a language was picked: {confidence[confidence > 0].median():.2f}")
print()

# The practical question this answers.
covered = counts.head(3).sum()
print(f"Top 3 languages cover {covered} of {len(reports)} reports ({covered/len(reports):.0%}).")
print("Those are the ones worth building vocabulary for first.\n")


# -----------------------------------------------------------------------------
# STEP 2 - HOW LONG ARE THEY, AND ARE ANY UNUSABLE?
#
# A report with no findings text cannot produce labels. It is important to
# count these rather than let them silently become "no findings present",
# which would teach a model that those knees are healthy.
# -----------------------------------------------------------------------------
lengths = reports.str.len()
print("=" * 70)
print("  REPORT LENGTH (characters)")
print("=" * 70)
for q in (0.05, 0.25, 0.5, 0.75, 0.95):
    print(f"  {q:>5.0%} of reports are shorter than {int(lengths.quantile(q)):>6}")
print(f"  shortest {int(lengths.min())}, longest {int(lengths.max())}")
very_short = int((lengths < 80).sum())
print(f"\n  {very_short} reports are under 80 characters ({very_short/len(reports):.1%})")
print("  Those are candidates for 'cannot extract anything' rather than 'all negative'.\n")


# -----------------------------------------------------------------------------
# STEP 3 - DO THEY HAVE SECTIONS?
#
# This matters more than it looks. A radiology report often opens with the
# REFERRING QUESTION - what the clinician suspected - before saying what was
# actually seen. If we read the whole document, a report asking "meniscal
# tear?" that then finds nothing would be labelled as a meniscal tear.
#
# So we need to know: can we reliably find where the findings start?
# -----------------------------------------------------------------------------
SECTION_WORDS = {
    "findings":   ["hallazgos", "resultados", "bevindingen", "findings", "befund",
                   "reperti", "achados", "bulgular", "descripcion"],
    "impression": ["impresion", "conclusion", "conclusie", "impression", "beurteilung",
                   "sonuc", "diagnostico"],
    "indication": ["indicacion", "klinische inlichtingen", "vraagstelling", "anamnese",
                   "clinical", "fragestellung", "motivo", "antecedentes", "tecnica",
                   "scanprotocol", "protocolo"],
}

print("=" * 70)
print("  SECTION HEADERS PRESENT")
print("=" * 70)
folded = reports.apply(fold)
for role, words in SECTION_WORDS.items():
    # A header is a word followed by a colon.
    pattern = "|".join(re.escape(w) + r"\s*:" for w in words)
    hits = folded.str.contains(pattern, regex=True, na=False)
    print(f"  {role:12} {int(hits.sum()):>5}  ({hits.mean():>5.1%} of reports)")

has_findings_header = folded.str.contains(
    "|".join(re.escape(w) + r"\s*:" for w in SECTION_WORDS["findings"]), regex=True, na=False
)
print(f"\n  {int((~has_findings_header).sum())} reports have NO findings header.")
print("  Those are probably a bare paragraph of findings, which is fine -")
print("  but it means we cannot REQUIRE a header when we extract.\n")


# -----------------------------------------------------------------------------
# STEP 4 - HOW OFTEN DO THEY SAY "NO"?
#
# This is the number that decides whether a simple keyword search can work.
#
# Radiologists state absences explicitly: "no tear", "sin signos de rotura".
# If most reports contain negation, then searching for the word "tear" will
# match just as many NEGATIVE reports as positive ones, and a keyword approach
# gets roughly half its answers backwards.
# -----------------------------------------------------------------------------
NEGATION_WORDS = [
    "sin", "no hay", "ausencia", "no se observa",          # es
    "geen", "zonder", "niet",                              # nl
    " no ", "without", "absence", "negative for",          # en
    "kein", "keine", "ohne",                               # de
    "sans", "pas de", "absence de",                        # fr
    "senza", "assenza",                                    # it
    "sem",                                                 # pt
    "yok", "saptanmadi", "izlenmedi",                      # tr
]
negation_pattern = "|".join(re.escape(w) for w in NEGATION_WORDS)
has_negation = folded.str.contains(negation_pattern, regex=True, na=False)

print("=" * 70)
print("  NEGATION")
print("=" * 70)
print(f"  {int(has_negation.sum())} of {len(reports)} reports contain a negation word "
      f"({has_negation.mean():.0%})")
print()
print("  If that number is high, plain keyword matching WILL fail: the words")
print("  naming a finding appear just as often in reports that rule it out.")
print("  Handling negation is the whole difficulty of the next script.\n")


# -----------------------------------------------------------------------------
# STEP 5 - LOOK AT ONE REPORT PER LANGUAGE
#
# Numbers only take you so far. Read these.
# -----------------------------------------------------------------------------
print("=" * 70)
print("  SAMPLES")
print("=" * 70)
for language in counts.head(5).index:
    if language in ("empty", "unknown"):
        continue
    sample = reports[languages == language]
    sample = sample[sample.str.len().between(200, 900)]
    if sample.empty:
        sample = reports[languages == language]
    if sample.empty:
        continue
    print(f"\n--- {language.upper()} ({counts[language]} reports) " + "-" * 30)
    print(sample.iloc[0][:700])
print()


# -----------------------------------------------------------------------------
# STEP 6 - A PICTURE OF THE MIX
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

top = counts.head(8)
axes[0].barh(range(len(top)), top.values, color="#4C78A8")
axes[0].set_yticks(range(len(top)))
axes[0].set_yticklabels(top.index)
axes[0].invert_yaxis()
axes[0].set_xlabel("reports")
axes[0].set_title("Language mix (heuristic)")
for i, v in enumerate(top.values):
    axes[0].text(v, i, f" {v}", va="center", fontsize=9)

axes[1].hist(lengths.clip(upper=3000), bins=60, color="#4C78A8")
axes[1].set_xlabel("report length (characters, clipped at 3000)")
axes[1].set_ylabel("reports")
axes[1].set_title("Report length")

plt.tight_layout()
plt.show()


# -----------------------------------------------------------------------------
# STEP 7 - WHAT TO DO WITH THIS
# -----------------------------------------------------------------------------
print("=" * 70)
print("  WHAT THIS TELLS US")
print("=" * 70)
print(f"""
1. Build vocabulary for the top languages first. The top 3 cover {covered/len(reports):.0%}
   of reports; anything below a few percent can wait.

2. {int(has_negation.sum())} reports ({has_negation.mean():.0%}) contain a negation word. Keyword
   matching alone would get many of those exactly backwards, so the extractor
   has to understand "no" before it understands anything else.

3. {int((~has_findings_header).sum())} reports have no findings header, so section detection must be
   optional, not required.

4. {very_short} reports are very short. Plan to mark those "cannot extract"
   rather than "nothing found".
""")
