"""The standalone extractor in kaggle/03_make_labels.py.

Fixtures are SYNTHETIC but reproduce the exact constructions found in the real
corpus. Rule 2.4.b forbids redistributing report text, and a private git repo
is still redistribution.

Three negation mechanisms are covered, because the first version of this code
handled only one and was silently wrong on roughly a quarter of the corpus:

  prepositive   "no tear"                  - negator first        (en/es/de/nl)
  postpositive  "devamsizlik yoktur"       - negator LAST         (tr)
  normality     "meniskus normaldir"       - nothing is negated   (tr/de/en)
"""

from __future__ import annotations

from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "03_make_labels.py"


@pytest.fixture(scope="module")
def extract():
    """Load the script's functions without running its data-loading section."""
    source = SCRIPT.read_text().split("# RUN IT")[0]
    namespace: dict = {}
    exec(compile(source, str(SCRIPT), "exec"), namespace)
    return namespace["extract"]


def label(extract, report, finding):
    return extract(report)[finding][0]


# --- mechanism 1: prepositive ----------------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Findings: No definite tear of the medial meniscus.", "Medial Meniscus"),
        ("Hallazgos: sin signos de rotura del menisco interno.", "Medial Meniscus"),
        ("Befund: Kein relevanter Gelenkerguss.", "Effusion"),
        ("Bevindingen: geen aanwijzingen voor een voorste kruisband ruptuur.", "ACL"),
        ("Findings: No significant bone marrow edema.", "Contusion"),
    ],
)
def test_prepositive_negation(extract, report, finding):
    assert label(extract, report, finding) == 0


def test_one_negation_covers_two_structures(extract):
    """"No tear of medial or lateral meniscus" denies BOTH."""
    report = "Findings: No definite tear of medial or lateral meniscus in this study."
    assert label(extract, report, "Medial Meniscus") == 0
    assert label(extract, report, "Lateral Meniscus") == 0


# --- mechanism 2: postpositive (Turkish) -----------------------------------
def test_postpositive_negation(extract):
    """Turkish puts the negator last. Scanning forward finds nothing.

    Without backward scope every Turkish denial reads as a positive, on 12% of
    this corpus.
    """
    report = "Bulgular: Medial menisk yirtigi saptanmadi."
    assert label(extract, report, "Medial Meniscus") == 0


def test_postpositive_does_not_leak_backwards_past_a_full_stop(extract):
    report = "Bulgular: Medial menisk yirtigi mevcut. Kirik yoktur."
    assert label(extract, report, "Medial Meniscus") == 1
    assert label(extract, report, "Fracture") == 0


# --- mechanism 3: normality assertion --------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Bulgular: Lateral menisküs ve medial menisküs normaldir.", "Medial Meniscus"),
        ("Befund: LCL und MCL intakt.", "MCL"),
        ("Befund: Kreuzbander intakt.", "ACL"),
        ("Findings: Normal appearance of the medial collateral ligament.", "MCL"),
        ("Findings: The anterior cruciate ligament is within normal limits.", "ACL"),
        ("Hallazgos: menisco interno de senal conservada.", "Medial Meniscus"),
    ],
)
def test_normality_assertion_is_a_negative(extract, report, finding):
    """No negation word appears at all. The report says the structure is fine."""
    assert label(extract, report, finding) == 0


def test_abnormal_is_not_read_as_normal(extract):
    """'abnormal' contains 'normal'. Without a guard this flips the answer."""
    report = "Findings: Abnormal signal with a tear of the medial meniscus."
    assert label(extract, report, "Medial Meniscus") == 1


# --- positives still work --------------------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Hallazgos: Rotura de menisco interno.", "Medial Meniscus"),
        ("Hallazgos: Artrosis femorotibial medial.", "Medial OA"),
        ("Hallazgos: Derrame articular moderado.", "Effusion"),
        ("Findings: Minimal joint effusion.", "Effusion"),
        ("Bulgular: Diz ekleminde minimal mayii artisi goruldu.", "Effusion"),
        ("Findings: Tear of the anterior cruciate ligament.", "ACL"),
        ("Befund: Innenmeniskusriss.", "Medial Meniscus"),
    ],
)
def test_asserted_findings_are_positive(extract, report, finding):
    assert label(extract, report, finding) == 1


def test_hedged_finding_is_positive_and_flagged(extract):
    report = "Findings: increase signal intensity, likely due to sprain of the ACL."
    value, basis = extract(report)["ACL"]
    assert value == 1
    assert basis == "hedged"


# --- section handling ------------------------------------------------------
def test_referring_question_is_ignored(extract):
    """The clinician's suspicion is not a finding."""
    report = (
        "Klinische Inlichtingen: pijn mediaal.\n"
        "Diagnostische vraagstelling: Meniscusscheur mediaal?\n"
        "Bevindingen: Geen afwijkingen."
    )
    assert label(extract, report, "Medial Meniscus") == 0


def test_report_without_any_header_is_still_read(extract):
    """54% of this corpus has no findings header, so one cannot be required."""
    assert label(extract, "Derrame articular moderado.", "Effusion") == 1


def test_protocol_line_does_not_create_findings(extract):
    report = "Tetkik protokolu: Cok duzlemli, cok sekansli. Bulgular: Kirik mevcut."
    assert label(extract, report, "Fracture") == 1


def test_empty_report_returns_unknown_not_all_negative(extract):
    """An empty report must not teach the model that the knee is healthy."""
    result = extract("")
    assert all(value is None for value, _ in result.values())


# --- word boundaries -------------------------------------------------------
def test_negation_cues_respect_word_boundaries(extract):
    """'sin' inside 'sinovitis' must not negate it."""
    assert label(extract, "Hallazgos: Sinovitis moderada.", "Synovitis") == 1


# --- German / Dutch compounds ----------------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Befund: Innenmeniskusriss.", "Medial Meniscus"),
        ("Befund: Aussenmeniskusriss nachweisbar.", "Lateral Meniscus"),
        ("Befund: Kreuzbandruptur.", "ACL"),
        ("Bevindingen: mediale meniscusscheur.", "Medial Meniscus"),
    ],
)
def test_compound_words_are_found(extract, report, finding):
    """German glues structure and damage together: Innenmeniskus + Riss.

    Word boundaries correctly refuse to match the anatomy inside the compound,
    so a separate pattern handles it. Dropping the boundaries instead would let
    'acl' match inside 'clavicle'.
    """
    assert label(extract, report, finding) == 1


def test_negated_compound_is_still_negative(extract):
    assert label(extract, "Befund: Kein Innenmeniskusriss.", "Medial Meniscus") == 0


def test_compound_without_a_side_is_not_guessed(extract):
    """'Meniskusriss' does not say which meniscus. Guessing would be wrong."""
    result = extract("Befund: Meniskusriss.")
    assert result["Medial Meniscus"][0] == 0
    assert result["Lateral Meniscus"][0] == 0
