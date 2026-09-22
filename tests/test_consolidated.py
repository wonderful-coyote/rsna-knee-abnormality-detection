"""The single self-contained script, kaggle/labels_from_reports.py.

It replaces the 03/04/05 chain, which broke when Kaggle restarted the kernel:
each cell patched the one before, so a later cell referenced variables that no
longer existed. One file has no such failure mode, and this suite pins every
behaviour the chain had accumulated.

Fixtures are synthetic reproductions of constructions seen in the real corpus.
Rule 2.4.b forbids redistributing report text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "labels_from_reports.py"


@pytest.fixture(scope="module")
def ns():
    """Everything above the '# RUN' block, which needs the competition data."""
    source = SCRIPT.read_text().split("# =============================================================================\n# RUN\n")[0]
    namespace: dict = {}
    exec(compile(source, str(SCRIPT), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def extract(ns):
    return ns["extract"]


def label(extract, report, finding):
    return extract(report)[finding][0]


# --- negation mechanism 1: prepositive -------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Findings: Medial meniscus is not torn.", "Medial Meniscus"),
        ("Findings: No definite tear of the lateral meniscus.", "Lateral Meniscus"),
        ("Hallazgos: sin signos de rotura del menisco interno.", "Medial Meniscus"),
        ("Befund: Kein relevanter Gelenkerguss.", "Effusion"),
        ("Bevindingen: geen aanwijzingen voor een voorste kruisband ruptuur.", "ACL"),
    ],
)
def test_prepositive_negation(extract, report, finding):
    assert label(extract, report, finding) == 0


def test_one_negation_covers_two_structures(extract):
    report = "Findings: No definite tear of medial or lateral meniscus."
    assert label(extract, report, "Medial Meniscus") == 0
    assert label(extract, report, "Lateral Meniscus") == 0


# --- negation mechanism 2: postpositive (Turkish) --------------------------
def test_postpositive_negation(extract):
    """Turkish puts the negator last; a forward scan finds nothing."""
    assert label(extract, "Bulgular: Medial menisk yirtigi saptanmadi.", "Medial Meniscus") == 0
    assert label(extract, "Bulgular: Retinakuler devamsizlik yoktur. Kirik yoktur.", "Fracture") == 0


def test_postpositive_does_not_leak_past_a_full_stop(extract):
    report = "Bulgular: Medial menisk yirtigi mevcut. Kirik yoktur."
    assert label(extract, report, "Medial Meniscus") == 1
    assert label(extract, report, "Fracture") == 0


# --- negation mechanism 3: normality assertion -----------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Bulgular: Lateral menisküs ve medial menisküs normaldir.", "Medial Meniscus"),
        ("Befund: LCL und MCL intakt.", "MCL"),
        ("Befund: Kreuzbander intakt.", "ACL"),
        ("Findings: The ACL is within normal limits.", "ACL"),
        ("Hallazgos: menisco interno de senal conservada.", "Medial Meniscus"),
    ],
)
def test_normality_assertion(extract, report, finding):
    assert label(extract, report, finding) == 0


def test_abnormal_is_not_normal(extract):
    """'abnormal' contains 'normal'; without a guard this flips the answer."""
    assert label(extract, "Findings: Abnormal signal with a tear of the medial meniscus.",
                 "Medial Meniscus") == 1


# --- osteoarthritis: damage plus place -------------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Findings: Chondral ulcer of the medial femoral condyle.", "Medial OA"),
        ("Findings: Joint space narrowing in the lateral compartment.", "Lateral OA"),
        ("Findings: Focal osteochondral defect at lateral patellar facet.", "PF OA"),
        ("Hallazgos: Ulceras condrales del platillo tibial lateral.", "Lateral OA"),
        ("Bevindingen: matig mediaal femorotibiaal kraakbeenlijden.", "Medial OA"),
        ("Befund: Knorpeldefekt der medialen Femurkondyle.", "Medial OA"),
    ],
)
def test_osteoarthritis(extract, report, finding):
    assert label(extract, report, finding) == 1


def test_osteoarthritis_respects_the_compartment(extract):
    report = "Findings: Chondral loss of the medial femoral condyle."
    assert label(extract, report, "Medial OA") == 1
    assert label(extract, report, "Lateral OA") == 0


def test_tricompartmental_means_all_three(extract):
    report = "Findings: Tricompartmental chondral thinning."
    for finding in ("Medial OA", "Lateral OA", "PF OA"):
        assert label(extract, report, finding) == 1, finding


def test_bicompartmental_is_not_guessed(extract):
    """It does not say WHICH two. Guessing manufactures false positives."""
    report = "Findings: Bicompartmental degenerative change."
    assert label(extract, report, "Medial OA") == 0
    assert label(extract, report, "Lateral OA") == 0


# --- headings --------------------------------------------------------------
def test_heading_supplies_the_place(extract):
    report = ("FINDINGS:\nLateral compartment (meniscus, ligament, cartilage):\n"
              "- moderate chondral thinning with deep fissures")
    assert label(extract, report, "Lateral OA") == 1


def test_heading_reach_is_bounded(extract):
    report = ("Lateral compartment:\n- normal\nMedial meniscus shows a tear.\n"
              "Line three.\nLine four.\nChondral thinning far from the heading.")
    assert label(extract, report, "Medial Meniscus") == 1
    assert label(extract, report, "Lateral OA") == 0


def test_referring_question_is_excluded(extract):
    """A clinician's suspicion is not a finding."""
    report = ("Klinische Inlichtingen: pijn.\n"
              "Diagnostische vraagstelling: Meniscusscheur mediaal?\n"
              "Bevindingen: Geen afwijkingen.")
    assert label(extract, report, "Medial Meniscus") == 0


def test_report_without_headers_is_still_read(extract):
    """54% of this corpus has no findings header."""
    assert label(extract, "Derrame articular moderado.", "Effusion") == 1


# --- morphology ------------------------------------------------------------
def test_turkish_suffix(extract):
    report = "Bulgular: Medial femoral kondilde kondral kayip mevcut."
    assert label(extract, report, "Medial OA") == 1


def test_german_declension(extract):
    for form in ("mediale", "medialen", "medialer"):
        assert label(extract, f"Befund: Knorpeldefekt der {form} Femurkondyle.",
                     "Medial OA") == 1, form


def test_short_abbreviations_stay_strict(extract):
    assert label(extract, "Findings: The clavicle is normal.", "ACL") == 0
    assert label(extract, "Findings: Tear of the ACL.", "ACL") == 1


def test_german_compound_word(extract):
    assert label(extract, "Befund: Innenmeniskusriss.", "Medial Meniscus") == 1
    assert label(extract, "Befund: Kein Innenmeniskusriss.", "Medial Meniscus") == 0


def test_compound_without_a_side_is_not_guessed(extract):
    result = extract("Befund: Meniskusriss.")
    assert result["Medial Meniscus"][0] == 0
    assert result["Lateral Meniscus"][0] == 0


# --- tears described without the word --------------------------------------
def test_surface_signal_is_a_tear(extract):
    report = "Findings: Signal extending to the articular surface of the medial meniscus."
    assert label(extract, report, "Medial Meniscus") == 1


# --- bases and edge cases --------------------------------------------------
def test_empty_report_is_unknown_not_negative(extract):
    """An empty report must not teach the model the knee is healthy."""
    assert all(value is None for value, _ in extract("").values())


def test_mentioned_only_marks_a_vocabulary_gap(extract):
    """Structure named, no damage word matched - the signature to look for."""
    value, basis = extract("Findings: The medial meniscus was evaluated.")["Medial Meniscus"]
    assert value == 0
    assert basis == "mentioned_only"


def test_hedged_finding_is_positive_and_flagged(extract):
    value, basis = extract("Findings: possible tear of the medial meniscus.")["Medial Meniscus"]
    assert value == 1
    assert basis == "hedged"


def test_word_boundaries_hold(extract):
    """'sin' inside 'sinovitis' must not negate it."""
    assert label(extract, "Hallazgos: Sinovitis moderada.", "Synovitis") == 1


def test_explain_returns_the_causing_phrase(ns, extract):
    evidence = ns["explain"]("Findings: Chondral ulcer of the medial femoral condyle.", "Medial OA")
    assert any("chondral ulcer" in term for term, _, _, _ in evidence)


# =============================================================================
# Round six: Greek, context suppression, Hoffa
# =============================================================================

def test_greek_micro_sign_is_normalised(ns):
    """Some Greek reports are typed with MICRO SIGN U+00B5, not Greek mu.

    They render identically and are different strings, so a pattern written
    with real mu matches neither the other. This was invisible until a Greek
    report turned up in the Synovitis misses - the language survey had filed
    all of them under "empty", which meant "no Latin words", not "no text".
    """
    fold = ns["fold"]
    with_micro = "διαµερισµα"      # micro sign
    with_mu = "διαμερισμα"        # Greek mu
    assert with_micro != with_mu
    assert fold(with_micro) == fold(with_mu)


def test_greek_final_sigma_is_normalised(ns):
    fold = ns["fold"]
    assert fold("κερας") == fold("κερασ")


def test_greek_findings_are_read(extract):
    """A Greek report scored zero on every finding before this."""
    report = (
        "ΕΥΡΗΜΑΤΑ - Στο έσω διαµέρισµα ρήξη του έσω µηνίσκου. "
        "Συλλογή υγρού παρατηρείται."
    )
    assert label(extract, report, "Medial Meniscus") == 1
    assert label(extract, report, "Effusion") == 1


def test_greek_normality_assertion(extract):
    """'Φυσιολογικά' = 'normal in appearance'."""
    report = "ΕΥΡΗΜΑΤΑ - Φυσιολογικά απεικονίζονται οι χιαστοί σύνδεσµοί."
    assert label(extract, report, "ACL") == 0


# --- context suppression ---------------------------------------------------
@pytest.mark.parametrize(
    "report",
    [
        "Full thickness cartilage loss along the medial femoral condyle with "
        "subchondral cyst and marrow edema.",
        "Findings: discreto edema oseo del platillo tibial lateral con condropatia.",
        "Findings: bone contusion with neglected fracture line at fibular head.",
        "Findings: Insufficient fracture of medial femoral condyl with adjacent "
        "bone marrow oedema.",
    ],
)
def test_marrow_oedema_beside_oa_or_fracture_is_not_a_contusion(extract, report):
    """All five Contusion false positives had this shape.

    The oedema belongs to the osteoarthritis or the fracture reported in the
    same breath, and the ground truth labels it that way - even where the
    report says "bone contusion" outright.
    """
    assert label(extract, report, "Contusion") == 0


def test_a_contusion_standing_alone_is_still_found(extract):
    """Suppression must not simply switch the finding off."""
    report = "Findings: Bone marrow edema at the lateral femoral condyle after trauma."
    assert label(extract, report, "Contusion") == 1


# --- Synovitis: what the reports actually say ------------------------------
@pytest.mark.parametrize(
    "report",
    [
        "Resultados: Sindrome de pinzamiento de la almohadilla grasa de Hoffa.",
        "Findings: Infrapatellar fat pad edema with synovial plica.",
        "Findings: Joint capsule thickening.",
    ],
)
def test_synovitis_without_the_word_synovitis(extract, report):
    """Not one missed report used the word. They described Hoffa fat pad
    impingement, plicae and capsular change instead."""
    assert label(extract, report, "Synovitis") == 1


# --- smaller additions the evidence named ----------------------------------
def test_all_three_compartments_phrasing(extract):
    report = "Findings: Incipient OA of all three compartments."
    for finding in ("Medial OA", "Lateral OA", "PF OA"):
        assert label(extract, report, finding) == 1, finding


def test_chondrosis_counts_as_osteoarthritis(extract):
    assert label(extract, "Findings: focal chondrosis of the medial femoral condyle.",
                 "Medial OA") == 1


def test_negated_chondrosis_does_not(extract):
    report = "In the medial compartment there is no focal chondrosis or chondral injury."
    assert label(extract, report, "Medial OA") == 0


def test_insufficiency_fracture(extract):
    assert label(extract, "Findings: Insufficient fracture of medial femoral condyl.",
                 "Fracture") == 1
