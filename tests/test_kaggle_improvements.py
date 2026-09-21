"""Script 04's fixes, driven by the measured errors in script 03's real run.

Script 03 scored macro F1 0.570 with FN 132 vs FP 45, and 34% of every miss
was one of the three osteoarthritis findings. These tests pin the four changes
made in response.

Fixtures are synthetic and reproduce the constructions, not the text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parent.parent / "kaggle"


@pytest.fixture(scope="module")
def extract():
    """Execute both cells into one namespace, as the notebook does.

    Script 04 is a patch cell: it reuses script 03's definitions and rebinds
    some of them. Running them separately would not test what actually runs.
    """
    namespace: dict = {}
    base = (KAGGLE / "03_make_labels.py").read_text().split("# RUN IT")[0]
    exec(compile(base, "03", "exec"), namespace)

    patch = (KAGGLE / "04_improve_labels.py").read_text()
    patch = patch.split("# =============================================================================\n# RE-RUN AND COMPARE")[0]
    exec(compile(patch, "04", "exec"), namespace)
    return namespace["extract"]


def label(extract, report, finding):
    return extract(report)[finding][0]


# --- change 1: the missing English word "not" ------------------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Findings: Medial meniscus is not torn.", "Medial Meniscus"),
        ("Findings: The ACL is not torn.", "ACL"),
        ("Findings: There is no tear of the lateral meniscus.", "Lateral Meniscus"),
        ("Findings: No acute fracture.", "Fracture"),
    ],
)
def test_english_not_is_a_negation(extract, report, finding):
    """'not' was absent from the negation list while 'no' was present.

    English is 38% of this corpus, so one missing three-letter word was
    flipping findings across more than a third of the data, silently.
    """
    assert label(extract, report, finding) == 0


# --- change 2: osteoarthritis as anatomy + pathology -----------------------
@pytest.mark.parametrize(
    "report,finding",
    [
        ("Findings: Chondral ulcer of the medial femoral condyle.", "Medial OA"),
        ("Findings: Cartilage thinning at the medial tibial plateau.", "Medial OA"),
        ("Findings: Joint space narrowing in the lateral compartment.", "Lateral OA"),
        ("Findings: Focal osteochondral defect at lateral patellar facet.", "PF OA"),
        ("Findings: Chondromalacia of the trochlea.", "PF OA"),
        ("Hallazgos: Ulcera condral del condilo femoral medial.", "Medial OA"),
        ("Befund: Knorpeldefekt der medialen Femurkondyle.", "Medial OA"),
    ],
)
def test_osteoarthritis_is_damage_plus_place(extract, report, finding):
    """Radiologists describe the damage and the site separately.

    Looking for whole phrases like 'medial compartment osteoarthritis' found
    Medial OA in 0.7% of studies where the truth is 26%, and Lateral OA in
    0.1% against 19% - roughly 200x under-detected.
    """
    assert label(extract, report, finding) == 1


def test_osteoarthritis_respects_the_compartment(extract):
    """Damage in one compartment must not label the other."""
    report = "Findings: Chondral loss of the medial femoral condyle."
    assert label(extract, report, "Medial OA") == 1
    assert label(extract, report, "Lateral OA") == 0


def test_negated_osteoarthritis_is_negative(extract):
    report = "Findings: No chondral defect of the medial femoral condyle."
    assert label(extract, report, "Medial OA") == 0


# --- change 3: tears described without the word "tear" ---------------------
@pytest.mark.parametrize(
    "report",
    [
        "Findings: Signal extending to the articular surface of the medial meniscus.",
        "Findings: Grade 3 signal within the medial meniscus.",
        "Hallazgos: Senal del menisco interno que contacta con la superficie articular.",
    ],
)
def test_surface_signal_is_a_tear(extract, report):
    """Signal reaching the joint surface is the radiological definition.

    A report can describe a tear in full without ever writing the word.
    """
    assert label(extract, report, "Medial Meniscus") == 1


# --- change 4: Turkish suffixes --------------------------------------------
def test_turkish_case_suffixes_still_match(extract):
    """Turkish attaches grammar to the end of the noun.

    'kondil' (condyle) becomes 'kondilde' (in the condyle). A strict trailing
    word boundary never matches the inflected form, and Turkish is 12% of the
    corpus. Found by the evidence dump on its first run.
    """
    report = "Bulgular: Medial femoral kondilde kondral kayip ve osteofit mevcut."
    assert label(extract, report, "Medial OA") == 1


def test_short_terms_keep_the_strict_boundary(extract):
    """Suffix tolerance applies only to terms of six characters or more.

    Letting 'acl' or 'mcl' absorb trailing letters is how an abbreviation
    starts matching inside unrelated words.
    """
    assert label(extract, "Findings: The clavicle is normal.", "ACL") == 0
    assert label(extract, "Findings: Tear of the ACL.", "ACL") == 1


# --- the earlier guarantees must survive -----------------------------------
def test_normality_assertion_still_works(extract):
    assert label(extract, "Bulgular: Medial menisküs normaldir.", "Medial Meniscus") == 0
    assert label(extract, "Befund: Kreuzbander intakt.", "ACL") == 0


def test_postpositive_negation_still_works(extract):
    assert label(extract, "Bulgular: Medial menisk yirtigi saptanmadi.", "Medial Meniscus") == 0


def test_abnormal_still_not_read_as_normal(extract):
    report = "Findings: Abnormal signal with a tear of the medial meniscus."
    assert label(extract, report, "Medial Meniscus") == 1


def test_german_adjective_declension_matches(extract):
    """German declines the adjective: mediale / medialen / medialer.

    Same shape as the Turkish noun suffix, at the other end of the phrase, so
    one per-word tolerance handles both rather than two separate patches.
    """
    for form in ("mediale", "medialen", "medialer"):
        report = f"Befund: Knorpeldefekt der {form} Femurkondyle."
        assert label(extract, report, "Medial OA") == 1, form


def test_tolerance_does_not_cross_compartments(extract):
    """Loosening the match must not make 'medial' and 'lateral' interchangeable."""
    report = "Befund: Knorpeldefekt der medialen Femurkondyle."
    assert label(extract, report, "Lateral OA") == 0
