"""Script 05: compartment headings, harvested vocabulary, honest averaging.

Driven by the evidence script 04 printed on the real data. Fixtures are
synthetic reproductions of the constructions, never copied report text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KAGGLE = Path(__file__).resolve().parent.parent / "kaggle"


@pytest.fixture(scope="module")
def cells():
    """All three cells in one namespace, as the notebook runs them.

    Each script is truncated before the part that needs the competition data,
    and the two score frames the correction block prints are supplied as
    stubs - the point here is the matching logic, not the report.
    """
    namespace: dict = {}

    exec(compile((KAGGLE / "03_make_labels.py").read_text().split("# RUN IT")[0],
                 "03", "exec"), namespace)

    patch = (KAGGLE / "04_improve_labels.py").read_text().split("# RE-RUN AND COMPARE")[0]
    exec(compile(patch, "04", "exec"), namespace)

    findings = list(namespace["LABELS"])
    stub = pd.DataFrame({"finding": findings, "tp": 0, "fp": 0, "fn": 0, "f1": np.nan})
    namespace["before"] = stub.set_index("finding")
    namespace["after"] = stub.copy()

    final = (KAGGLE / "05_read_the_misses.py").read_text().split(
        "# RE-SCORE, THEN PRINT WHAT WE NEED TO READ")[0]
    exec(compile(final, "05", "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def extract(cells):
    return cells["extract"]


def label(extract, report, finding):
    return extract(report)[finding][0]


# --- compartment headings --------------------------------------------------
def test_heading_supplies_the_place_for_the_line_beneath(extract):
    """Structured reports put the compartment in a heading.

        Lateral compartment (meniscus, ligament, cartilage):
        - moderate chondral thinning with deep fissures

    Pairing inside one sentence can never join those two, so the finding was
    missed entirely on this report style.
    """
    report = (
        "FINDINGS:\n"
        "Lateral compartment (meniscus, collateral ligament complex, cartilage):\n"
        "- moderate chondral thinning with deep fissures"
    )
    assert label(extract, report, "Lateral OA") == 1


def test_heading_does_not_claim_the_rest_of_the_report(extract):
    """Reach is bounded, or one heading would label everything after it."""
    report = (
        "Lateral compartment:\n- normal\n"
        "Medial meniscus shows a tear.\n"
        "Some later unrelated line.\n"
        "Another later line.\n"
        "Chondral thinning here, far from the heading."
    )
    assert label(extract, report, "Medial Meniscus") == 1
    assert label(extract, report, "Lateral OA") == 0


def test_a_long_line_ending_in_a_colon_is_not_a_heading(extract):
    """Only short lines count, so a sentence with a colon mid-prose is safe."""
    units = extract.__globals__["pairing_units"](
        "This is a long descriptive sentence that happens to end with a colon "
        "after running on for a considerable while and is not a heading at all:"
    )
    assert len(units) == 1


# --- vocabulary the evidence named -----------------------------------------
def test_tricompartmental_means_all_three(extract):
    report = "Findings: Tricompartmental moderate chondral thinning."
    for finding in ("Medial OA", "Lateral OA", "PF OA"):
        assert label(extract, report, finding) == 1, finding


def test_spanish_second_word_for_tibial_plateau(extract):
    """Spanish uses both 'meseta tibial' and 'platillo tibial'. I had one."""
    report = ("Hallazgos: Ulceras condrales espesor parcial de la region central "
              "del platillo tibial lateral.")
    assert label(extract, report, "Lateral OA") == 1


def test_dutch_compartment_naming(extract):
    report = ("Bevindingen: matig mediaal femorotibiaal kraakbeenlijden, met quasi "
              "volledig kraakbeenverlies.")
    assert label(extract, report, "Medial OA") == 1


def test_bicompartmental_is_not_guessed(extract):
    """'Bicompartmental' does not say WHICH two. Guessing manufactures errors."""
    report = "Findings: Bicompartmental degenerative change."
    assert label(extract, report, "Medial OA") == 0
    assert label(extract, report, "Lateral OA") == 0


# --- the averaging correction ----------------------------------------------
def test_macro_f1_counts_a_finding_that_found_nothing_as_zero(cells):
    """An extractor that finds nothing scores 0, not 'undefined'.

    Dropping undefined F1 from the mean made a 10-finding average look
    comparable to a 12-finding one, which hid a real 0.10 gain behind a
    reported 0.006.
    """
    frame = pd.DataFrame({"f1": [0.8, 0.6, np.nan, np.nan]})
    assert cells["macro_f1_fixed"](frame) == pytest.approx((0.8 + 0.6) / 4)
    assert frame["f1"].mean() == pytest.approx(0.7)  # the misleading version


# --- earlier guarantees survive --------------------------------------------
def test_previous_behaviour_intact(extract):
    assert label(extract, "Findings: Medial meniscus is not torn.", "Medial Meniscus") == 0
    assert label(extract, "Bulgular: Medial menisküs normaldir.", "Medial Meniscus") == 0
    assert label(extract, "Befund: Kreuzbander intakt.", "ACL") == 0
    assert label(extract, "Findings: Tear of the ACL.", "ACL") == 1
