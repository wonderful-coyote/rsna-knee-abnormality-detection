"""Report label extraction.

FIXTURES ARE SYNTHETIC. They reproduce the grammatical constructions seen in
the real corpus - Spanish explicit denial, Dutch referring question with an
empty findings section, list negation - without copying report text out of the
competition data. Rule 2.4.b prohibits redistributing that, and a git
repository is redistribution even when it is private.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.reports import agreement, negation, sections
from src.reports.rules import RuleExtractor

ID = config.ID_COLUMN


@pytest.fixture(scope="module")
def extractor():
    return RuleExtractor()


# --- Sections --------------------------------------------------------------
def test_referring_question_is_not_a_finding(extractor):
    """The construction that makes section scoping mandatory.

    A Dutch report can name the suspected diagnosis in its referring question
    and then report nothing. Reading the whole document labels a tear the
    radiologist never described.
    """
    report = (
        "Klinische Inlichtingen: pijn mediaal sinds drie weken.\n"
        "Diagnostische vraagstelling: Meniscusscheur mediaal?\n"
        "Scanprotocol: sagittale en coronale opnames.\n"
        "Bevindingen:"
    )
    assert not sections.has_findings(report)

    result = extractor.extract_one(report)
    assert result["Medial Meniscus"].label is None
    assert result["Medial Meniscus"].basis == "no_findings"
    assert all(r.label is None for r in result.values())


def test_findings_section_is_read_and_indication_is_not(extractor):
    report = (
        "Indicacion: sospecha de rotura de menisco interno.\n"
        "Hallazgos: derrame articular moderado. Meniscos de senal conservada.\n"
    )
    result = extractor.extract_one(report)
    assert result["Effusion"].label == 1
    # The tear exists only in the indication, so it must not be labelled.
    assert result["Medial Meniscus"].label == 0


def test_report_without_headers_is_still_read(extractor):
    """Plenty of reports are a bare paragraph. Refusing those loses the corpus."""
    result = extractor.extract_one("Derrame articular moderado. Sinovitis leve.")
    assert result["Effusion"].label == 1
    assert result["Synovitis"].label == 1


def test_sections_are_classified():
    report = "Tecnica: RMN.\nHallazgos: normal.\nImpresion: sin hallazgos.\n"
    roles = {s.role for s in sections.split_sections(report)}
    assert {"technique", "findings", "impression"} <= roles

    extractable = {s.role for s in sections.extractable_text(report)}
    assert "technique" not in extractable


# --- Negation --------------------------------------------------------------
@pytest.mark.parametrize(
    "text,term",
    [
        ("sin signos de rotura meniscal", "rotura"),
        ("no hay derrame articular", "derrame"),
        ("geen aanwijzingen voor een meniscusscheur", "meniscusscheur"),
        ("no evidence of joint effusion", "effusion"),
        ("kein hinweis auf eine fraktur", "fraktur"),
        ("pas de signe de fracture", "fracture"),
        ("assenza di versamento articolare", "versamento"),
    ],
)
def test_negation_across_languages(text, term):
    normalised = negation.normalise(text)
    index = normalised.find(negation.normalise(term))
    assert index != -1
    assert negation.is_negated(normalised, index, index + len(term))


def test_negation_reaches_across_intervening_words():
    """"sin caracteres propios de rotura" - four words between cue and finding.

    A tight character window would miss this, and clinicians write it often.
    """
    text = negation.normalise("sin caracteres propios de rotura del menisco")
    index = text.find("rotura")
    assert negation.is_negated(text, index, index + 6)


def test_list_negation_covers_later_items():
    """"ni ... ni ..." - one cue governing several findings."""
    text = negation.normalise("No hay evidente derrame articular ni quistes popliteos")
    for term in ("derrame", "quistes popliteos"):
        index = text.find(negation.normalise(term))
        assert negation.is_negated(text, index, index + len(term)), term


def test_pseudo_negation_is_not_negation():
    """"cannot be ruled out" contains a negator and asserts the opposite."""
    for phrase, term in [
        ("no se puede descartar rotura meniscal", "rotura"),
        ("meniscusscheur niet uit te sluiten", "meniscusscheur"),
        ("fracture cannot be excluded", "fracture"),
    ]:
        text = negation.normalise(phrase)
        index = text.find(negation.normalise(term))
        assert not negation.is_negated(text, index, index + len(term)), phrase


def test_adversative_closes_the_scope():
    """"no X, but Y" must not negate Y."""
    text = negation.normalise("no hay derrame, pero se observa sinovitis marcada")
    index = text.find("sinovitis")
    assert not negation.is_negated(text, index, index + 9)


def test_negation_cues_respect_word_boundaries():
    """The recurring silent failure: a cue matching inside a longer word.

    "sin" inside "sinovitis", "no" inside "nodular". Either one disables the
    rule on exactly the reports it was written for.
    """
    text = negation.normalise("Sinovitis moderada. Lesion nodular en la grasa de Hoffa.")
    assert negation.negation_scopes(text) == []


def test_accents_are_folded():
    assert negation.normalise("señal poplíteos") == "senal popliteos"


# --- Rules -----------------------------------------------------------------
def test_asserted_findings_are_positive(extractor):
    result = extractor.extract_one(
        "Hallazgos: Rotura de menisco interno. Artrosis femorotibial medial. Derrame."
    )
    assert result["Medial Meniscus"].label == 1
    assert result["Medial OA"].label == 1
    assert result["Effusion"].label == 1
    assert result["Fracture"].label == 0


def test_explicit_denials_are_negative_not_positive(extractor):
    """The case a keyword matcher gets exactly backwards."""
    report = (
        "Hallazgos: Menisco lateral de morfologia y senal conservada, sin signos de rotura. "
        "No hay evidente derrame articular ni quistes popliteos."
    )
    result = extractor.extract_one(report)
    for label in ("Lateral Meniscus", "Effusion", "Baker's"):
        assert result[label].label == 0, label
        assert result[label].basis == "negated", label


def test_pairing_does_not_leak_across_sentences(extractor):
    """A tear in one sentence must not label a structure in the next.

    "Rotura de menisco interno. Menisco lateral conservado." puts the words
    within sixty characters of each other, so a character-window pairing labels
    a lateral tear the report denies.
    """
    result = extractor.extract_one(
        "Hallazgos: Rotura de menisco interno. Menisco lateral de senal conservada."
    )
    assert result["Medial Meniscus"].label == 1
    assert result["Lateral Meniscus"].label == 0


def test_hedged_finding_counts_as_present_and_is_flagged(extractor):
    result = extractor.extract_one("Hallazgos: probable rotura del menisco medial.")
    assert result["Medial Meniscus"].label == 1
    assert result["Medial Meniscus"].uncertain
    assert result["Medial Meniscus"].basis == "asserted_uncertain"


def test_anatomy_alone_is_not_a_finding(extractor):
    """Naming a structure is not reporting a lesion in it."""
    result = extractor.extract_one("Hallazgos: menisco medial de morfologia normal.")
    assert result["Medial Meniscus"].label == 0


def test_evidence_is_recorded(extractor):
    result = extractor.extract_one("Hallazgos: derrame articular moderado.")
    assert result["Effusion"].evidence
    assert any("derrame" in e.term for e in result["Effusion"].evidence)


def test_extract_over_a_frame(extractor):
    frame = pd.DataFrame(
        {
            ID: ["A", "B"],
            "Report": [
                "Hallazgos: derrame articular.",
                "Hallazgos: sin derrame articular.",
            ],
        }
    )
    out = extractor.extract(frame)
    assert list(out[ID]) == ["A", "B"]
    assert list(out["Effusion"]) == [1, 0]
    assert "Effusion__basis" in out.columns


# --- Agreement -------------------------------------------------------------
@pytest.fixture
def truth():
    frame = pd.DataFrame({ID: ["A", "B", "C", "D"]})
    for label in config.LABELS:
        frame[label] = [None] * 4
    frame["Effusion"] = [1.0, 0.0, 1.0, 0.0]
    frame["Fracture"] = [0.0, 0.0, 1.0, None]
    return frame


def test_agreement_counts_are_right(truth):
    derived = pd.DataFrame({ID: ["A", "B", "C", "D"]})
    for label in config.LABELS:
        derived[label] = [None] * 4
    derived["Effusion"] = [1.0, 0.0, 0.0, 0.0]  # one false negative on C

    report = agreement.agreement_vs_truth(derived, truth)
    row = report[report["label"] == "Effusion"].iloc[0]
    assert row["n"] == 4
    assert row["tp"] == 1 and row["fn"] == 1 and row["tn"] == 2 and row["fp"] == 0
    assert row["recall"] == pytest.approx(0.5)
    assert row["precision"] == pytest.approx(1.0)


def test_agreement_skips_unlabelled_rows(truth):
    """Passing all 4,407 rows must score only the labelled ones."""
    derived = pd.DataFrame({ID: ["A", "B", "C", "D"]})
    for label in config.LABELS:
        derived[label] = [1.0] * 4

    report = agreement.agreement_vs_truth(derived, truth)
    assert report[report["label"] == "Fracture"].iloc[0]["n"] == 3  # D is NaN
    assert report[report["label"] == "ACL"].iloc[0]["n"] == 0  # never labelled


def _two_extractors():
    rules = pd.DataFrame({ID: ["A", "B", "C"]})
    model = pd.DataFrame({ID: ["A", "B", "C"], "language": ["es", "nl", "nl"]})
    for label in config.LABELS:
        rules[label] = [0.0, 0.0, 0.0]
        model[label] = [0.0, 0.0, 0.0]
    rules["Effusion"] = [1.0, 0.0, None]   # C: coverage gap
    model["Effusion"] = [0.0, 0.0, 1.0]    # A: hard disagreement
    return rules, model


def test_disagreements_are_typed():
    rules, model = _two_extractors()
    queue = agreement.disagreements(rules, model)

    effusion = queue[queue["finding"] == "Effusion"]
    kinds = dict(zip(effusion[ID], effusion["kind"]))
    assert kinds["A"] == "hard"
    assert kinds["C"] == "coverage"
    assert "B" not in kinds  # they agree


def test_hard_disagreements_sort_first():
    rules, model = _two_extractors()
    queue = agreement.disagreements(rules, model)
    assert queue.iloc[0]["kind"] == "hard"


def test_clustering_surfaces_a_systematic_gap():
    """A cluster is a lexicon bug; scattered rows are judgement calls."""
    n = 50
    rules = pd.DataFrame({ID: [f"S{i}" for i in range(n)]})
    model = pd.DataFrame({ID: [f"S{i}" for i in range(n)], "language": ["tr"] * n})
    for label in config.LABELS:
        rules[label] = [0.0] * n
        model[label] = [0.0] * n
    model["Synovitis"] = [1.0] * n  # every Turkish report, one finding

    clusters = agreement.cluster_disagreements(agreement.disagreements(rules, model))
    top = clusters.iloc[0]
    assert top["n"] == n
    assert top["finding"] == "Synovitis"
    assert top["language"] == "tr"
    assert top["direction"] == "model_says_more"


def test_consensus_takes_agreement_and_respects_reviews():
    rules, model = _two_extractors()

    consensus = agreement.consensus_labels(rules, model)
    row_b = consensus[consensus[ID] == "B"].iloc[0]
    assert row_b["Effusion"] == 0.0        # agreed
    row_a = consensus[consensus[ID] == "A"].iloc[0]
    assert row_a["Effusion"] == 0.0        # disagreed, model wins by default

    reviews = pd.DataFrame(
        [{ID: "A", "finding": "Effusion", "decision": "1"}]
    )
    reviewed = agreement.consensus_labels(rules, model, reviews)
    assert reviewed[reviewed[ID] == "A"].iloc[0]["Effusion"] == 1.0


def test_consensus_drop_mode_leaves_disagreements_unlabelled():
    rules, model = _two_extractors()
    consensus = agreement.consensus_labels(rules, model, on_disagreement="drop")
    assert pd.isna(consensus[consensus[ID] == "A"].iloc[0]["Effusion"])
    assert consensus[consensus[ID] == "B"].iloc[0]["Effusion"] == 0.0


def test_review_queue_carries_the_report_text():
    rules, model = _two_extractors()
    reports = pd.DataFrame(
        {ID: ["A", "B", "C"], "Report": ["texto a", "tekst b", "tekst c"]}
    )
    queue = agreement.build_review_queue(rules, model, reports)
    assert "Report" in queue.columns
    assert "decision" in queue.columns
    assert queue["decision"].eq("").all()


def test_summary_does_not_hide_a_label_with_false_positives(truth):
    """A NaN F1 must not read as a clean sheet.

    A label with false positives but no true positives has undefined recall, so
    its F1 is NaN and it silently leaves the macro mean. The summary has to
    name it, or an extractor inventing findings reports a perfect score.
    """
    derived = pd.DataFrame({ID: ["A", "B", "C", "D"]})
    for label in config.LABELS:
        derived[label] = [None] * 4
    derived["Effusion"] = [1.0, 0.0, 1.0, 0.0]   # perfect
    derived["Fracture"] = [1.0, 1.0, 0.0, 0.0]   # 2 fp, 1 fn, zero tp

    text = agreement.summarise(agreement.agreement_vs_truth(derived, truth))
    assert "EXCLUDED FROM MACRO F1" in text
    assert "Fracture" in text.split("EXCLUDED FROM MACRO F1")[1]
    assert "TOTAL false positives 2" in text
