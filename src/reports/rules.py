"""Rule-based label extraction from reports.

Inspectable by construction: every label carries the span that produced it, so
a wrong label is debuggable rather than mysterious. That is the whole reason to
keep this alongside the model extractor.

Pairing is SENTENCE-SCOPED. A report saying

    "Rotura de menisco interno. Menisco lateral de senal conservada."

has "rotura" and "menisco lateral" within about sixty characters of each other.
A character-window pairing labels a lateral meniscal tear that the report
explicitly denies. Radiology sentences carry roughly one finding each, so the
sentence is the right unit.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .. import config
from . import negation, sections

LEXICON_PATH = (
    Path(__file__).resolve().parent.parent.parent / "resources" / "lexicon" / "findings.csv"
)

# Sentence boundaries. Newlines count: many reports are one finding per line
# with no terminal punctuation at all.
_SENTENCE_SPLIT = re.compile(r"(?<=[.;:!?])\s+|\n+")


@dataclass
class Evidence:
    term: str
    kind: str
    sentence: str
    negated: bool
    uncertain: bool


@dataclass
class FindingResult:
    label: int | None
    basis: str
    uncertain: bool = False
    evidence: list[Evidence] = field(default_factory=list)


def load_lexicon(path: Path = LEXICON_PATH) -> dict[str, dict[str, list[str]]]:
    """{finding: {kind: [normalised terms]}}, longest term first."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/build_lexicon.py to generate it."
        )

    table: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table[row["finding"]][row["kind"]].append(negation.normalise(row["term"]))

    for kinds in table.values():
        for kind, terms in kinds.items():
            # Longest first so "menisco interno" wins over a bare "menisco".
            kinds[kind] = sorted(set(terms), key=len, reverse=True)
    return {finding: dict(kinds) for finding, kinds in table.items()}


def _compile(terms: list[str]) -> re.Pattern[str] | None:
    """Alternation with boundaries on BOTH sides.

    Without a trailing boundary "lca" matches inside "lcap"; without a leading
    one "acl" matches inside "clavicle". Both failure modes are silent.
    """
    if not terms:
        return None
    alternation = "|".join(re.escape(t) for t in terms)
    return re.compile(r"(?<!\w)(?:" + alternation + r")(?!\w)")


class RuleExtractor:
    def __init__(self, lexicon: dict[str, dict[str, list[str]]] | None = None):
        self.lexicon = lexicon if lexicon is not None else load_lexicon()
        self.patterns: dict[str, dict[str, re.Pattern[str]]] = {}
        for finding, kinds in self.lexicon.items():
            compiled = {}
            for kind, terms in kinds.items():
                pattern = _compile(terms)
                if pattern is not None:
                    compiled[kind] = pattern
            self.patterns[finding] = compiled

    def _sentences(self, report: str) -> list[str]:
        """Normalised sentences from the extractable sections only."""
        out: list[str] = []
        for section in sections.extractable_text(report):
            for piece in _SENTENCE_SPLIT.split(section.text):
                normalised = negation.normalise(piece)
                if normalised.strip():
                    out.append(normalised)
        return out

    def _scan(self, sentence: str, pattern: re.Pattern[str], kind: str) -> list[Evidence]:
        found = []
        for match in pattern.finditer(sentence):
            found.append(
                Evidence(
                    term=match.group(0),
                    kind=kind,
                    sentence=sentence,
                    negated=negation.is_negated(sentence, match.start(), match.end()),
                    uncertain=negation.is_uncertain(sentence, match.start(), match.end()),
                )
            )
        return found

    def extract_one(self, report: str) -> dict[str, FindingResult]:
        if not sections.has_findings(report or ""):
            # An empty findings section is not twelve confident negatives. The
            # Dutch report whose "Bevindingen:" is followed by nothing must come
            # back as unknown, or it teaches the model that a knee with no
            # described findings has no findings.
            return {
                finding: FindingResult(None, "no_findings") for finding in config.LABELS
            }

        sentences = self._sentences(report)
        results: dict[str, FindingResult] = {}

        for finding in config.LABELS:
            patterns = self.patterns.get(finding, {})
            evidence: list[Evidence] = []
            asserted = False
            uncertain = False
            mentioned = False

            for sentence in sentences:
                if "direct" in patterns:
                    hits = self._scan(sentence, patterns["direct"], "direct")
                    evidence.extend(hits)
                    for hit in hits:
                        mentioned = True
                        if not hit.negated:
                            asserted = True
                            uncertain = uncertain or hit.uncertain

                if "anatomy" in patterns and "pathology" in patterns:
                    anatomy = self._scan(sentence, patterns["anatomy"], "anatomy")
                    pathology = self._scan(sentence, patterns["pathology"], "pathology")
                    if anatomy and pathology:
                        evidence.extend(anatomy + pathology)
                        mentioned = True
                        # The lesion word carries the polarity, not the
                        # structure: "menisco lateral ... sin signos de rotura"
                        # negates the tear while naming the meniscus plainly.
                        for lesion in pathology:
                            if not lesion.negated:
                                asserted = True
                                uncertain = uncertain or lesion.uncertain
                    elif anatomy:
                        mentioned = True

            if asserted:
                basis = "asserted_uncertain" if uncertain else "asserted"
                results[finding] = FindingResult(1, basis, uncertain, evidence)
            elif mentioned:
                results[finding] = FindingResult(0, "negated", False, evidence)
            else:
                # Not mentioned at all. Radiology reports usually do comment on
                # normal structures, so absence is weak evidence of absence -
                # recorded distinctly so downstream can weight or drop it.
                results[finding] = FindingResult(0, "absent", False, [])

        return results

    def extract(self, frame, report_column: str = "Report", id_column: str | None = None):
        """Extract over a DataFrame, returning one row per study."""
        import pandas as pd

        id_column = id_column or config.ID_COLUMN
        rows = []
        for _, row in frame.iterrows():
            result = self.extract_one(row.get(report_column) or "")
            record = {id_column: row[id_column]}
            for finding in config.LABELS:
                record[finding] = result[finding].label
                record[f"{finding}__basis"] = result[finding].basis
            rows.append(record)
        return pd.DataFrame(rows)
