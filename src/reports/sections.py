"""Splitting a report into sections.

This matters as much as negation, and is easier to forget. A report's referring
question is not a finding. One of the real Dutch reports reads, in effect:

    Clinical information: ...
    Diagnostic question: Meniscal tear / medial?
    Scan protocol: ...
    Findings:

with the findings section EMPTY. A matcher that reads the whole document sees
"meniscal tear" and "medial" and labels a medial meniscus tear on a study whose
report contains no findings at all.

So: extract only from FINDINGS and IMPRESSION. Never from the indication, the
clinical question, the technique, or the history.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Section headers by role, across the languages seen and the ones likely.
# Matched case-insensitively at a line start, optionally followed by a colon.
SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "findings": (
        # Spanish / Portuguese
        "hallazgos", "resultados", "achados",
        # Dutch
        "bevindingen", "verslag",
        # English
        "findings", "report", "observations",
        # German
        "befund", "befunde",
        # French
        "resultats", "résultats", "description",
        # Italian
        "reperti", "descrizione",
        # Turkish / Polish / Scandinavian
        "bulgular", "opis", "fynd", "funn",
    ),
    "impression": (
        "impresion", "impresión", "conclusion", "conclusión", "conclusao", "conclusão",
        "conclusie", "besluit",
        "impression", "assessment", "summary",
        "beurteilung", "zusammenfassung",
        "sonuc", "sonuç", "wnioski", "bedomning", "bedömning",
        "diagnostico", "diagnóstico",
    ),
    "indication": (
        # Everything here is EXCLUDED. The referring question describes what the
        # clinician suspects, not what the radiologist found.
        "indicacion", "indicación", "motivo", "antecedentes", "historia clinica",
        "historia clínica", "datos clinicos", "datos clínicos",
        "klinische inlichtingen", "vraagstelling", "diagnostische vraagstelling",
        "diagnostische vraagstellling",  # sic: appears misspelled in the data
        "anamnese", "indicatie",
        "indication", "clinical history", "history", "clinical information",
        "reason for exam", "clinical question",
        "klinik", "fragestellung", "anamnesis",
        "renseignements cliniques", "indications",
        "quesito clinico", "storia clinica",
    ),
    "technique": (
        "tecnica", "técnica", "protocolo", "scanprotocol", "protocol",
        "technique", "technik", "methode", "metodo", "método",
        "secuencias", "sequences", "sequenties",
    ),
}

# Roles whose text may be read for findings.
EXTRACTABLE = frozenset({"findings", "impression"})

_ROLE_BY_HEADER = {
    header: role for role, headers in SECTION_HEADERS.items() for header in headers
}

# A header sits at the start of a line, or after a full stop, and is followed by
# a colon. Requiring the colon is what stops the word "conclusion" inside a
# sentence from opening a section.
_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?P<header>[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ \-/]{2,40}?)\s*:",
    re.MULTILINE,
)


def _normalise_header(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass(frozen=True)
class Section:
    role: str
    header: str
    text: str
    start: int
    end: int

    @property
    def extractable(self) -> bool:
        return self.role in EXTRACTABLE


def split_sections(report: str) -> list[Section]:
    """Split a report into labelled sections.

    A report with no recognised headers is returned as one `unknown` section
    covering the whole text. `unknown` is treated as extractable by
    `extractable_text`, because plenty of reports are a bare paragraph of
    findings with no header at all, and refusing to read those would discard
    most of the corpus.
    """
    if not report or not report.strip():
        return []

    marks: list[tuple[int, int, str, str]] = []
    for match in _HEADER_RE.finditer(report):
        header = _normalise_header(match.group("header"))
        role = _ROLE_BY_HEADER.get(header)
        if role is None:
            continue
        marks.append((match.start("header"), match.end(), header, role))

    if not marks:
        return [Section("unknown", "", report, 0, len(report))]

    sections: list[Section] = []
    # Text before the first recognised header.
    if marks[0][0] > 0:
        lead = report[: marks[0][0]]
        if lead.strip():
            sections.append(Section("unknown", "", lead, 0, marks[0][0]))

    for index, (start, body_start, header, role) in enumerate(marks):
        end = marks[index + 1][0] if index + 1 < len(marks) else len(report)
        sections.append(Section(role, header, report[body_start:end], body_start, end))

    return sections


def extractable_text(report: str) -> list[Section]:
    """Only the sections a finding may legitimately come from."""
    return [
        section
        for section in split_sections(report)
        if section.role in EXTRACTABLE or section.role == "unknown"
    ]


def has_findings(report: str) -> bool:
    """Whether the report actually says anything extractable.

    False for the empty-findings case, which must not be scored as twelve
    confident negatives.
    """
    return any(section.text.strip() for section in extractable_text(report))
