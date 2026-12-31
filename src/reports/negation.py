"""Negation and uncertainty scope in radiology reports.

This is the whole difficulty of the rules path. Radiologists state absences
explicitly, so the words that name a finding appear just as often in reports
where the finding is ABSENT. An invented example of the pattern (never quote a
real report here; rule 2.4.b forbids redistributing them):

    "Ligamento cruzado anterior integro, sin signos de rotura. Menisco
     interno normal. No se observa derrame ni quiste de Baker."

Four findings named, four of them negative. A matcher without negation handling
scores that study identically to one reporting all four as present.

Three things have to be right:

1. SCOPE. A cue governs forward until a terminator. "sin caracteres propios de
   rotura" puts four words between cue and finding, and clinicians negate in
   lists ("ni ... ni ..."), so a tight character window misses real negations.
2. PSEUDO-NEGATION. "no se puede descartar" ("cannot be ruled out") contains
   "no" but asserts the opposite of absence. These must be recognised BEFORE
   the cue scan, or the strongest hedged positives get read as negatives.
3. WORD BOUNDARIES. Every cue and term is matched with boundaries on both
   sides. Without them "no" matches inside "nodular", "sin" inside "sinovitis",
   and "geen" inside a longer Dutch compound. A rule that silently stops firing
   looks exactly like a finding that is simply never present.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --- Cues ------------------------------------------------------------------
# Multi-word cues are listed before their single-word prefixes so the longest
# match wins ("sin signos de" before "sin").
NEGATION_CUES: tuple[str, ...] = (
    # Spanish / Portuguese
    "sin evidencia de", "sin signos de", "sin datos de", "sin hallazgos de",
    "sin caracteres propios de", "sin caracteres de", "sin alteraciones",
    "ausencia de", "no se observa", "no se observan", "no se identifica",
    "no se identifican", "no se aprecia", "no se aprecian", "no hay",
    "no existe", "no existen", "sem sinais de", "sem evidencia de",
    "ausencia", "nao ha", "sin", "sem",
    # Dutch
    "geen aanwijzingen voor", "geen tekenen van", "geen sprake van",
    "niet afwijkend", "geen", "zonder", "niet",
    # English
    "no evidence of", "no signs of", "no significant", "without evidence of",
    "negative for", "free of", "unremarkable for", "rules out", "ruled out",
    "no", "without", "absent",
    # German
    "kein hinweis auf", "keine hinweise auf", "kein nachweis",
    "ohne nachweis", "kein", "keine", "ohne",
    # French
    "pas de signe de", "pas d'argument pour", "absence de", "sans signe de",
    "pas de", "sans",
    # Italian
    "assenza di", "non si osserva", "non si evidenzia", "senza segni di",
    "senza", "non",
    # Scandinavian / Polish / Turkish
    "ingen tegn til", "ingen", "inga", "brak", "nie stwierdza sie",
    "izlenmedi", "saptanmadi", "yok",
)

# Phrases that contain a negation word but do NOT assert absence. Checked first.
PSEUDO_NEGATION: tuple[str, ...] = (
    "no se puede descartar", "no puede descartarse", "no se descarta",
    "no impresiona", "no excluye", "sin poder descartar",
    "niet uit te sluiten", "niet uitgesloten", "kan niet worden uitgesloten",
    "cannot be excluded", "cannot be ruled out", "not excluded",
    "not entirely excluded", "cannot exclude",
    "nicht auszuschliessen", "nicht ausgeschlossen",
    "non exclu", "ne peut etre exclu",
    "non si puo escludere", "non escludibile",
)

# Hedges. Present but uncertain: keep as a positive, flagged.
UNCERTAINTY_CUES: tuple[str, ...] = (
    "probable", "posible", "posiblemente", "sugestivo de", "sugiere",
    "compatible con", "podria corresponder", "sospecha de", "dudoso",
    "mogelijk", "verdenking op", "vermoedelijk", "suspect",
    "possible", "probable", "suspicious for", "suggestive of", "likely",
    "may represent", "questionable", "equivocal", "cannot be excluded",
    "moglich", "verdacht auf", "wahrscheinlich",
    "possible", "probablement", "suspicion de",
    "possibile", "probabile", "sospetto",
)

# A cue's reach ends here: a new clause, or an adversative that flips polarity.
TERMINATORS: tuple[str, ...] = (
    ".", ";", ":", "\n",
    " pero ", " aunque ", " salvo ", " excepto ",
    " maar ", " echter ", " behoudens ",
    " but ", " however ", " although ", " except ", " aside from ",
    " aber ", " jedoch ",
    " mais ", " cependant ",
    " ma ", " pero ", " tuttavia ",
)

# How far a cue reaches when no terminator intervenes. Generous on purpose:
# "sin caracteres propios de rotura" is 26 characters from cue to finding, and
# list negations run longer still.
MAX_SCOPE_CHARS = 120


def strip_accents(text: str) -> str:
    """Fold accents so 'senal' matches 'señal' and 'poplíteos' matches 'popliteos'.

    Reports are inconsistently accented across sites and keyboards, and an
    accent-sensitive pattern fails on half of them for no clinical reason.
    """
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalise(text: str) -> str:
    """Lowercase, accent-folded, whitespace-collapsed. Length is NOT preserved
    for whitespace runs, so offsets are only valid within the normalised text."""
    return re.sub(r"\s+", " ", strip_accents(text).lower())


def _boundary_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Alternation with word boundaries on BOTH sides, longest-first.

    Longest-first matters: without it "sin" matches before "sin signos de" and
    the scope starts in the wrong place. Boundaries on both sides matter even
    more: "no" inside "nodular" and "sin" inside "sinovitis" are exactly the
    silent failures this module exists to prevent.
    """
    ordered = sorted({normalise(p) for p in phrases}, key=len, reverse=True)
    alternation = "|".join(re.escape(p) for p in ordered)
    return re.compile(r"(?<!\w)(?:" + alternation + r")(?!\w)")


_NEGATION_RE = _boundary_pattern(NEGATION_CUES)
_PSEUDO_RE = _boundary_pattern(PSEUDO_NEGATION)
_UNCERTAIN_RE = _boundary_pattern(UNCERTAINTY_CUES)


@dataclass(frozen=True)
class Scope:
    start: int
    end: int
    cue: str


def _pseudo_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _PSEUDO_RE.finditer(text)]


def negation_scopes(text: str) -> list[Scope]:
    """Character ranges of `text` (already normalised) under negation."""
    pseudo = _pseudo_spans(text)
    scopes: list[Scope] = []

    for match in _NEGATION_RE.finditer(text):
        # A cue inside a pseudo-negation phrase is not a negation.
        if any(start <= match.start() < end for start, end in pseudo):
            continue

        scope_start = match.end()
        scope_end = min(len(text), scope_start + MAX_SCOPE_CHARS)

        # Closed early by the first terminator.
        for terminator in TERMINATORS:
            position = text.find(terminator, scope_start, scope_end)
            if position != -1:
                scope_end = min(scope_end, position)

        scopes.append(Scope(scope_start, scope_end, match.group(0)))

    return scopes


def is_negated(text: str, start: int, end: int) -> bool:
    """Whether the span [start, end) of normalised `text` is negated.

    A span counts as negated if a cue's scope covers where it begins. Using the
    start rather than requiring full containment matters for list negations,
    where the scope may end mid-phrase.
    """
    return any(scope.start <= start < scope.end for scope in negation_scopes(text))


def is_uncertain(text: str, start: int, end: int, window: int = 60) -> bool:
    """Whether a hedge precedes the span closely enough to qualify it."""
    left = max(0, start - window)
    return bool(_UNCERTAIN_RE.search(text, left, start))
