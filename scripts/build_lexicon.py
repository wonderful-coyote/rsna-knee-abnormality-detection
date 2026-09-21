"""Emit resources/lexicon/findings.csv.

The lexicon lives as a CSV so a clinician or a translator can extend it without
touching Python. This script is how the starter set was produced; edit the CSV
directly afterwards, or edit here and re-emit if you are adding a language
wholesale.

Two kinds of entry:

  direct    - the term alone asserts the finding ("derrame articular")
  anatomy   - names a structure ("menisco medial")
  pathology - names a lesion ("rotura")

A finding with `direct` terms fires on any non-negated direct match. A finding
with anatomy/pathology terms requires BOTH within a window, which is what stops
"rotura del ligamento cruzado anterior" from also labelling a meniscal tear.

COVERAGE IS A STARTER, NOT A FINISHED JOB. Seven languages are represented;
RSNA says roughly a dozen are present. The disagreement queue is how you find
what is missing: a language the lexicon does not cover shows up as rules saying
negative while the model says positive, across many studies at once.
"""

from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "resources" / "lexicon" / "findings.csv"

# Shared lesion vocabulary, reused by the ligament and meniscus findings.
TEAR = {
    "es": ["rotura", "ruptura", "desgarro", "rotura completa", "rotura parcial", "lesion"],
    "pt": ["rotura", "ruptura", "lesao"],
    "nl": ["scheur", "ruptuur", "gescheurd", "laesie", "meniscusscheur"],
    "en": ["tear", "rupture", "torn", "disruption", "lesion"],
    "de": ["riss", "ruptur", "laesion", "rissbildung"],
    "fr": ["rupture", "dechirure", "fissure", "lesion"],
    "it": ["rottura", "lacerazione", "lesione"],
}

FINDINGS: dict[str, dict[str, dict[str, list[str]]]] = {
    "ACL": {
        "anatomy": {
            "es": ["ligamento cruzado anterior", "lca"],
            "pt": ["ligamento cruzado anterior", "lca"],
            "nl": ["voorste kruisband", "vkb"],
            "en": ["anterior cruciate ligament", "acl"],
            "de": ["vorderes kreuzband", "vkb"],
            "fr": ["ligament croise anterieur", "lca"],
            "it": ["legamento crociato anteriore", "lca"],
        },
        "pathology": TEAR,
    },
    "MCL": {
        "anatomy": {
            "es": ["ligamento colateral medial", "ligamento lateral interno", "lli",
                   "ligamento colateral interno"],
            "pt": ["ligamento colateral medial"],
            "nl": ["mediale collaterale band", "mediale band", "mcl"],
            "en": ["medial collateral ligament", "mcl"],
            "de": ["innenband", "mediales kollateralband"],
            "fr": ["ligament collateral medial", "ligament lateral interne"],
            "it": ["legamento collaterale mediale"],
        },
        "pathology": TEAR,
    },
    "Medial Meniscus": {
        "anatomy": {
            "es": ["menisco medial", "menisco interno", "cuerno posterior del menisco medial",
                   "cuerno posterior del menisco interno"],
            "pt": ["menisco medial", "menisco interno"],
            "nl": ["mediale meniscus", "binnenmeniscus"],
            "en": ["medial meniscus"],
            "de": ["innenmeniskus", "medialer meniskus"],
            "fr": ["menisque interne", "menisque medial"],
            "it": ["menisco mediale", "menisco interno"],
        },
        "pathology": TEAR,
    },
    "Lateral Meniscus": {
        "anatomy": {
            "es": ["menisco lateral", "menisco externo"],
            "pt": ["menisco lateral", "menisco externo"],
            "nl": ["laterale meniscus", "buitenmeniscus"],
            "en": ["lateral meniscus"],
            "de": ["aussenmeniskus", "lateraler meniskus"],
            "fr": ["menisque externe", "menisque lateral"],
            "it": ["menisco laterale", "menisco esterno"],
        },
        "pathology": TEAR,
    },
    "Medial OA": {
        "direct": {
            "es": ["artrosis femorotibial medial", "artrosis femorotibial interna",
                   "gonartrosis medial", "artrosis del compartimento medial",
                   "artrosis compartimental medial"],
            "pt": ["artrose femorotibial medial"],
            "nl": ["mediale gonartrose", "mediale artrose", "artrose mediaal compartiment"],
            "en": ["medial compartment osteoarthritis", "medial femorotibial osteoarthritis",
                   "medial compartment degenerative change"],
            "de": ["mediale gonarthrose", "innere gonarthrose"],
            "fr": ["arthrose femoro-tibiale interne", "gonarthrose interne"],
            "it": ["artrosi femoro-tibiale mediale", "gonartrosi mediale"],
        },
    },
    "Lateral OA": {
        "direct": {
            "es": ["artrosis femorotibial lateral", "artrosis femorotibial externa",
                   "gonartrosis lateral", "artrosis del compartimento lateral",
                   "artrosis compartimental lateral"],
            "pt": ["artrose femorotibial lateral"],
            "nl": ["laterale gonartrose", "laterale artrose", "artrose lateraal compartiment"],
            "en": ["lateral compartment osteoarthritis", "lateral femorotibial osteoarthritis",
                   "lateral compartment degenerative change"],
            "de": ["laterale gonarthrose", "aussere gonarthrose"],
            "fr": ["arthrose femoro-tibiale externe", "gonarthrose externe"],
            "it": ["artrosi femoro-tibiale laterale", "gonartrosi laterale"],
        },
    },
    "PF OA": {
        "direct": {
            "es": ["artrosis femoropatelar", "artrosis femoro-patelar",
                   "condropatia rotuliana", "condropatia patelar", "sindrome femoropatelar"],
            "pt": ["artrose femoropatelar", "condropatia patelar"],
            "nl": ["patellofemorale artrose", "retropatellaire artrose", "chondropathie patellae"],
            "en": ["patellofemoral osteoarthritis", "patellofemoral degenerative change",
                   "retropatellar osteoarthritis", "chondromalacia patellae"],
            "de": ["retropatellararthrose", "femoropatellararthrose", "chondropathia patellae"],
            "fr": ["arthrose femoro-patellaire", "chondropathie rotulienne"],
            "it": ["artrosi femoro-rotulea", "condropatia rotulea"],
        },
    },
    "Effusion": {
        "direct": {
            "es": ["derrame articular", "derrame", "hidrartros"],
            "pt": ["derrame articular", "derrame"],
            "nl": ["gewrichtsvocht", "vocht in het gewricht", "hydrops", "gewrichtseffusie"],
            "en": ["joint effusion", "effusion", "joint fluid"],
            "de": ["gelenkerguss", "erguss", "kniegelenkserguss"],
            "fr": ["epanchement articulaire", "epanchement", "hydarthrose"],
            "it": ["versamento articolare", "versamento"],
        },
    },
    "Synovitis": {
        "direct": {
            "es": ["sinovitis", "engrosamiento sinovial", "proliferacion sinovial"],
            "pt": ["sinovite", "espessamento sinovial"],
            "nl": ["synovitis", "synoviale verdikking"],
            "en": ["synovitis", "synovial thickening", "synovial proliferation"],
            "de": ["synovitis", "synovialisverdickung"],
            "fr": ["synovite", "epaississement synovial"],
            "it": ["sinovite", "ispessimento sinoviale"],
        },
    },
    "Baker's": {
        "direct": {
            "es": ["quiste de baker", "quiste poplíteo", "quiste popliteo", "quistes popliteos"],
            "pt": ["cisto de baker", "cisto poplíteo"],
            "nl": ["bakercyste", "baker cyste", "popliteale cyste"],
            "en": ["baker cyst", "bakers cyst", "popliteal cyst"],
            "de": ["bakerzyste", "poplitealzyste", "baker-zyste"],
            "fr": ["kyste de baker", "kyste poplite"],
            "it": ["cisti di baker", "cisti poplitea"],
        },
    },
    "Contusion": {
        "direct": {
            "es": ["contusion osea", "edema oseo", "edema medular oseo", "edema de medula osea"],
            "pt": ["contusao ossea", "edema osseo"],
            "nl": ["botcontusie", "beenmergoedeem", "botoedeem"],
            "en": ["bone contusion", "bone bruise", "bone marrow edema", "bone marrow oedema",
                   "marrow contusion"],
            "de": ["knochenkontusion", "knochenmarkodem", "bone bruise"],
            "fr": ["contusion osseuse", "oedeme osseux", "oedeme medullaire"],
            "it": ["contusione ossea", "edema midollare", "edema osseo"],
        },
    },
    "Fracture": {
        "direct": {
            "es": ["fractura", "trazo de fractura", "fractura por insuficiencia"],
            "pt": ["fratura"],
            "nl": ["fractuur", "breuk"],
            "en": ["fracture", "fracture line"],
            "de": ["fraktur", "frakturlinie"],
            "fr": ["fracture", "trait de fracture"],
            "it": ["frattura"],
        },
    },
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for finding, kinds in FINDINGS.items():
        for kind, by_language in kinds.items():
            for language, terms in by_language.items():
                for term in terms:
                    rows.append(
                        {"finding": finding, "lang": language, "kind": kind, "term": term}
                    )

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["finding", "lang", "kind", "term"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} terms to {OUT}")
    for finding in FINDINGS:
        count = sum(1 for r in rows if r["finding"] == finding)
        kinds = sorted({r["kind"] for r in rows if r["finding"] == finding})
        print(f"  {finding:20} {count:>4} terms  {kinds}")


if __name__ == "__main__":
    main()
