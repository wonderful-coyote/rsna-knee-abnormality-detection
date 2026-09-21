"""Model-based label extraction from reports, via the Batch API.

Why a model at all, when rules exist: the corpus spans roughly a dozen
languages and the lexicon covers seven. Negation, hedging and section structure
all vary by language and by site. A model handles paraphrase and unfamiliar
phrasing that no lexicon will cover in the time available.

Why the Batch API: 4,349 reports is the definition of a non-latency-sensitive
bulk job, and batches run at 50% of standard price. Results come back in
arbitrary order, so everything here is keyed by custom_id.

ON THE COMPETITION RULES. External tools are permitted (2.6.b) provided they
are "reasonably accessible to all" at "minimal cost"; the rules name a small
LLM subscription as an acceptable example. This job costs a few tens of
dollars, far below a prize. Two obligations follow if you win: the model and
how to procure it must be identified (2.8.a.a), and the derived labels must
ship with the training code so the result is reproducible. Keep
`label_source.json` from `write_manifest` with the labels.

This runs OFFLINE, once, in a training-side notebook with internet enabled.
The submission notebook never calls it.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .. import config

MODEL = "claude-opus-5"

# JSON keys cannot carry the label names comfortably ("Baker's", "PF OA"), so
# the schema uses slugs and they are mapped back on the way out.
LABEL_KEYS: dict[str, str] = {
    "ACL": "acl",
    "MCL": "mcl",
    "Medial Meniscus": "medial_meniscus",
    "Lateral Meniscus": "lateral_meniscus",
    "Medial OA": "medial_oa",
    "Lateral OA": "lateral_oa",
    "PF OA": "pf_oa",
    "Effusion": "effusion",
    "Synovitis": "synovitis",
    "Baker's": "bakers",
    "Contusion": "contusion",
    "Fracture": "fracture",
}
KEY_TO_LABEL = {v: k for k, v in LABEL_KEYS.items()}

VERDICTS = ("present", "absent", "not_mentioned")

SYSTEM = """You extract structured findings from knee MRI radiology reports.

The reports are in many languages (Spanish, Dutch, English, German, French, \
Italian, Portuguese and others). Read them in whatever language they are in. \
Do not translate, just extract.

For each of the twelve findings, answer with exactly one of:
  present       - the report states this finding IS present
  absent        - the report explicitly states this finding is NOT present
  not_mentioned - the report does not address this finding either way

Rules that matter:

1. Use ONLY the findings/results/impression sections. A referring question or \
clinical indication ("Diagnostic question: meniscal tear?") is what the \
clinician suspected, NOT a finding. If the findings section is empty, every \
answer is not_mentioned and has_findings is false.
2. An explicit denial is "absent", not "not_mentioned". "No joint effusion" \
means absent.
3. A hedge ("possible", "cannot be excluded", "suggestive of") counts as \
present. Set uncertain to true when the report's main findings are hedged.
4. "absent" and "not_mentioned" are different and the difference matters. Do \
not collapse them.
5. Degenerative change, chondral loss or joint space narrowing in a named \
compartment counts as osteoarthritis for that compartment. Patellar \
chondromalacia or chondropathy counts as PF OA.
6. Bone marrow oedema, bone bruise and bone contusion all count as Contusion.
7. A popliteal cyst is a Baker's cyst.
8. Report what the text says, even where you would have read the images \
differently. You are reading a report, not a scan."""

PROMPT_TEMPLATE = """Extract the twelve findings from this knee MRI report.

<report>
{report}
</report>"""


def response_schema() -> dict:
    properties = {
        key: {"type": "string", "enum": list(VERDICTS)} for key in LABEL_KEYS.values()
    }
    properties["language"] = {
        "type": "string",
        "description": "ISO 639-1 code of the report's language, best guess",
    }
    properties["has_findings"] = {
        "type": "boolean",
        "description": "false when the report carries no findings section content",
    }
    properties["uncertain"] = {
        "type": "boolean",
        "description": "true when the main findings are hedged",
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_params(report: str, max_tokens: int = 1024) -> dict:
    """Messages-API params for one report."""
    return {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": SYSTEM,
        "messages": [
            {"role": "user", "content": PROMPT_TEMPLATE.format(report=report or "")}
        ],
        "output_config": {"format": {"type": "json_schema", "schema": response_schema()}},
    }


# --- Batch submission ------------------------------------------------------
_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")


def _custom_id(study_id: str, index: int) -> str:
    """custom_id must be filename-safe; a StudyInstanceUID is dots and digits.

    The index keeps it unique even if two UIDs collapse to the same safe form,
    and the mapping back is kept explicitly rather than reconstructed.
    """
    return f"r{index}-{_SAFE_ID.sub('_', str(study_id))[:48]}"


def build_batch(frame, report_column: str = "Report", id_column: str | None = None):
    """Returns (requests, id_map). Import of the SDK is deferred so that the
    rest of this package works in an environment without it."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    id_column = id_column or config.ID_COLUMN
    requests, id_map = [], {}

    for index, (_, row) in enumerate(frame.iterrows()):
        custom_id = _custom_id(row[id_column], index)
        id_map[custom_id] = row[id_column]
        requests.append(
            Request(
                custom_id=custom_id,
                params=MessageCreateParamsNonStreaming(
                    **build_params(row.get(report_column) or "")
                ),
            )
        )
    return requests, id_map


def submit(requests, client=None):
    import anthropic

    client = client or anthropic.Anthropic()
    batch = client.messages.batches.create(requests=requests)
    print(f"batch {batch.id}: {batch.processing_status}")
    return batch


def wait(batch_id: str, client=None, poll_seconds: int = 60):
    import anthropic

    client = client or anthropic.Anthropic()
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            print(
                f"ended: {batch.request_counts.succeeded} succeeded, "
                f"{batch.request_counts.errored} errored"
            )
            return batch
        print(f"  {batch.processing_status}: {batch.request_counts.processing} in flight")
        time.sleep(poll_seconds)


@dataclass
class Extraction:
    study_id: str
    verdicts: dict[str, str]
    language: str | None
    has_findings: bool
    uncertain: bool
    error: str | None = None


def parse_message_text(text: str) -> dict:
    """Parse one response body.

    output_config.format guarantees valid JSON, but a response truncated at
    max_tokens does not reach the parser, so this stays defensive rather than
    trusting the guarantee and failing the whole batch on one long report.
    """
    return json.loads(text)


def collect(batch_id: str, id_map: dict[str, str], client=None) -> list[Extraction]:
    import anthropic

    client = client or anthropic.Anthropic()
    out: list[Extraction] = []

    for result in client.messages.batches.results(batch_id):
        study_id = id_map.get(result.custom_id, result.custom_id)

        if result.result.type != "succeeded":
            out.append(
                Extraction(study_id, {}, None, False, False, error=result.result.type)
            )
            continue

        message = result.result.message
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            payload = parse_message_text(text)
        except json.JSONDecodeError as exc:
            out.append(Extraction(study_id, {}, None, False, False, error=f"parse: {exc}"))
            continue

        verdicts = {
            label: payload.get(key, "not_mentioned") for label, key in LABEL_KEYS.items()
        }
        out.append(
            Extraction(
                study_id=study_id,
                verdicts=verdicts,
                language=payload.get("language"),
                has_findings=bool(payload.get("has_findings", True)),
                uncertain=bool(payload.get("uncertain", False)),
            )
        )
    return out


def to_frame(extractions: list[Extraction], id_column: str | None = None):
    """Verdicts to the same 0/1/None shape the rule extractor produces."""
    import pandas as pd

    id_column = id_column or config.ID_COLUMN
    mapping = {"present": 1, "absent": 0, "not_mentioned": None}
    rows = []
    for item in extractions:
        record = {
            id_column: item.study_id,
            "language": item.language,
            "has_findings": item.has_findings,
            "uncertain": item.uncertain,
            "error": item.error,
        }
        for label in config.LABELS:
            verdict = item.verdicts.get(label, "not_mentioned")
            record[label] = mapping.get(verdict)
            record[f"{label}__verdict"] = verdict
        rows.append(record)
    return pd.DataFrame(rows)


def write_manifest(path: Path, batch_id: str, n_reports: int) -> None:
    """Provenance for the winner's-obligations paperwork.

    Rule 2.8.a.a requires identifying commercially available software used to
    produce a winning submission. Writing it down now costs nothing;
    reconstructing it in November costs a prize.
    """
    path.write_text(
        json.dumps(
            {
                "tool": "Anthropic Claude Messages Batch API",
                "model": MODEL,
                "procurement": "https://console.anthropic.com - standard API pricing",
                "batch_id": batch_id,
                "n_reports": n_reports,
                "purpose": "deriving training labels from radiology reports",
                "prompt_system": SYSTEM,
                "prompt_template": PROMPT_TEMPLATE,
                "response_schema": response_schema(),
            },
            indent=2,
        )
    )
