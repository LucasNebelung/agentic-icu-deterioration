"""Assessment-only contract and deterministic evidence validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

VERSION = "demo-smoke-v1"
STATUSES = ["improving", "stable", "deteriorating", "insufficient_data"]


def object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def array_schema(items):
    return {"type": "array", "items": items}


STRING = {"type": "string"}
IDS = array_schema(STRING)
EVIDENCE = {
    "available_evidence_ids": IDS,
    "hindsight_or_unknown_availability_ids": IDS,
}
PROBLEM = object_schema({
    "problem_key": STRING,
    "problem_name": STRING,
    "state": {"type": "string", "enum": ["active", "emerging"]},
    "change": {"type": "string", "enum": ["new", "worsening", "persistent", "improving", "uncertain"]},
    "rationale": STRING,
    **EVIDENCE,
})
WINDOW = object_schema({
    "window_id": STRING,
    "patient_status": object_schema({
        "label": {"type": "string", "enum": STATUSES},
        "rationale": STRING,
        **EVIDENCE,
    }),
    "acute_problems_assessable": {"type": "boolean"},
    "acute_problems": array_schema(PROBLEM),
    "uncertainties": array_schema(STRING),
})
SCHEMA = object_schema({"patient_alias": STRING, "windows": array_schema(WINDOW)})

PROMPT = """You are an offline ICU research annotator applying the RealICU hindsight
approach to the PUBLIC MIMIC-III demo (not the restricted full release).
Assess only PATIENT STATUS and ACUTE PROBLEMS for every requested window.
Use the supplied data only. Do not use tools, browse, execute commands, or read
files. These are research annotations, not bedside advice. Do not recommend
actions or produce red flags. Return only JSON conforming to the output schema.

You receive selected structured observations across the ENTIRE ICU stay and
pre-ICU admission labs where available. No clinical notes, microbiology, imaging
reports or discharge diagnoses are included. The context is full-stay in TIME
but is NOT a complete clinical record. Do not invent missing diagnoses or
interpret a missing medication/device row as proof that therapy stopped.

Patient Status means DIRECTION (improving/stable/deteriorating), not severity.
Assess hemodynamic, respiratory, renal/metabolic and neurological domains, giving
appropriate weight to sedation and treatment confounders. Judge the 30-minute
window ending at the given cutoff, using earlier context as baseline and later
events only as hindsight corroboration. Use insufficient_data if support is
inadequate. Eventual death does not imply deterioration in every earlier window.

Acute Problems are real active or imminent developing problems supported by
specific records, not a generic list of possible complications. An empty list is
valid. Preserve the same short snake_case problem_key for the same problem
across windows. Distinguish new/worsening/persistent/improving/uncertain;
missing observations do not establish onset or resolution. Say assessable=false
when an empty list would merely reflect inadequate evidence. Do not infer
newness solely because this is the first sampled window. Labels are not gold.

EVIDENCE AND TIME CONTRACT:
Times are minutes from ICU admission. A window is [start,end), assessed at end.
Each event line is JSON with id,t,a,k,v,u and optional extra fields. t is clinical
time; a is conservative availability time; null a means unknown availability.
k indexes the measurement dictionary. Values have canonical units for mapped
chart measurements and source units elsewhere. Source IDs point to original rows.
available_evidence_ids may ONLY cite events with t < end AND a != null AND a < end.
All other support, including labs without recorded release time, belongs in
hindsight_or_unknown_availability_ids. Later evidence may clarify the past but
does not establish that a problem was observable then. Cite actual IDs for every
non-abstaining status and every problem. Do not place the same ID in both lists.
For each label give a brief explanation of the evidence and uncertainty, not an
extended reasoning trace. Retain exactly the requested windows, in order.
"""


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def is_available(event, cutoff):
    return (event["t"] < cutoff and event["a"] is not None
            and event["a"] < cutoff)


def format_prompt(payload):
    metadata = {key: value for key, value in payload.items() if key != "events"}
    return (PROMPT + "\nPATIENT AND WINDOWS\n" + canonical_json(metadata)
            + "\nEVENTS (chronological JSONL)\n"
            + "\n".join(canonical_json(e) for e in payload["events"]))


def validate_result(payload, result):
    """Reject absent windows, invented IDs, future leakage and unsupported labels."""
    errors = [e.message for e in Draft202012Validator(SCHEMA).iter_errors(result)]
    if errors:
        return errors
    if result["patient_alias"] != payload["patient_alias"]:
        errors.append("patient alias mismatch")
    expected = [w["window_id"] for w in payload["windows"]]
    if [w["window_id"] for w in result["windows"]] != expected:
        errors.append("windows missing, duplicated, reordered or unexpected")
        return errors
    events = {e["id"]: e for e in payload["events"]}
    for target, row in zip(payload["windows"], result["windows"]):
        keys = [p["problem_key"] for p in row["acute_problems"]]
        if len(keys) != len(set(keys)):
            errors.append(f'{target["window_id"]}: duplicate problem keys')
        labels = [row["patient_status"], *row["acute_problems"]]
        for label in labels:
            before = label["available_evidence_ids"]
            hindsight = label["hindsight_or_unknown_availability_ids"]
            refs = before + hindsight
            prefix = target["window_id"] + ": "
            if len(refs) != len(set(refs)):
                errors.append(prefix + "duplicate/overlapping evidence IDs")
            if not refs and label.get("label") != "insufficient_data":
                errors.append(prefix + "non-abstaining label lacks evidence")
            for eid in refs:
                if eid not in events:
                    errors.append(prefix + "unknown evidence ID " + eid)
                    continue
                available = is_available(events[eid], target["end_min"])
                if eid in before and not available:
                    errors.append(prefix + "unavailable evidence marked available: " + eid)
                if eid in hindsight and available:
                    errors.append(prefix + "available evidence assigned to hindsight: " + eid)
    return errors
