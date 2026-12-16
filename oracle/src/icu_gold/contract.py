"""Two-task annotation contract: verbatim RealICU 1A/1B plus local metadata.

v1 (``annotation.py``) targeted the public demo, which ships a header-only
``NOTEEVENTS.csv``.  Hindsight status without narrative is a weak teacher, so
this version carries notes and the per-category availability policy they need.

Three things live here and nowhere else, so that a backend swap cannot change
the labelling protocol:

* :data:`SCHEMA` - what a valid answer looks like, also passed to the model as
  a structured-output schema.
* :data:`PROMPT` - the assessment instructions.
* :func:`validate_result` - the deterministic checks.  The model states which
  evidence it treated as contemporaneous; this module recomputes it from the
  stored availability times and rejects disagreement.  Self-reported
  provenance is never taken on trust.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator

VERSION = "icu-gold-v2"  # Payload/schema version; the prompt is versioned separately.
#: Payload v3 (information parity, 2026-11-27; the planning note PLAN_PARITY.md step 4): v2 plus the agent's monitor view,
#: the raw hour before each requested window end, medication orders, the agent's nursing items, the hospital service
#: and the ICU admission clock time. Read with prompt v8; a v2 payload still gets v7, byte for byte.
VERSION_V3 = "icu-gold-v3"
PROMPT_VERSION_V8 = "icu-gold-realicu-1ab-v8"
#: Payload v4 (2026-12-03; the agent reads every input of the LightGBM model's four calls): v3 with minute blocks
#: of two and a half hours before each requested window end instead of one hour. Read with prompt v9, which says so;
#: otherwise v8 word for word. v3 payloads (the parity pilot) still get v8.
VERSION_V4 = "icu-gold-v4"
PROMPT_VERSION_V9 = "icu-gold-realicu-1ab-v9"
#: v5 (2026-09-18): source row ids ("src") are no longer rendered - 24.6% of every
#: request's characters, never used by the model. Instructions unchanged from v4.
#: v6 (2026-09-23): three answers - ANSWER_SET takes insufficient_data out of use
#: for the overall label and every domain, as for the physician and the blinded agent.
#: 1A itself is unchanged (verbatim); the domain paragraph no longer offers abstention.
#: v7 (2026-09-29): the Oracle may answer insufficient_data again (ORACLE_ANSWER_SET,
#: and the domain paragraph names "the same answer set"); physicians and the blinded agent
#: still answer three. Everything else is v6, byte for byte.
PROMPT_VERSION = "icu-gold-realicu-1ab-v7"
#: The opt-in variants were removed on 2026-11-25: v8-v10 (``ICU_GOLD_ORACLE_VARIANT=actions``, our 1C/1D,
#: 2026-09-29 to 10-06), the v6 replay (``=v6``, 2026-10-20) and an ``antimicrobial`` pilot. Runs they
#: labelled stay readable; git history keeps the prompts (tag pre-legacy-cleanup-2026-11-25). One prompt: v7.
assert not os.environ.get("ICU_GOLD_ORACLE_VARIANT", "").strip(), \
    "ICU_GOLD_ORACLE_VARIANT is gone (2026-11-25): the Oracle has one prompt, v7"
#: The teacher the current labels come from (the frozen Oracle: Gemini 3.8 Flash on Vertex, effort high).
#: With PROMPT_VERSION it defines "latest" for the review console's Latest-only switch and which
#: development run a status run is compared against; bump both together when the labelling moves on.
CURRENT_TEACHER = {"backend": "vertex", "model": "gemini-3.8-flash", "effort": "high"}
# The label definitions live in one place for every arm - the Oracle here, the
# blinded agent in agent, the physician console. See label_definitions.
from .label_definitions import (ORACLE_ANSWER_SET, STATUSES as ORACLE_STATUSES,  # noqa: E402
                                ANSWER_STATUSES, DOMAIN_REPORTING,
                                ORACLE_DOMAIN_REPORTING, OUTPUT_MAPPING,
                                PROBLEM_CHANGES, PROBLEM_DOMAINS, PROBLEM_REPORTING,
                                PROBLEM_STATES, REALICU_1A_1B as REALICU_ASSESSMENT)
PROMPT_PROVENANCE = {
    "prompt_version": PROMPT_VERSION,
    "upstream_commit": "1cc3e3184b9a7a33b3de7c8d57e7404fa1e07083",
    "upstream_url": "https://github.com/chengzhi-leo/RealICU-Bench/blob/"
                    "1cc3e3184b9a7a33b3de7c8d57e7404fa1e07083/prompts/oracle_prompt.py",
    "verbatim_sections": ["1A. Current Status", "1B. Active Problems and Risk Factors"],
    "verbatim_sections_sha256": hashlib.sha256(
        REALICU_ASSESSMENT.encode("utf-8")).hexdigest(),
    "prompt_layout": "instructions, patient, dictionary, events, notes, "
                     "then the requested windows last - a stable prefix per "
                     "patient, so chunk 2..n hit the input cache",
    "local_extensions": ["MIMIC-III context", "multi-window JSON schema",
                         "problem identity and change", "evidence availability",
                         "per-domain status (the four 1A domains reported separately)",
                         "insufficient_data for the Oracle only (v7; v6 had three answers)"],
}
STATUSES = list(ORACLE_STATUSES)          # v7: the four 1A labels, insufficient_data included
CHANGES = list(PROBLEM_CHANGES)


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
    "domain": {"type": "string", "enum": list(PROBLEM_DOMAINS)},
    "state": {"type": "string", "enum": list(PROBLEM_STATES)},
    "change": {"type": "string", "enum": CHANGES},
    "rationale": STRING,
    **EVIDENCE,
})
#: v4. 1A already reasons across four domains and then synthesises; this
#: records the four intermediate judgements instead of discarding them. It is a
#: local output extension: the upstream instruction text is unchanged, and the
#: overall ``patient_status`` remains the single label 1A defines. Written
#: before ``patient_status`` in the schema so the model states the domains
#: first and the synthesis second, the order 1A asks for.
DOMAIN_STATUS = object_schema({
    "label": {"type": "string", "enum": STATUSES},
    "rationale": STRING,
})
STATUS_DOMAINS = ["hemodynamic", "respiratory", "renal_metabolic", "neurological"]
WINDOW = object_schema({
    "window_id": STRING,
    "domain_status": object_schema({d: DOMAIN_STATUS for d in STATUS_DOMAINS}),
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

PROMPT = """You are an offline ICU research annotator producing hindsight reference
labels from the MIMIC-III clinical database. Assess only PATIENT STATUS and
ACUTE PROBLEMS, for every requested window. Use the supplied data only. Do not
use tools, browse, execute commands, or read files. These are retrospective
research annotations, not bedside advice: do not recommend actions and do not
produce red flags. Return only JSON conforming to the output schema.

CONTEXT YOU RECEIVE
Selected structured observations across the ENTIRE ICU stay, the supplied
pre-ICU laboratory history, and the clinical notes of this hospital
admission, including notes written after the requested windows and (where
present) the discharge summary. This is deliberate hindsight: you are the
teacher, not the online model. The context is full-stay in TIME but is NOT a
complete record. Do not invent diagnoses and do not read a missing
medication or device row as proof that therapy stopped.

## PART 1 — PATIENT ASSESSMENT

""" + REALICU_ASSESSMENT + """

## ICU GOLD OUTPUT EXTENSIONS (not part of the authors' 1A/1B instructions)
""" + OUTPUT_MAPPING + """

""" + ORACLE_ANSWER_SET + """

""" + ORACLE_DOMAIN_REPORTING + """

""" + PROBLEM_REPORTING + """

## ICU GOLD EVIDENCE AND TIME CONTRACT (local output extension)
Times are minutes from ICU admission; negative values precede it. A window is
[start,end) and is assessed at end.
Structured events are pipe-delimited: id|t|a|k|v|u|extra. t is clinical time; a
is a conservative availability time; an empty a means availability is unknown.
k indexes the measurement dictionary. Values are in canonical units except where
extra contains "sup":1, which marks a supplementary chart item carried in its
source unit. Notes are listed separately with their own id, t, a, category and
text.
available_evidence_ids may ONLY cite records with t < end AND a present AND
a < end. Everything else - later records, and records whose release time is
unknown, including all laboratory results and date-only notes - belongs in
hindsight_or_unknown_availability_ids. Later evidence may clarify what was
happening earlier; it does not make it observable then. Cite real ids for every
status and every problem, and never place one id in both lists.
Give a brief evidence-and-uncertainty explanation per label, not an extended
reasoning trace. The windows to assess are listed at the END of this input,
after the record: return one object for every one of them, in that order, and
do not stop early.
"""


#: Hash of the full active instruction text, so a prompt audit does not depend
#: on re-reading this file at the version it happened to be.
PROMPT_PROVENANCE["instructions_sha256"] = hashlib.sha256(
    PROMPT.encode("utf-8")).hexdigest()

#: v8 (2026-11-27, information parity): the context paragraph names the new sources, and the time contract says
#: how monitor records are timed. 1A/1B and every other paragraph are v7 word for word.
_V7_CONTEXT = """Selected structured observations across the ENTIRE ICU stay, the supplied
pre-ICU laboratory history, and the clinical notes of this hospital
admission, including notes written after the requested windows and (where
present) the discharge summary."""
_V8_CONTEXT = """Selected structured observations across the ENTIRE ICU stay (including the
nursing assessment, medication orders and the hospital service), the supplied
pre-ICU laboratory history, the bedside monitor (one record per half hour with
vital signs and an ECG line, and every minute of the hour before each requested
window end), and the clinical notes of this hospital admission, including notes
written after the requested windows and (where present) the discharge summary."""
_V7_NOTES = "Notes are listed separately with their own id, t, a, category and\ntext."
_V8_NOTES = ("Notes are listed separately with their own id, t, a, category and\ntext. Monitor records "
             "(ids m...) and the minute blocks before each requested window\nend (ids r...) are listed "
             "separately too; their t is the first and a the last\nminute they cover.")
assert _V7_CONTEXT in PROMPT and _V7_NOTES in PROMPT
PROMPT_V8 = PROMPT.replace(_V7_CONTEXT, _V8_CONTEXT).replace(_V7_NOTES, _V8_NOTES)
_V9_CONTEXT = _V8_CONTEXT.replace("""vital signs and an ECG line, and every minute of the hour before each requested
window end)""", """vital signs and an ECG line, and every minute of the two and a half hours before
each requested window end)""")
assert _V9_CONTEXT != _V8_CONTEXT
PROMPT_V9 = PROMPT.replace(_V7_CONTEXT, _V9_CONTEXT).replace(_V7_NOTES, _V8_NOTES)
PROMPT_PROVENANCE_V8 = dict(PROMPT_PROVENANCE, prompt_version=PROMPT_VERSION_V8,
                            instructions_sha256=hashlib.sha256(PROMPT_V8.encode("utf-8")).hexdigest(),
                            local_extensions=[*PROMPT_PROVENANCE["local_extensions"],
                                              "information parity with the agent (v8): monitor view, minute "
                                              "blocks, orders, nursing items, hospital service, admission clock"])
PROMPT_PROVENANCE_V9 = dict(PROMPT_PROVENANCE_V8, prompt_version=PROMPT_VERSION_V9,
                            instructions_sha256=hashlib.sha256(PROMPT_V9.encode("utf-8")).hexdigest(),
                            local_extensions=[*PROMPT_PROVENANCE_V8["local_extensions"],
                                              "minute blocks of two and a half hours before each window end (v9)"])


def is_v3(payload) -> bool:
    """A parity payload (v3 or v4): monitor records, minute blocks, orders, nursing items. The name stays from v3."""
    return payload.get("version") in (VERSION_V3, VERSION_V4)


def prompt_for(payload) -> str:
    if payload.get("version") == VERSION_V4:
        return PROMPT_V9
    return PROMPT_V8 if is_v3(payload) else PROMPT


def provenance_for(payload) -> dict:
    if payload.get("version") == VERSION_V4:
        return PROMPT_PROVENANCE_V9
    return PROMPT_PROVENANCE_V8 if is_v3(payload) else PROMPT_PROVENANCE


def payload_records(payload) -> dict:
    """Every citable record by id: events, notes and, in payload v3, the monitor records and minute blocks."""
    return {r["id"]: r for r in [*payload["events"], *payload["notes"],
                                 *payload.get("monitor", []), *payload.get("monitor_raw", [])]}


#: The Oracle's task as the physician console shows it before and during the Oracle check (2026-11-11): the key
#: passages of the prompt, on the first page and in the review guide. Excerpts of PROMPT v7, word for word: (key,
#: heading, text, phrases the page highlights, layout, our own note under it or ""). "para" text is shown with its
#: line breaks joined; "lines" keeps 1A's bullet lines. The notes are the console's words, not the prompt's, and the
#: page sets them apart. Only role, context and 1A (same day; the first draft had six). Left out: the answer-set,
#: domain and time paragraphs, the JSON schema, 1B (the problem list is never shown) and the evidence-id rules.
_ORACLE_TASK_V7 = (
    ("role", "Its role",
     "You are an offline ICU research annotator producing hindsight reference\nlabels from the MIMIC-III "
     "clinical database.",
     ["hindsight reference labels"], "para", ""),
    ("context", "The provided context",
     PROMPT[PROMPT.find("Selected structured observations"):PROMPT.find("## PART 1")].strip()
     if PROMPT_VERSION == "icu-gold-realicu-1ab-v7" else "",
     ["ENTIRE ICU stay", "including notes written after the requested windows",
      "the discharge summary", "deliberate hindsight", "NOT a complete record"], "para",
     "You read the same: the whole stay, the discharge summary in the synopsis at the top, notes filed later "
     "marked as such."),
    ("question", "The question · RealICU 1A, as its authors wrote it",
     REALICU_ASSESSMENT.split("### 1B.")[0].replace("### 1A. Current Status", "").strip(),
     ["weighted by the relative clinical importance of each domain for this specific patient",
      "relative to the provided context", "no meaningful change in either direction"], "lines", ""),
)


def _joined(text: str) -> str:
    return " ".join(text.split())


def oracle_task() -> dict | None:
    """The excerpts above for the console, or None when the active prompt is not v7 (another variant's text
    differs, and the page must not show a sentence the Oracle never read). Every excerpt and every highlighted
    phrase is checked against PROMPT here, so a prompt edit fails loudly instead of drifting."""
    if PROMPT_VERSION != "icu-gold-realicu-1ab-v7":
        return None
    whole = _joined(PROMPT)
    sections = []
    for key, heading, text, marks, layout, note in _ORACLE_TASK_V7:
        shown = _joined(text) if layout == "para" else "\n".join(l.strip() for l in text.splitlines() if l.strip())
        assert text and _joined(text) in whole, f"oracle_task: {key} is not in PROMPT"
        assert all(m in shown for m in marks), f"oracle_task: a highlight of {key} is not in its text"
        sections.append({"key": key, "heading": heading, "text": shown, "marks": marks, "layout": layout,
                         "note": note})
    return {"prompt_version": PROMPT_VERSION,
            "instructions_sha256": PROMPT_PROVENANCE["instructions_sha256"], "sections": sections}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def is_available(record, cutoff):
    """One rule for events and notes alike. ``a=None`` never counts as known."""
    return (record["t"] < cutoff and record.get("a") is not None
            and record["a"] < cutoff)


#: Kept in payload.json for provenance, never rendered. The model cites records by
#: their e/n id, and resolve_evidence maps ids back to the payload, so a source row id
#: ("src": "LABEVENTS:4420019") is pure bookkeeping - measured at 24.6% of every
#: request's characters on batch2 before it was dropped (prompt v5).
NOT_RENDERED = ("src",)


def _note_head(note):
    return {k: v for k, v in note.items() if k != "text" and k not in NOT_RENDERED}


def _event_line(event):
    extra = {k: v for k, v in event.items()
             if k not in ("id", "t", "a", "k", "v", "u", *NOT_RENDERED)}
    return "|".join([
        event["id"], _num(event["t"]), _num(event.get("a")), event["k"],
        "" if event["v"] is None else str(event["v"]), event.get("u") or "",
        canonical_json(extra) if extra else "",
    ]).rstrip("|")


def _num(value):
    if value is None:
        return ""
    return str(int(value)) if float(value) == int(value) else f"{value:.1f}"


#: What a window is, as far as the model is concerned: an interval and a name.
#: ``is_anchor_window`` and ``holds_documented_event`` are derived from
#: ``panel_onsets`` - they mark the half-hour containing the vasopressor start,
#: the intubation, the Sepsis-3 time or the death. Sending them told the teacher
#: where the deterioration was before it read a single value, which is the
#: answer to the question being asked. ``in_review_subsample`` leaks the same
#: thing more weakly, since the subsample is built around those events. All
#: three stay in ``payload.json`` for the console and the target derivation and
#: none of them reaches the prompt.
WINDOW_FIELDS_SENT = ("window_id", "start_min", "end_min")


def _window_for_prompt(window):
    return {k: window[k] for k in WINDOW_FIELDS_SENT}


#: Everything that varies between the chunks of one patient - the requested
#: windows and the keys established by earlier chunks - is rendered after the
#: record, not before it. The instructions, the patient, the dictionary, the
#: events and the notes are then a byte-identical prefix across a patient's
#: chunks, which is what the provider's input cache keys on; with the windows
#: first, ``cached_input_tokens`` was 0 on every measured request. It also puts
#: the question closest to the answer, which is where a long-context model
#: follows it best.
CHUNK_VARYING = ("windows", "established_problem_keys")


def format_prompt(payload):
    """One deterministic string per job, so the cache key is the whole input."""
    metadata = {k: v for k, v in payload.items()
                if k not in ("events", "notes", "dictionary", "grid", "monitor", "monitor_raw", *CHUNK_VARYING)}
    parts = [
        prompt_for(payload),
        "\nPATIENT\n" + canonical_json(metadata),
        "\nMEASUREMENT DICTIONARY\n" + canonical_json(payload["dictionary"]),
        "\nSTRUCTURED EVENTS (chronological, id|t|a|k|v|u|extra)\n"
        + "\n".join(_event_line(e) for e in payload["events"]),
    ]
    if is_v3(payload) and payload.get("monitor"):
        from .monitor_view import HEADER  # noqa: PLC0415
        parts.append("\nBEDSIDE MONITOR (id|t|a, then the half hour; " + HEADER + ")\n" + "\n".join(
            f'{m["id"]}|{_num(m["t"])}|{_num(m["a"])}\n' + m["text"] for m in payload["monitor"]))
    for note in payload["notes"]:
        parts.append("\nNOTE " + canonical_json(_note_head(note)) + "\n" + note["text"].strip())
    if payload.get("established_problem_keys"):
        parts.append("\nESTABLISHED PROBLEM KEYS (assigned to this patient in an "
                     "earlier request; reuse the exact key for the same problem)\n"
                     + canonical_json(payload["established_problem_keys"]))
    if is_v3(payload) and payload.get("monitor_raw"):
        wanted = {w["window_id"] for w in payload["windows"]}
        blocks = [r for r in payload["monitor_raw"] if r["window_id"] in wanted]
        if blocks:
            parts.append("\nMONITOR MINUTES BEFORE EACH REQUESTED WINDOW END (id|t|a, then the minutes)\n"
                         + "\n".join(f'{r["id"]}|{_num(r["t"])}|{_num(r["a"])}\n' + r["text"] for r in blocks))
    windows = [_window_for_prompt(w) for w in payload["windows"]]
    parts.append(f"\nREQUESTED WINDOWS - assess all {len(windows)} of these, in this "
                 f"order, and return exactly {len(windows)} window objects\n"
                 + canonical_json(windows))
    return "\n".join(parts)


def _action_labels(row):
    """1C and 1D as labels that carry evidence (the actions variant only). A time-critical
    "no" may cite nothing: the absence of an indication is not a finding."""
    if "time_critical" not in row:
        return []
    return [row["time_critical"], *row.get("recommended_actions", [])]


def resolve_evidence(payload, result):
    """Recompute which cited records were actually knowable at each cutoff.

    The model is asked to bucket its own evidence, and that answer is kept as a
    self-report - but it is not the authority. Availability is a deterministic
    function of the stored times and the window edge, so it is computed here.
    The first real run disagreed twice in thirty-odd labels: it read a BiPAP
    mask charted 38 minutes before the cutoff as contemporaneous when the row
    was not filed for another 47, and it filed a physician note as hindsight
    that had in fact been released 69 minutes before the cutoff. Those are
    bookkeeping slips in an otherwise sound assessment, and discarding the
    patient over them would throw away the clinical judgement with the
    bookkeeping.

    Two further faults are repaired here rather than thrown away, because both
    appeared the moment the request grew from six windows to eleven: an id cited
    twice, and an id that does not exist in the payload at all. Neither changes
    what the label says; both are bookkeeping. They are dropped and counted, and
    a label left with no surviving citation is marked ``unsupported`` so the
    target derivation can mask that window instead of trusting it.

    Returns a resolved copy, the disagreements and the repairs - all three worth
    reporting, because a model that cannot keep its own accounting straight is a
    model to watch on the leakage question.
    """
    import copy

    resolved = copy.deepcopy(result)
    records = payload_records(payload)
    by_id = {w["window_id"]: w for w in payload["windows"]}
    disagreements, repairs = [], []
    first_domain = {}
    for row in resolved["windows"]:
        for problem in row["acute_problems"]:
            domain = first_domain.setdefault(problem["problem_key"], problem["domain"])
            if problem["domain"] != domain:
                repairs.append({"window_id": row["window_id"], "record_id": None,
                                "fault": "problem_domain_normalised",
                                "problem_key": problem["problem_key"],
                                "from": problem["domain"], "to": domain})
                problem["domain"] = domain
    for row in resolved["windows"]:
        cutoff = by_id[row["window_id"]]["end_min"]
        for label in [row["patient_status"], *row["acute_problems"], *_action_labels(row)]:
            claimed = set(label["available_evidence_ids"])
            cited = label["available_evidence_ids"] + \
                label["hindsight_or_unknown_availability_ids"]
            known, later, seen = [], [], set()
            for rid in cited:
                if rid in seen:
                    repairs.append({"window_id": row["window_id"], "record_id": rid,
                                    "fault": "duplicate_citation"})
                    continue
                seen.add(rid)
                record = records.get(rid)
                if record is None:
                    repairs.append({"window_id": row["window_id"], "record_id": rid,
                                    "fault": "citation_not_in_payload"})
                    continue
                (known if is_available(record, cutoff) else later).append(rid)
                if (rid in claimed) != is_available(record, cutoff):
                    disagreements.append({
                        "window_id": row["window_id"], "record_id": rid,
                        "model_said": "available" if rid in claimed else "hindsight",
                        "actually": "available" if is_available(record, cutoff)
                                    else "hindsight_or_unknown",
                        "t": record["t"], "a": record["a"], "cutoff": cutoff,
                    })
            label["model_claimed_available_ids"] = label["available_evidence_ids"]
            label["available_evidence_ids"] = known
            label["hindsight_or_unknown_availability_ids"] = later
            if not known and not later and label.get("label") not in ("insufficient_data", "no"):
                label["unsupported"] = True
                repairs.append({"window_id": row["window_id"],
                                "record_id": None, "fault": "label_left_unsupported"})
    return resolved, disagreements, repairs


def validate_result(payload, result):
    """Fatal problems only: absent windows, invented ids, unsupported labels.

    Evidence bucketing is not checked here because it is not the model's to get
    right; see :func:`resolve_evidence`.
    """
    errors = [e.message for e in Draft202012Validator(SCHEMA).iter_errors(result)]
    if errors:
        return errors
    if result["patient_alias"] != payload["patient_alias"]:
        errors.append("patient alias mismatch")
    expected = [w["window_id"] for w in payload["windows"]]
    if [w["window_id"] for w in result["windows"]] != expected:
        errors.append("windows missing, duplicated, reordered or unexpected")
        return errors
    records = payload_records(payload)
    keyed_domain = {}
    for target, row in zip(payload["windows"], result["windows"]):
        prefix = target["window_id"] + ": "
        keys = [p["problem_key"] for p in row["acute_problems"]]
        if len(keys) != len(set(keys)):
            errors.append(prefix + "duplicate problem keys")
        if row["acute_problems"] and not row["acute_problems_assessable"]:
            errors.append(prefix + "problems listed but marked unassessable")
        for problem in row["acute_problems"]:
            key, domain = problem["problem_key"], problem["domain"]
            # A key filed under a second domain is bookkeeping, not a wrong label: the
            # domain is only an index (OUTPUT_MAPPING). resolve_evidence keeps the first
            # and records the repair. Fatal until 2026-09-23, when it failed a whole
            # 10-window patient four times over (bacterial_pneumonia, respiratory vs
            # infectious) on requests whose labels were all valid.
            keyed_domain.setdefault(key, domain)
        for label in [row["patient_status"], *row["acute_problems"], *_action_labels(row)]:
            before = label["available_evidence_ids"]
            hindsight = label["hindsight_or_unknown_availability_ids"]
            refs = before + hindsight
            # Duplicate and non-existent ids are repaired in resolve_evidence,
            # not fatal. A label citing nothing at all is different: there is no
            # bookkeeping to fix, the model simply asserted something.
            if not refs and label.get("label") not in ("insufficient_data", "no"):
                errors.append(prefix + "non-abstaining label lacks evidence")
            if refs and not any(rid in records for rid in refs):
                errors.append(prefix + "every cited id is invented")
    return errors


# ---------------------------------------------------------------------------
# Stay orientation summary
# ---------------------------------------------------------------------------
# A separate, smaller job: one narrative per stay, shown to the reviewer before
# they start, so they know what kind of patient this is and where in a 24-hour
# trajectory to look hard.
#
# It is the one place an unvalidated model narrative is put in front of a
# clinician, so it is fenced deliberately. It may describe *what happened and
# when* - documented interventions, measured changes - because the reviewer will
# read all of that in the record anyway. It may not assess direction, and it may
# not hand over a problem list: those are the two things the reviewer is being
# asked for, and a summary that supplies them has answered the exam paper.
# :func:`validate_summary` enforces the direction-word ban rather than trusting
# the instruction.

SUMMARY_VERSION = "icu-gold-orientation-v1"

#: Banned from every free-text field. These are the four labels of task 1A; a
#: summary that uses them is grading the windows instead of orienting the reader.
BANNED_SUMMARY_WORDS = ("improving", "improved", "stable", "deteriorating",
                        "deteriorated", "worsening", "insufficient_data")

TURNING_POINT = object_schema({
    "at_min": {"type": "number"},
    "what": STRING,
    "why_it_matters": STRING,
})
SUMMARY_SCHEMA = object_schema({
    "patient_alias": STRING,
    "one_line": STRING,
    "course": STRING,
    "turning_points": array_schema(TURNING_POINT),
    "where_to_look": array_schema(STRING),
    "caveats": array_schema(STRING),
})

SUMMARY_PROMPT = """You are preparing an ORIENTATION BRIEF for a physician who is about
to review a series of 30-minute windows from this ICU stay, one at a time. Your
brief exists so that they know what kind of patient this is and which parts of
the trajectory deserve close attention. Return only JSON conforming to the
output schema.

You receive the same full-trajectory context as the annotator: structured
observations across the whole ICU stay, admission laboratory results, and the
clinical notes of the hospital admission.

WHAT TO WRITE
one_line: who this patient is and why they are in intensive care, in one
sentence. Include age, sex and the presenting problem.
course: three to six sentences narrating the arc of the stay in plain clinical
language. Say what was done and what the numbers did, with values and times.
turning_points: the moments where the trajectory changed direction or a major
intervention began, with at_min in minutes from ICU admission. Describe the
event and, briefly, why a reviewer should look there. Few and real: an empty
list is better than a padded one.
where_to_look: the specific data a reviewer of THIS patient should follow -
name the measurement, the note type or the drug, not a generality.
caveats: gaps in the record that will make windows hard to assess - unmonitored
stretches, absent laboratory release times, documentation written long after
the event.

WHAT NOT TO WRITE
You are NOT assessing the patient. Do not state or imply a clinical direction
for the stay or for any window: the words improving, stable, deteriorating and
worsening must not appear anywhere in your output, in any form. Do not produce a
problem list, a differential, or a set of diagnoses - naming those is the
reviewer's task and a brief that supplies them has answered the question for
them. Describe events and measurements; leave every judgement to the reader.
Do not invent anything that is not in the record.
"""


def format_summary_prompt(payload):
    """Same context block as the annotation prompt, different instructions."""
    metadata = {k: v for k, v in payload.items()
                if k not in ("events", "notes", "dictionary", "grid", "windows")}
    parts = [
        SUMMARY_PROMPT,
        "\nPATIENT\n" + canonical_json(metadata),
        "\nMEASUREMENT DICTIONARY\n" + canonical_json(payload["dictionary"]),
        "\nSTRUCTURED EVENTS (chronological, id|t|a|k|v|u|extra)\n"
        + "\n".join(_event_line(e) for e in payload["events"]),
    ]
    for note in payload["notes"]:
        parts.append("\nNOTE " + canonical_json(_note_head(note)) + "\n" + note["text"].strip())
    return "\n".join(parts)


def validate_summary(payload, result):
    """Schema, alias, and the direction-word ban. Instructions are not a control."""
    errors = [e.message for e in Draft202012Validator(SUMMARY_SCHEMA).iter_errors(result)]
    if errors:
        return errors
    if result["patient_alias"] != payload["patient_alias"]:
        errors.append("patient alias mismatch")
    blob = " ".join([
        result["one_line"], result["course"], *result["where_to_look"],
        *result["caveats"],
        *[f'{t["what"]} {t["why_it_matters"]}' for t in result["turning_points"]],
    ]).casefold()
    for word in BANNED_SUMMARY_WORDS:
        if word in blob:
            errors.append(f"orientation brief assesses direction: contains '{word}'")
    horizon = payload.get("icu_duration_min_teacher_only")
    for point in result["turning_points"]:
        if horizon is not None and not -48 * 60 <= point["at_min"] <= horizon + 1:
            errors.append(f'turning point at {point["at_min"]} min is outside the stay')
    return errors
