#!/usr/bin/env python3
"""Two-question ICU annotation console, with independent and assisted modes.

Run: python oracle/tools/label_review_gui.py --operator P01

``--oracle-validation <set>`` is the physicians' check of the Oracle (B.Sc.). ``--validation --arm P|PA`` runs
one physician session on the agent's view: every half hour shows the record only as the blinded agent could read
it at the window edge, answered once - alone (P) or with the agent's assessment on screen (PA). See
``Console.validation_payload``. The reader study built on it (``--study``, P vs P+A) was dropped on 2026-11-08 and
archived on 2026-11-25 with its builder and its earlier console (archive/oracle/).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import secrets
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from icu_gold import agent_runs  # noqa: E402
from icu_gold import ml_runs  # noqa: E402
from icu_gold import monitor  # noqa: E402
from icu_gold import orders as medication_orders  # noqa: E402
from icu_gold.milestones import milestones as stay_milestones  # noqa: E402
from icu_gold import label_definitions  # noqa: E402
from icu_gold import contract as oracle_contract  # noqa: E402
from icu_gold.label_definitions import PHYSICIAN_STATUSES  # noqa: E402
from icu_gold import catalogue  # noqa: E402
from icu_gold import lab_display  # noqa: E402
import copy  # noqa: E402
from icu_gold.grouping import (GROUP_ORDER, GROUPS,  # noqa: E402
                               PROBLEM_SUGGESTIONS, group_for, layout_for, panels)

WEB_DIR = Path(__file__).with_name("review_web")
STATUSES = ("improving", "stable", "deteriorating", "insufficient_data")
#: The reviewer answers direction per domain. There is deliberately no overall
#: status: on the dense run the overall label was either the worst domain or
#: milder than it, and on one stay it equalled the respiratory label in all 74
#: windows, so asking for it again adds a synthesis step that hides which
#: system moved. The model still produces one; the clinician does not.
STATUS_DOMAINS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")
DOMAIN_LABELS = {"hemodynamic": "Haemodynamics", "respiratory": "Respiratory",
                 "renal_metabolic": "Renal / metabolic", "neurological": "Neurology"}
#: Sections lifted verbatim from this admission's discharge summary, in the
#: order a reader wants them. Nothing here is generated: the synopsis is the
#: treating team's own text plus structured fields, so it costs no model call
#: and cannot invent a course the record does not support.
SYNOPSIS_SECTIONS = (
    ("chief_complaint", "Chief Complaint", "Presenting complaint"),
    ("procedure", "Major Surgical or Invasive Procedure", "Procedures"),
    ("course", "Brief Hospital Course", "Hospital course"),
    ("diagnosis", "Discharge Diagnosis", "Discharge diagnosis"),
    ("condition", "Discharge Condition", "Condition at discharge"),
)
SECTION_BREAK = r"(?=\n[A-Z][A-Za-z /'&-]{3,60}:|\Z)"
ONSET_LABELS = {"vent": "invasive ventilation", "vaso": "vasopressor or inotrope",
                "sepsis": "Sepsis-3", "aki": "acute kidney injury", "death": "death"}


def load_physician_answers(set_name, dirs=None):
    """The physicians' answers on one Oracle-check set, for the developer switch
    "Physician answers": the last revision per operator and half hour, from the review
    files the console and the e-mailed HTML wrote (bin/import_console_answers.py).
    Default: runs/reviews and runs/reviews_rater2. Keyed (alias, window_id) -> {operator: answer}."""
    dirs = dirs or [d for d in (PROJECT_DIR / "runs/reviews", PROJECT_DIR / "runs/reviews_rater2") if d.is_dir()]
    latest = {}
    for d in dirs:
        for f in sorted(Path(d).glob(f"*_{set_name}-*.jsonl")):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("set") != set_name or r.get("task") != "oracle_validation" or r.get("developer_mode"):
                    continue
                key = (r.get("alias"), r.get("window_id"), r.get("operator"))
                if key not in latest or r.get("revision", 0) >= latest[key].get("revision", 0):
                    latest[key] = r
    out = {}
    for (alias, wid, op), r in latest.items():
        ps = (r.get("review") or {}).get("patient_status") or {}
        secs = r.get("elapsed_seconds_since_open")
        out.setdefault((alias, wid), {})[op] = {
            "label": ps.get("label"), "rationale": ps.get("rationale") or "",
            "changed_from_suggestion": r.get("changed_from_suggestion"),
            "minutes": round(secs / 60, 1) if secs else None,
            "practice": bool(r.get("practice")), "view": r.get("view"), "written_at": r.get("written_at"),
            # 2026-12-16: a --blind half hour had no suggestion
            "blind": bool(r.get("blind")), "blind_why": r.get("blind_why")}
    return out


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def known(record, cutoff):
    return (record.get("t") is not None and record["t"] < cutoff
            and record.get("a") is not None and record["a"] < cutoff)


#: --oracle-validation --view: what of the Oracle's answer the physician sees beside the
#: record (2026-11-02: proposals save physician time
#: and keep a finding from being missed in an unfamiliar console, at the price of
#: anchoring). raw: nothing, as RealICU-Gold. evidence: the records the Oracle cited for
#: the half hour's direction, picked out, with no label and no reasoning. suggestion: its
#: label and reasoning with those records; the label is preselected, the physician keeps
#: or changes it. crossover (2026-11-08; the
#: P vs P+A study is dropped): the set's patients form two sets, balanced by stratum; each
#: physician reads one set with the suggestion and the other with the records only, in two
#: blocks. A whole patient is in one condition, so a suggestion on one half hour cannot anchor
#: a records-only half hour of the same patient. Every patient is read both ways across the
#: readers.
#: Since 2026-11-08 (later the same day): every physician starts
#: with the suggestion; the rows counterbalance only which set gets it, so two readers (P01 and
#: P02, or any odd and even reader) read every patient once each way. Condition and block
#: order now coincide: the records-only reads always come second.
OV_VIEWS = ("raw", "evidence", "suggestion", "crossover")
#: row -> (which of the two sets comes first, the first block's condition). Until 2026-11-08 four
#: rows, two of them starting records-only: ((0, "evidence"), (1, "evidence"), (0, "suggestion"),
#: (1, "suggestion")). A reader outside the set's list is placed by a hash of their id, modulo the
#: rows; hash % 2 == (hash % 4) % 2, so such a reader who started with the suggestion keeps the same
#: plan (the pilot reading on oracle_validation_v2: row 3 then, row 1 now, both (1, "suggestion")).
OV_CROSSOVER_ROWS = ((0, "suggestion"), (1, "suggestion"))
OV_CONDITION_TEXT = {"evidence": "records only", "suggestion": "with the suggestion"}
VALIDATION_SCHEMA = "icu_gold_validation_v1"
#: What a validation half hour asks, by arm - one answer either way
#: (2026-09-23/24: separate arms, no alone-then-revise). P reads alone and never
#: sees the agent; PA sees the agent's assessment from the start.
ARM_STEPS = {"P": ("unaided",), "PA": ("aided",)}
ARM_TEXT = {"P": "arm P, physician alone", "PA": "arm P+A, physician with the agent",
            "practice": "practice, alone then with the agent"}
#: The blinded agent's reading rules (agent status framing: StayClock
#: with result_horizon 0, assessment grace 0, storetime enforced, lookback to 48 h
#: before ICU admission; fetch_notes withholds these note categories in every
#: mode, this admission's discharge summary included - an earlier admission's is read,
#: see agent_can_read). The physician-validation view applies the same rules, so arm P reads
#: what arm A could read - no less, and nothing later.
AGENT_WITHHELD_NOTES = ("Discharge summary", "Social Work", "Case Management", "Pharmacy")
#: The agent's mimic_clock.PRE_ICU_LOOKBACK_MINUTES: 48 h since status-v18 (2026-11-27, be6910c); this copy stayed at
#: 24 h until 2026-12-07, so the parity checks left the Oracle's records of 48-24 h before the unit door unchecked.
#: Since the evening of 2026-12-07 the floor of laboratory results only: the agent reads every other source of the
#: admission back to its start, as the Oracle does (mimic_clock.WHOLE_ADMISSION_MINUTES).
AGENT_PRE_ICU_LOOKBACK_MIN = 2880
#: When a result came back, for the sources MIMIC-III gives no result time (labs,
#: cultures, radiology reports): the agent's own module, loaded by path so both readers
#: apply the same MIMIC-IV delays (2026-10-14; before, both saw them at specimen time).
AVAILABILITY_PATH = PROJECT_DIR.parent / "agent" / "src" / "mimic_availability.py"
_spec = importlib.util.spec_from_file_location("mimic_availability", AVAILABILITY_PATH)
availability = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(availability)
# mimic_render (below) imports it by name; one copy, so both readers share every rule
availability = sys.modules.setdefault("mimic_availability", availability)


def _port_module(name):
    """One of the agent's modules, loaded by path under its own name (2026-10-16)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, AVAILABILITY_PATH.with_name(f"{name}.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


#: The agent's drug grouping and container filter, so an order list reads the same in
#: both arms (mimic_render imports mimic_clock, which is loaded first).
_port_module("mimic_clock")
agent_render = _port_module("mimic_render")
#: MetaVision span tables: a row is stored when it is closed, so it is read from its start,
#: its end and total only once reached (agent ``StayClock.clip_spans``).
SPAN_SOURCES = ("INPUTEVENTS", "PROCEDUREEVENTS")
SINGLE_ENTRY_MINUTES = 1
VISIBILITY_RULE = ("agent parity: charted and stored by the window end; infusions, lines and "
                   "ventilation from their start, their end once reached; labs, cultures and "
                   "radiology reports once the result had come back (a lab's own result "
                   "time where the ICU chart copied it, else the MIMIC-IV turnaround); "
                   "date-only notes and medication orders once their whole day has passed; "
                   "discharge summaries, social "
                   "work, case management and pharmacy notes never; nothing earlier than 24 h "
                   "before ICU admission")


def _source(record):
    return str(record.get("source") or "").split(":")[0]


def _is_span(record):
    end = (record.get("extra") or {}).get("end")
    return (_source(record) in SPAN_SOURCES and end is not None and record.get("t") is not None
            and end - record["t"] > SINGLE_ENTRY_MINUTES)


def _specimen_time(record):
    """A culture with only a date counts from the end of that day, as a dated note does."""
    return record["t"] + 1439 if record.get("date_only") else record["t"]


def agent_can_read(record, cutoff):
    """Whether the blinded agent could have read anything of this record at ``cutoff``.

    A culture row passes once its specimen was taken - what of it shows depends on the
    whole specimen, which :func:`agent_records` decides.
    """
    t, a = record.get("t"), record.get("a")
    if t is None:
        return False
    if record["type"] == "note":
        name = str(record.get("name") or "").strip()
        if record.get("availability_basis") == "prior_admission_end_of_chartdate":
            # An earlier admission's discharge summary, filed before this admission: the agent reads the Oracle's
            # two since 2026-12-07 (agent/src/mimic_fetch.fetch_prior_summaries), from the end of its date.
            return t + 1439 <= cutoff
        if name in AGENT_WITHHELD_NOTES:
            return False
        if record.get("date_only"):
            # Admitted once the whole charted day lies before the cutoff.
            return t + 1439 <= cutoff
        if name == "Radiology":
            # No store stamp, and t is the study: the report counts after its turnaround.
            return t + availability.radiology_delay(t) <= cutoff
        return a is not None and t <= cutoff and a <= cutoff
    source = _source(record)
    if source == "MICROBIOLOGY":
        return _specimen_time(record) <= cutoff
    if t > cutoff or (source == "LABEVENTS" and t < -AGENT_PRE_ICU_LOOKBACK_MIN):
        return False
    if source == "LABEVENTS":
        delay = record.get("result_delay_min")
        return t + (availability.lab_delay_by_name(record.get("name")) if delay is None
                    else delay) <= cutoff
    if _is_span(record):
        return True
    return a is not None and a <= cutoff


def agent_records(records, cutoff):
    """The record as the blinded agent could read it at ``cutoff``, redacted where needed.

    * A span still running shows no end and no total: ``extra.end`` becomes the cutoff
      with ``extra.running`` set, the amount is dropped.
    * A culture shows the stage its specimen had reached
      (``mimic_availability.culture_stage``): one line "result pending" or "positive,
      organism to follow", the organisms without sensitivities, then everything. A
      negative culture reads "no growth" only from its final report.
    * A radiology study whose report had not come back is one stub card, ``pending``.
    """
    out, cultures = [], {}
    for record in records:
        if record["type"] == "note" and str(record.get("name") or "").strip() == "Radiology" \
                and not record.get("date_only") and record.get("t") is not None \
                and record["t"] <= cutoff \
                and not agent_can_read(record, cutoff):
            out.append({**record, "text": "", "pending": True})
            continue
        if not agent_can_read(record, cutoff):
            continue
        if _source(record) == "MICROBIOLOGY":
            cultures.setdefault((record.get("name"), _specimen_time(record)), []).append(record)
            continue
        if _source(record) == "INPUTEVENTS" and (record.get("extra") or {}).get("rate") is not None:
            rate, unit = availability.clinical_rate(record["name"], record["extra"]["rate"],
                                                    record["extra"].get("rate_unit"))
            record = {**record, "extra": {**record["extra"], "rate": rate,
                                          **({"rate_unit": unit} if unit is not None else {})}}
        if _is_span(record) and record["extra"]["end"] > cutoff:
            record = _running_at(record, cutoff)
        out.append(record)
    for (name, taken), rows in cultures.items():
        positive = any((r.get("extra") or {}).get("organism") for r in rows)
        site = str(name or "").replace("CULTURE ", "", 1)
        stage = availability.culture_stage(site, positive, taken, cutoff)
        if stage == "sensitivities":
            out += rows
            continue
        if stage == "organism":
            seen = set()
            for r in rows:
                organism = (r.get("extra") or {}).get("organism")
                if organism and organism not in seen:
                    seen.add(organism)
                    out.append({**r, "extra": {"organism": organism,
                                               "result": "sensitivities pending"}})
            continue
        result = {"pending": "result pending", "positive_flag": "positive, organism to follow",
                  "no_growth": "no growth (final report)"}[stage]
        out.append({**rows[0], "extra": {"result": result}})
    out.sort(key=lambda r: (r["t"] is None, r["t"] or 0, r["id"]))
    return _with_trends(out, cutoff)


def _running_at(record, cutoff):
    """A span still running at ``cutoff``, as the agent reads it (``mimic_fetch._running_now``).

    It shows its start, how long it has run, its rate and - a fluid - the volume run in
    so far, or the dose it was started with. Not its end, total, total duration
    (PROCEDUREEVENTS ``value``), end status or the time it was filed (``a``, the close):
    until 2026-10-30 the console showed the duration of a running line or ventilation in
    702/708 test windows and how an infusion would end in 413 (canary test).
    """
    extra = {k: v for k, v in record["extra"].items() if k not in ("status", "original_amount")}
    extra.update(end=cutoff, running=True,
                 running_for=sys.modules["mimic_clock"].format_span(cutoff - record["t"]))
    if _source(record) == "INPUTEVENTS":
        so_far = availability.given_so_far_ml(extra.get("rate"), extra.get("rate_unit"),
                                              record["t"], cutoff)
        if so_far is not None:
            extra["so_far"] = f"{so_far:.0f} mL"
        started = record["extra"].get("original_amount")
        if extra.get("rate") is None and started is not None and started > 0:
            extra["as_started"] = f"{availability.number_text(started)} {record.get('unit') or ''}".strip()
    return {**record, "extra": extra, "value": None, "a": record["t"]}


def _with_trends(records, cutoff):
    """Each running infusion's trend, from the rows of its order that ended before ``cutoff``
    (``mimic_availability.rate_trend``, as the agent's CurrentTherapy)."""
    def order(r):
        # one drug of one order (linkorderid, shared with the diluent); older payloads by name
        return (r.get("name"), (r.get("extra") or {}).get("order"))
    ended = {}
    for r in records:
        x = r.get("extra") or {}
        if _source(r) == "INPUTEVENTS" and _is_span(r) and not x.get("running") and x.get("rate") is not None:
            ended.setdefault(order(r), []).append((r["t"], x["end"], x["rate"]))
    out = []
    for r in records:
        x = r.get("extra") or {}
        if _source(r) == "INPUTEVENTS" and x.get("running") and x.get("rate") is not None:
            trend = availability.rate_trend([(r["t"], None, x["rate"])] + ended.get(order(r), []), cutoff)
            unit = x.get("rate_unit") or ""
            shown = {}
            if trend.get("previous") is not None:
                shown.update(direction="up" if trend["previous"] < x["rate"] else "down",
                             previous=f"{availability.number_text(trend['previous'])} {unit}".strip(),
                             changed=trend["since"])
            if trend.get("max", x["rate"]) > x["rate"]:
                shown["max_6h"] = f"{availability.number_text(trend['max'])} {unit}".strip()
            if shown:
                r = {**r, "extra": {**x, "trend": shown}}
        out.append(r)
    return out


def running_now(visible):
    """What runs at the edge, for the overview: the infusions (the vasopressor load first, in
    the agent's own sentence) and the lines and devices in place."""
    infusions = [r for r in visible if _source(r) == "INPUTEVENTS" and (r.get("extra") or {}).get("running")]
    load = availability.norepinephrine_equivalents(
        [(r["name"], r["extra"].get("rate"), r["extra"].get("rate_unit")) for r in infusions])
    return {"vasopressor_load": agent_render.vasopressor_load_text(load),
            "infusions": [r["id"] for r in infusions],
            "in_place": [r["id"] for r in visible
                         if _source(r) == "PROCEDUREEVENTS" and (r.get("extra") or {}).get("running")]}


def clean_agent_run(block):
    """A run the physician may be shown: no read past its own window edge."""
    b = block["boundary"]
    return not b.get("violations") and (b.get("max_offset_served") is None
                                        or b["max_offset_served"] <= block["window_end_min"])


#: MIMIC files some radiology reports under a billing modifier instead of the exam -
#: "BY SAME PHYSICIAN", "REDUCED SERVICES" (14 of the test waves' reports). The exam
#: is the report's second line ("MR HEAD W/O CONTRAST; -52 REDUCED SERVICES  Clip #").
BILLING_MODIFIER = re.compile(r"^(reduced services|by (same|different) physician|"
                              r"distinct procedural service)$", re.I)


def note_description(note):
    description = (note.get("description") or "").strip()
    if note.get("category", "").strip() != "Radiology" or not BILLING_MODIFIER.match(description):
        return note.get("description", "")
    lines = [line.strip() for line in (note.get("text") or "").splitlines() if line.strip()]
    exam = re.split(r";| {3,}Clip #", lines[1])[0].strip() if len(lines) > 1 else ""
    return exam or description


class Case:
    def __init__(self, folder, entry):
        self.entry, self.folder = entry, folder
        raw = (folder / "payload.json").read_bytes()
        self.payload = json.loads(raw)
        self.alias = self.payload["patient_alias"]
        self.windows = {w["window_id"]: w for w in self.payload["windows"]}
        self.hashes = {"payload_sha256": sha(raw)}
        annotation = next((p for p in (folder / "annotation_resolved.json",
                                      folder / "annotation.json") if p.exists()), None)
        self.labels = {}
        if annotation:
            raw = annotation.read_bytes()
            self.hashes["annotation_sha256"] = sha(raw)
            self.labels = {w["window_id"]: w for w in json.loads(raw)["windows"]}
        brief = folder / "stay_summary.json"
        self.summary = json.loads(brief.read_text()) if brief.exists() else None
        #: --oracle-validation: what matters in each half hour, as a handover without an assessment
        #: (bin/oracle_key_findings.py, 2026-11-08). Left out of the hashes on purpose: the review run id
        #: hashes them, and a reader's answers must still resume once findings are added.
        findings = folder / "key_findings.json"
        self.key_findings = json.loads(findings.read_text()) if findings.exists() else None
        if self.summary is not None:
            self.hashes["stay_summary_sha256"] = sha(brief.read_bytes())
        self.records = []
        for event in self.payload["events"]:
            name = self.payload["dictionary"].get(event["k"], "")
            group = group_for(name, event.get("src", ""), "measurement")
            self.records.append({
                **{k: event.get(k) for k in ("id", "t", "a")},
                "name": self.payload["dictionary"].get(event["k"], event["k"]),
                "concept": event["k"], "value": event.get("v"),
                "unit": event.get("u", ""), "type": "measurement",
                "source": event.get("src", ""),
                "group": group, "layout": layout_for(group, name),
                "extra": _with_reference({k: v for k, v in event.items()
                                          if k not in ("id", "t", "a", "k", "v", "u", "src")},
                                         event, name, self.payload.get("sex")),
                "date_only": bool(event.get("date_only")),
            })
        for note in self.payload["notes"]:
            self.records.append({
                **{k: note.get(k) for k in ("id", "t", "a")},
                "name": note.get("category") or "Clinical note",
                "description": note_description(note),
                "text": note.get("text", ""), "type": "note",
                "source": note.get("src", ""), "group": "note",
                "date_only": bool(note.get("date_only")),
                "availability_basis": note.get("availability_basis", "unknown"),
            })
        # LABEVENTS runs an hour behind the rest of the record for most of the year; shown
        # on the record's clock, as the agent's Labs show it (mimic_availability, 2026-10-15).
        # The payload, and so the Oracle's own reading, keeps the database's times.
        # A result MetaVision copied into the ICU chart also carries its real result time
        # (2026-10-16), which agent_can_read uses instead of the median turnaround. A payload
        # built since then is already on the chart's clock ("lab_clock") and is not shifted.
        labs = [r for r in self.records
                if str(r.get("source") or "").startswith("LABEVENTS:") and r.get("t") is not None]
        real = availability.lab_result_times(entry.get("icustay_id"))
        on_chart_clock = bool(self.payload.get("lab_clock"))
        for record, shift in zip(labs, availability.lab_clock_shift(
                entry.get("icustay_id"), [r["t"] for r in labs])):
            row_id = record["source"].split(":", 1)[1]
            own = real.get(int(row_id)) if row_id.isdigit() else None
            if own:
                shift, record["result_delay_min"] = own
            if shift and not on_chart_clock:
                record["t"] += shift
                record["clock_shift_min"] = shift
        # Laboratory units as used in German ICUs (mmol/L, g/L) and each blood gas's specimen, arterial or
        # venous (feedback on the Oracle check, 2026-11-17; icu_gold.lab_display).
        # Display only: the payload, which the Oracle read, keeps MIMIC's units.
        lab_display.apply(self.records, entry.get("icustay_id"), availability.lab_delay_by_name)
        self.records.sort(key=lambda r: (r["t"] is None, r["t"] or 0, r["id"]))
        self.by_id = {r["id"]: r for r in self.records}
        self.synopsis = build_synopsis(self)
        #: The reason for admission, from the discharge letter's Chief Complaint -
        #: the one line of the letter the validation view shows (the blinded
        #: agent's Background gives it the same line). The rest of the letter is
        #: written at discharge: the history of present illness describes the ICU
        #: course in about 1 in 15 test patients, once as "called out of MICU".
        self.chief_complaint = next((sec["text"] for sec in self.synopsis["sections"]
                                     if sec["key"] == "chief_complaint"), None)
        #: The stay's turning points for the position strip - intubation, drugs on
        #: and off, imaging, OR, code status, death - read off the whole record.
        #: Hindsight views only; validation derives its own from what it may show.
        death = (entry.get("panel_onsets_hours") or {}).get("death")
        self.milestones = stay_milestones(
            self.records, death_min=death * 60 if death is not None and death >= 0 else None)

    def oracle_provenance(self):
        """Which prompt and teacher wrote this patient's labels - not the labels."""
        path = self.folder / "annotation_run.json"
        if not path.exists():
            return None
        record = read_json(path)
        return {"prompt_version": (record.get("prompt_provenance") or {}).get("prompt_version"),
                **catalogue._teacher(record)}


def _with_reference(extra, event, name, sex):
    """A lab row carries the laboratory's reference range; payloads built before
    2026-09-23 lack it, so it is looked up here, from the same table."""
    if str(event.get("src", "")).startswith("LABEVENTS") and "ref" not in extra:
        from icu_gold import lab_reference
        ref = lab_reference.for_name(name, sex)
        if ref is not None:
            extra = {**extra, "ref": ref}
    return extra


def calendar_days(icustay_id, start_min, end_min):
    """The midnights between ``start_min`` and ``end_min``, for the position strip.

    On MIMIC-III's shifted calendar, which every note shares: "5-4" in a discharge
    letter is 4 May there, not day 5 (checked on a development stay against PROCEDUREEVENTS,
    2026-10-19). The first entry is the day the strip starts in (``edge``). None
    without the parquet mirror. Hindsight views only: the blinded agent reads time
    from ICU admission, never the time of day, so validation leaves this out.
    """
    admitted = medication_orders.intime(icustay_id)
    if admitted is None:
        return None
    admitted = admitted.to_pydatetime()
    at = lambda day: round((day - admitted).total_seconds() / 60, 1)
    name = lambda day: {"label": f"{day.day} {day:%b}", "title": f"{day:%A} {day.day} {day:%B}"}
    begin = admitted + timedelta(minutes=start_min)
    day = datetime(begin.year, begin.month, begin.day)
    out = [{"at_min": start_min, "edge": True, **name(day)}]
    while at(day := day + timedelta(days=1)) <= end_min:
        out.append({"at_min": at(day), **name(day)})
    return out


def section(text, heading):
    """One section of a MIMIC discharge summary, verbatim, whitespace collapsed."""
    found = re.search(rf"^{re.escape(heading)}:\s*(.*?){SECTION_BREAK}",
                      text, flags=re.M | re.S)
    return " ".join(found.group(1).split()) if found else ""


def build_synopsis(case):
    """The stay in one panel, assembled rather than written.

    Three sources, all already on disk: the structured facts of the stay, the
    documented onsets from ``panel_onsets``, and this admission's discharge
    summary - the treating team's own Epikrise. Prior-admission summaries are
    background and are counted, not quoted, because they describe a different
    stay.
    """
    payload, entry = case.payload, case.entry
    los = payload.get("icu_duration_min_teacher_only")
    onsets = {k: v for k, v in (entry.get("panel_onsets_hours") or {}).items()
              if v is not None and v >= 0}
    death = onsets.get("death")
    facts = [x for x in [
        f"{payload.get('sex') or ''} {payload.get('age_years')}".strip() or None,
        payload.get("first_care_unit"),
        payload.get("admission_diagnosis_text"),
        f"ICU stay {los / 60:.1f} h" if los else None,
        (f"died in the ICU at {death:.1f} h" if death is not None
         else "left the ICU alive" if los else None),
    ] if x]
    current = [n for n in payload["notes"]
               if n.get("category") == "Discharge summary"
               and n.get("availability_basis") != "prior_admission_end_of_chartdate"]
    prior = sum(1 for n in payload["notes"]
                if n.get("category") == "Discharge summary"
                and n.get("availability_basis") == "prior_admission_end_of_chartdate")
    # Several addenda can share a discharge date; take the one that actually
    # carries the course.
    best = max(current, key=lambda n: len(section(n["text"], "Brief Hospital Course")),
               default=None)
    sections = []
    if best:
        for key, heading, title in SYNOPSIS_SECTIONS:
            body = section(best["text"], heading)
            if body and body.lower() not in ("none", "none."):
                sections.append({"key": key, "title": title, "text": body})
    return {
        "headline": " · ".join(facts),
        "sections": sections,
        "source_id": best["id"] if best else None,
        "source_note": (f"{best.get('description') or 'Discharge summary'}, "
                        "written at hospital discharge") if best else None,
        "prior_summaries": prior,
        "documented": sorted(({"key": k, "what": ONSET_LABELS.get(k, k),
                               "at_min": round(v * 60, 1)}
                              for k, v in onsets.items()),
                             key=lambda d: d["at_min"]),
        "no_summary_reason": None if best else
            "This admission has no discharge summary in the extract; the facts "
            "above and the record below are the whole of it.",
    }


def clean_review(case, window, value, ask_problems=False, ask_time_critical=False):
    """Validate the clinical answers, as RealICU asked them.

    v4 (2026-09-22). RealICU's physicians gave **one overall direction per
    window - improving, stable or deteriorating - and a free-text problem
    list**. Nothing per domain, and no "cannot assess": the four domains of 1A
    are what to reason across, and ``insufficient_data`` exists only in the
    authors' LLM prompts. v3 asked four domain directions with an escape and no
    overall, which made the physician's answer incomparable with RealICU's
    physician labels and with the Oracle's and agent's primary label.

    The problem list (1B) is left out of the physician evaluation for now
    (2026-09-22) and is only validated with ``ask_problems`` (``--ask-problems``).
    Without it the review is the overall direction alone.

    No citations are asked for or kept. ``case`` and ``window`` stay in the
    signature because the caller is the audit boundary.
    """
    if not isinstance(value, dict):
        raise ValueError("Provide a review.")

    def text_field(obj, key, limit, required=False, message="Give each problem a name."):
        text = obj.get(key, "")
        if not isinstance(text, str) or len(text) > limit:
            raise ValueError(f"Invalid {key}.")
        text = text.strip()
        if required and not text:
            raise ValueError(message)
        return text

    status = value.get("patient_status")
    if not isinstance(status, dict) or status.get("label") not in PHYSICIAN_STATUSES:
        raise ValueError("Choose how the patient is changing: improving, stable or deteriorating.")
    result = {"patient_status": {"label": status["label"],
                                 "rationale": text_field(status, "rationale", 4000)}}
    if ask_time_critical:
        # 1C, yes or no, as the Oracle's actions variant answers it (--time-critical)
        tc = value.get("time_critical")
        if not isinstance(tc, dict) or tc.get("label") not in ("yes", "no"):
            raise ValueError("Answer whether a time-critical intervention is needed: yes or no.")
        result["time_critical"] = {"label": tc["label"], "rationale": text_field(tc, "rationale", 4000)}
    if not ask_problems:
        return result

    assessable = value.get("acute_problems_assessable")
    problems = value.get("acute_problems")
    if type(assessable) is not bool or not isinstance(problems, list) or len(problems) > 50:
        raise ValueError("Choose whether acute problems can be assessed.")
    if not assessable and problems:
        raise ValueError("An unassessable problem list must be empty.")
    normalized = []
    for problem in problems:
        if not isinstance(problem, dict):
            raise ValueError("Invalid problem.")
        normalized.append({"problem_name": text_field(problem, "problem_name", 300, True),
                           "rationale": text_field(problem, "rationale", 4000)})
    names = [p["problem_name"].casefold() for p in normalized]
    if len(set(names)) != len(names):
        raise ValueError("Combine duplicate problem entries.")
    result.update(acute_problems_assessable=assessable, acute_problems=normalized)
    return result


#: What the Oracle's task highlights for the physician (2026-12-15).
TASK_MARKS_V9 = ("Do NOT conflate outcome with care quality. A patient may be deteriorating despite excellent care.",
                 "A patient may be labelled stable or improving even if they eventually die, if the trajectory at this "
                 "window genuinely reflects that direction.",
                 "direction")


def oracle_task_v9(task: dict) -> dict:
    """contract.oracle_task's excerpts as the frozen prompt v9 has them, for a set labelled with v9 (the official
    labels, 2026-12-07). Role and RealICU 1A are v7 word for word; only the context paragraph names the nursing
    assessment, orders, monitor and minute blocks. Every excerpt and highlight is checked against PROMPT_V9."""
    whole = " ".join(oracle_contract.PROMPT_V9.split())
    v9 = oracle_contract.PROMPT_V9
    sections = []
    for s in task["sections"]:
        s = dict(s)
        if s["key"] == "context":
            s["text"] = " ".join(v9[v9.find("Selected structured observations"):v9.find("## PART 1")].split())
        assert s["text"] and " ".join(s["text"].split()) in whole, f"oracle_task_v9: {s['key']} is not in PROMPT_V9"
        # 2026-12-15: the word 'direction' and the two nuances on outcome. Whole sentences first, so that the word
        # inside the second is still found within it.
        s["marks"] = [m for m in TASK_MARKS_V9 if m in s["text"]]
        assert all(m in s["text"] for m in s["marks"]), f"oracle_task_v9: a highlight of {s['key']} is not in its text"
        sections.append(s)
    return {"prompt_version": oracle_contract.PROMPT_VERSION_V9,
            "instructions_sha256": oracle_contract.PROMPT_PROVENANCE_V9["instructions_sha256"], "sections": sections}


class Console:
    def __init__(self, rundir, args):
        self.args, self.rundir = args, Path(rundir).resolve()
        self.validation = bool(getattr(args, "validation", False))
        self.arm = getattr(args, "arm", None) or "P"
        self.practice = False
        #: P or PA per half hour where it differs from the session's arm (filled by subclasses; empty here)
        self.key_arm = {}
        #: --oracle-validation: physicians check the Oracle's labels, RealICU-Gold
        #: style - blind to the Oracle, the whole stay in hindsight, three answers.
        self.ov = (read_json(self.rundir / "oracle_validation.json")
                   if getattr(args, "oracle_validation", None) else None)
        self.view = (getattr(args, "view", None) or "raw") if self.ov else "raw"
        #: practice.json (bin/add_oracle_practice.py): a patient from another set,
        #: answered first and never scored, so the screens are known before patient 1.
        self.ov_practice = (read_json(self.rundir / "practice.json")
                            if self.ov and (self.rundir / "practice.json").exists() else None)
        #: --controls: the half hours whose suggestion is deliberately wrong
        #: (bin/draw_controls.py), keyed (alias, window_id). The page cannot tell them apart.
        self.controls = ({(c["alias"], c["window_id"]): c for c in
                          read_json(self.rundir / "controls.json")["controls"]}
                         if getattr(args, "controls", False) else {})
        #: --blind (2026-12-14): the half hours shown without a suggestion, records only
        #: (bin/draw_blind_windows.py: where the Oracle and a second labeller disagree), keyed
        #: (alias, window_id); the practice patient's listed half hours too.
        self.blind_info = (read_json(self.rundir / "blind.json")
                           if self.ov and getattr(args, "blind", False) else None)
        self.blind = set()
        if self.blind_info:
            if self.view != "suggestion":
                raise ValueError("--blind takes half hours out of the suggestion: use it with --view suggestion")
            self.blind = {(w["alias"], w["window_id"]) for w in self.blind_info["windows"]}
            if self.ov_practice:
                self.blind |= {(self.ov_practice["alias"], w) for w in self.blind_info.get("practice_windows") or []}
        #: --time-critical: a second question, our 1C - does the patient need a
        #: time-critical intervention at the end of the half hour, yes or no (exploratory,
        #: 2026-11-04). Scored against the Oracle's actions-variant 1C.
        self.time_critical = bool(self.ov) and bool(getattr(args, "time_critical", False))
        self.manifest = read_json(self.rundir / "manifest.json")
        #: The blinded student's runs, keyed by (alias, window_id). Empty
        #: unless --developer or --validation: a reviewer who has seen the
        #: agent's answer is no longer giving an independent one, and which of
        #: the two a saved review is has to be recoverable from the file
        #: afterwards. Loaded before the queue, because the validation queue is
        #: the windows the agent answered.
        self.agent = (agent_runs.load(self.manifest, args.agent_dir)
                      if args.developer or self.validation else {})
        #: --developer on an Oracle check: what the physicians answered on this set, for the
        #: "Physician answers" switch. Never loaded, so never on the wire, without --developer.
        #: --physician-set NAME: the same switch on a plain run whose patients and half hours come from that
        #: Oracle-check set (dense relabel of v01/v06, 2026-11-20), matched by alias and window id.
        phys_set = self.ov["name"] if self.ov else getattr(args, "physician_set", None)
        self.physicians = (load_physician_answers(phys_set, getattr(args, "physician_reviews", None))
                           if args.developer and phys_set else {})
        #: --developer: the DeteriorationModel tool's text in the refit variants A-F, for the "Tool variants"
        #: switch (2026-12-01). Written by lightgbm_deterioration_model/Tool_Output_Variants.ipynb, keyed
        #: "run/alias|window".
        self.tool_variants = {}
        variants_path = getattr(args, "tool_variants", None)
        if args.developer and variants_path and Path(variants_path).exists():
            self.tool_variants = json.loads(Path(variants_path).read_text())
        self.dropped_agent_runs = []
        if self.validation:
            self.dropped_agent_runs = sorted(k for k, v in self.agent.items()
                                             if not clean_agent_run(v))
            self.agent = {k: v for k, v in self.agent.items() if clean_agent_run(v)}
        self.cases, self.queue = {}, []
        self.ov_task = None
        if self.ov:
            entries = {e["alias"]: e for e in self.manifest["patients"]}
            order = list(self.ov["patients"])
            random.Random(f"{self.ov['seed']}-{args.operator}").shuffle(order)
            #: A set may fix each reader's order (study.build_oracle_validation_fixed, 2026-12-07: P02 reads
            #: the patients in the reverse of P01's order, so a patient's place in the sitting balances out).
            fixed = (self.ov.get("orders") or {}).get(args.operator)
            if fixed:
                if sorted(fixed) != sorted(order):
                    raise ValueError(f"orders[{args.operator}] in {self.rundir.name} is not the set's patients")
                order = list(fixed)
            #: --view crossover: [{"condition", "aliases"}] for block 1 and block 2
            self.ov_blocks = self.ov_crossover_plan(entries) if self.view == "crossover" else []
            if self.ov_blocks:
                order = [a for block in self.ov_blocks for a in block["aliases"]]
            if self.ov_practice:
                entries[self.ov_practice["alias"]] = self.ov_practice["entry"]
                order.insert(0, self.ov_practice["alias"])
            for alias in order:
                case = Case(self.rundir / alias, entries[alias])
                self.cases[alias] = case
                self.queue.extend((alias, w) for w in sorted(
                    entries[alias]["study_window_ids"], key=lambda w: case.windows[w]["end_min"]))
            missing = [k for k in self.queue if k[1] not in self.cases[k[0]].labels]
            if self.view != "raw" and missing and not args.inspect:
                raise ValueError(
                    f"{len(missing)} of {len(self.queue)} half hours have no Oracle label in "
                    f"{self.rundir.name}, so --view {self.view} has nothing to show for them. "
                    "Label the set first (or add --inspect to preview without it).")
            no_tc = [k for k in self.queue
                     if not (self.cases[k[0]].labels.get(k[1]) or {}).get("time_critical")]
            if self.time_critical and no_tc and not args.inspect:
                raise ValueError(
                    f"{len(no_tc)} of {len(self.queue)} half hours have no Oracle answer to 1C in "
                    f"{self.rundir.name}: --time-critical needs a set labelled with the actions "
                    "variant (removed 2026-11-25; its sets are in archive/oracle/runs), or --inspect to preview.")
            self.ov_task = self.oracle_task()
        else:
            wanted = set(args.only.split(",")) if args.only else None
            for entry in self.manifest["patients"]:
                if wanted and entry["alias"] not in wanted:
                    continue
                case = Case(self.rundir / entry["alias"], entry)
                windows = self.select_windows(case)
                if not windows:
                    continue
                self.cases[case.alias] = case
                self.queue.extend((case.alias, w) for w in windows)
        #: The physician never sees an alias in validation: p03_D_long says the
        #: patient died after a long stay. "Case 1", "Case 2" in queue order.
        numbered = [a for a in dict.fromkeys(a for a, _ in self.queue)
                    if a != self.ov_practice_alias]
        #: An Oracle check says "Patient 1", as its progress bar does.
        self.case_labels = {alias: f"{'Patient' if self.ov else 'Case'} {n}"
                            for n, alias in enumerate(numbered, 1)}
        if self.ov_practice:
            self.case_labels[self.ov_practice_alias] = "Practice patient"
        #: The Oracle-trained LightGBM's leave-one-patient-out predictions. Same
        #: fence as the agent: loaded only under --developer, and pandas is only
        #: imported then, so the blind console keeps no dependency on it.
        #: An Oracle check copies patients under new aliases; the
        #: predictions are keyed by the run they were labelled in.
        copies = {f"{e['source_run']}/{e['source_alias']}": e["alias"]
                  for e in self.manifest["patients"] if e.get("source_run")}
        self.ml = (ml_runs.MlRuns(self.rundir, args.ml_predictions, copies=copies or None)
                   if args.developer else None)
        if self.validation:
            source = [("__validation__", VISIBILITY_RULE), ("__arm__", self.arm)]
            source += [(a, {"payload_sha256": c.hashes["payload_sha256"]})
                       for a, c in self.cases.items()]
            source.append(("__agent__", sorted(self.agent[k]["sha256"] for k in self.queue
                                               if k in self.agent)))
        else:
            source = [(a, {k: v for k, v in c.hashes.items()
                           if args.mode == "assisted" or args.developer
                           or self.view != "raw" or k == "payload_sha256"})
                      for a, c in self.cases.items()]
        if args.developer:
            source.append(("__ml__", {"sha256": (self.ml.meta.get("sha256")
                                                 if self.ml else None)}))
        if self.ov:
            source.append(("__oracle_validation__", self.ov["name"]))
            # raw adds nothing, so files written before the views existed still resume
            if self.view != "raw":
                source.append(("__view__", self.view))
            if self.controls:
                source.append(("__controls__", sha((self.rundir / "controls.json").read_bytes())))
            if self.blind_info:
                source.append(("__blind__", sha((self.rundir / "blind.json").read_bytes())))
            if self.time_critical:
                source.append(("__time_critical__", True))
            if self.ov_practice:
                source.append(("__practice__", sha((self.rundir / "practice.json").read_bytes())))
        self.run_id = sha(json.dumps(source, sort_keys=True).encode())[:16]
        # A developer session can see the hindsight labels and the agent's
        # answer, so its reviews go to their own file. Sharing one would let a
        # resumed blind session pick up answers written with the labels in view.
        suffix = f"{args.mode}-developer" if args.developer else args.mode
        self.records_path = Path(args.out).resolve() / (
            f"oracle_validation_v1_{args.operator}_{self.ov['name']}"
            f"{'' if self.view == 'raw' else '-' + self.view}{'-controls' if self.controls else ''}"
            f"{'-blind' if self.blind_info else ''}{'-1c' if self.time_critical else ''}"
            f"{'-developer' if args.developer else ''}_{self.run_id}.jsonl"
            if self.ov else
            f"validation_v1_{args.operator}_{self.arm}_{self.run_id}.jsonl" if self.validation else
            f"label_review_v4_{args.operator}_{suffix}_{self.run_id}.jsonl")
        self.saved, self.started = {}, {}
        #: Validation: {(alias, window_id): {"unaided": record, "aided": record}}.
        self.steps = {}
        self.lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        if self.validation and self.records_path.exists():
            for number, line in enumerate(self.records_path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("schema") != VALIDATION_SCHEMA or record.get("run_id") != self.run_id:
                    raise ValueError(f"Cannot resume {self.records_path.name}, line {number}: "
                                     "review metadata mismatch")
                self.steps.setdefault((record["alias"], record["window_id"]),
                                      {})[record["step"]] = record
        elif self.records_path.exists():
            for number, line in enumerate(self.records_path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if (record["schema"] != "icu_gold_label_review_v4"
                            or record["mode"] != args.mode or record["run_id"] != self.run_id):
                        raise ValueError("review metadata mismatch")
                    self.saved[(record["alias"], record["window_id"])] = record
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"Cannot resume {self.records_path.name}, line {number}: {exc}") from exc

    def select_windows(self, case):
        """Which windows go in the queue.

        A dense run is 41-116 windows per stay, which is the right grid to
        annotate and the wrong one to hand a clinician in one sitting. Two
        subsets, both declared on the command line rather than guessed:

        ``review``
            The payload's own two-hourly-plus-events subsample. Built from
            ``panel_onsets``, never from the model, so it is safe in
            independent mode.
        ``transitions``
            Every window whose label differs from the previous annotated one,
            plus that previous window, so both sides of the turn are read
            together. This is derived from the model's answers, so offering it
            in independent mode would let the selection itself reveal them -
            it is refused there.
        """
        args = self.args
        if self.validation:
            # Every window arm A answered and the Oracle labelled (the ground
            # truth), in time order: an earlier half hour is never shown after
            # a later one, which would be hindsight.
            return sorted((w for w in case.windows
                           if w in case.labels and (case.alias, w) in self.agent),
                          key=lambda w: case.windows[w]["end_min"])
        ids = [w for w in case.windows
               if args.mode == "independent" or w in case.labels]
        if args.windows == "review":
            return [w for w in ids if case.windows[w].get("in_review_subsample")]
        if args.windows == "transitions":
            keep, previous = set(), None
            for wid in ids:
                label = case.labels.get(wid, {}).get("patient_status", {}).get("label")
                if label is None:
                    continue
                if previous is not None and label != previous[1]:
                    keep.add(previous[0])
                    keep.add(wid)
                previous = (wid, label)
            return [w for w in ids if w in keep]
        return ids

    def part_of(self, key):
        """Validation: the part a half hour belongs to - its arm, practice or not."""
        return {"name": None, "label": None, "arm": self.arm, "practice": self.practice,
                "set": None}

    def arm_of(self, key):
        """Validation: P or PA for this half hour."""
        return self.key_arm.get(key) or self.part_of(key)["arm"]

    def next_step(self, key):
        """Validation: the step this half hour still needs, or None when done."""
        return next((s for s in ARM_STEPS[self.arm_of(key)]
                     if s not in self.steps.get(key, {})), None)

    def ov_frontier(self):
        """--oracle-validation: the first half hour without an answer. Half hours are
        answered in time order - patient by patient, each in time order - and any
        answered one can be reopened and corrected. A developer session is free."""
        return next((i for i, key in enumerate(self.queue) if key not in self.saved),
                    len(self.queue))

    def ov_check_order(self, index):
        if self.ov and not self.args.developer and index > self.ov_frontier():
            raise ValueError("Half hours are answered in time order: this one opens once "
                             "the ones before it are answered.")

    @property
    def ov_practice_alias(self):
        return self.ov_practice["alias"] if getattr(self, "ov_practice", None) else None

    def oracle_task(self):
        """The Oracle's instructions, the important part word for word (contract.oracle_task), for the first
        window and How to review (2026-11-11). Only when every patient of the set, practice included, was
        labelled with exactly the instructions the console would quote: otherwise None, and the page shows none."""
        task = oracle_contract.oracle_task()
        if task is None:
            return None
        hashes = {}
        for alias, case in self.cases.items():
            path = case.folder / "annotation_run.json"
            record = read_json(path) if path.exists() else {}
            hashes[alias] = (record.get("prompt_provenance") or {}).get("instructions_sha256")
        if set(hashes.values()) == {oracle_contract.PROMPT_PROVENANCE_V9["instructions_sha256"]}:
            task = oracle_task_v9(task)
        other = sorted(a for a, h in hashes.items() if h != task["instructions_sha256"])
        if other:
            print(f"Oracle task not shown: {', '.join(other)} labelled with other instructions than "
                  f"{task['prompt_version']}", file=sys.stderr)
            return None
        return task

    def ov_crossover_plan(self, entries):
        """--view crossover: the two blocks of this physician's sitting.

        The set's patients, sorted by stratum, go alternately to set 0 and set 1, so both sets
        hold the same mix. The physician's row (their place among the set's readers, else a
        hash of their id) gives which set comes first and in which condition - since 2026-11-08
        always the suggestion; the other set follows in the other condition, records only.
        Patients are shuffled within a block per physician."""
        ranked = sorted(self.ov["patients"], key=lambda a: (entries[a].get("stratum") or "", a))
        sets = (ranked[0::2], ranked[1::2])
        readers = list(self.ov.get("readers") or [])
        row = (readers.index(self.args.operator) if self.args.operator in readers
               else int(sha(self.args.operator.encode()), 16)) % len(OV_CROSSOVER_ROWS)
        first, condition = OV_CROSSOVER_ROWS[row]
        other = "suggestion" if condition == "evidence" else "evidence"
        rnd = random.Random(f"{self.ov['seed']}-{self.args.operator}-crossover")
        blocks = []
        for which, cond in ((first, condition), (1 - first, other)):
            aliases = list(sets[which])
            rnd.shuffle(aliases)
            blocks.append({"condition": cond, "set": which, "aliases": aliases})
        self.ov_row = row
        return blocks

    def ov_block(self, alias):
        """--view crossover: (block number from 1, the block) of a scored patient, else (None, None)."""
        for n, block in enumerate(getattr(self, "ov_blocks", None) or [], 1):
            if alias in block["aliases"]:
                return n, block
        return None, None

    def ov_view(self, key):
        """--oracle-validation: what of the Oracle's answer this half hour shows - the session's
        view, or under crossover the condition of the patient's block; the practice patient's
        half hours show what practice.json gives them."""
        if key in getattr(self, "blind", ()):
            # --blind (2026-12-15): no suggestion and no record the Oracle picked out, but the handover and the
            # arguments
            return "findings"
        if self.view != "crossover":
            return self.view
        alias, wid = key
        if alias == self.ov_practice_alias:
            return self.ov_practice["views"].get(wid, "suggestion")
        return self.ov_block(alias)[1]["condition"]

    def ov_progress(self, index):
        """--oracle-validation: a progress segment per patient, and this half hour's place.
        The practice patient, if the set has one, is the first segment and is not counted
        among the patients."""
        alias, wid = self.queue[index]
        patients = list(dict.fromkeys(a for a, _ in self.queue))
        scored = [a for a in patients if a != self.ov_practice_alias]
        practice = alias == self.ov_practice_alias
        segments = []
        for a in patients:
            keys = [k for k in self.queue if k[0] == a]
            number, block = self.ov_block(a)
            segments.append({"label": "Practice" if a == self.ov_practice_alias
                             else f"Patient {scored.index(a) + 1}",
                             "practice": a == self.ov_practice_alias, "size": len(keys),
                             "done": sum(k in self.saved for k in keys),
                             "first": self.queue.index(keys[0]),
                             # --view crossover: a break before block 2
                             "block_break": bool(number and number > 1 and block["aliases"][0] == a)})
        mine = [k for k in self.queue if k[0] == alias]
        number, block = self.ov_block(alias)
        return {"sitting": segments, "practice": practice,
                "frontier": len(self.queue) if self.args.developer else self.ov_frontier(),
                "part": {"name": "practice" if practice else f"patient{scored.index(alias) + 1}",
                         "index": patients.index(alias),
                         "label": "Practice" if practice else "Oracle validation",
                         "count": len(patients), "practice": practice,
                         "position": index + 1, "size": len(self.queue),
                         "patient": None if practice else scored.index(alias) + 1,
                         "patients": len(scored),
                         "patient_half_hour": mine.index((alias, wid)) + 1,
                         "patient_half_hours": len(mine), "first": False,
                         "block": number, "blocks": len(self.ov_blocks) if number else None,
                         "condition": block["condition"] if block else None,
                         "block_first": bool(block) and block["aliases"][0] == alias
                         and mine.index((alias, wid)) == 0}}

    def ov_support(self, alias, wid):
        """--view evidence|suggestion: what of the Oracle's answer is on the page.

        Both get the records it cited for the overall direction, in time order, and
        which of them were charted after the half hour. The Oracle's own two buckets are
        not used: "unknown availability" holds every lab (no store time), even one drawn
        before the ICU. Only a suggestion adds the label and the reasoning, overall and
        by system. The problem list is never shown: the physician is not asked for one.
        Under --controls a control half hour suggests the wrong label, with the Oracle's
        own reasoning and records left as they are; nothing on the page marks it.
        """
        case = self.cases[alias]
        view = self.ov_view((alias, wid))
        status = (case.labels.get(wid) or {}).get("patient_status")
        if status is None:                       # only under --inspect
            return {"view": view, "missing": True}
        when = lambda i: (case.by_id.get(i) or {}).get("t")
        cited = sorted(dict.fromkeys((status.get("available_evidence_ids") or [])
                                     + (status.get("hindsight_or_unknown_availability_ids") or [])),
                       key=lambda i: (when(i) is None, when(i) or 0))
        end = case.windows[wid]["end_min"]
        out = ({"view": view, "blind": True} if view == "findings" else
               {"view": view, "cited": cited, "after": [i for i in cited if when(i) is not None and when(i) >= end]})
        # what matters here, without an assessment: the same in both views, so the crossover's two
        # conditions still differ only by the suggestion
        findings = ((case.key_findings or {}).get("windows") or {}).get(wid)
        if findings:
            out.update(findings=findings, findings_version=case.key_findings.get("version"))
        # v6 (2026-11-09): under each answer what speaks for it, from the record up to the end of the half hour
        # only - in both views, like the findings
        arguments = ((case.key_findings or {}).get("arguments") or {}).get(wid)
        if arguments:
            out["arguments"] = arguments
        if view == "suggestion":
            control = self.controls.get((alias, wid))
            out.update(label=control["shown_label"] if control else status.get("label"),
                       rationale=status.get("rationale") or "",
                       domains={d: {"label": v.get("label"), "rationale": v.get("rationale") or ""}
                                for d, v in (case.labels[wid].get("domain_status") or {}).items()})
        tc = case.labels[wid].get("time_critical") if self.time_critical and view != "findings" else None
        if tc:
            # 1C the same way: its records for evidence, its answer and reasoning, with the
            # actions it recommended (1D), for a suggestion
            tc_cited = sorted(dict.fromkeys((tc.get("available_evidence_ids") or [])
                                            + (tc.get("hindsight_or_unknown_availability_ids") or [])),
                              key=lambda i: (when(i) is None, when(i) or 0))
            out.update(tc_cited=tc_cited,
                       tc_after=[i for i in tc_cited if when(i) is not None and when(i) >= end])
            if view == "suggestion":
                out["tc"] = {"label": tc.get("label"), "rationale": tc.get("rationale") or "",
                             "actions": [{k: a.get(k) for k in ("rank", "action", "justification",
                                                                "already_started")}
                                         for a in case.labels[wid].get("recommended_actions") or []]}
        return out

    def frontier(self):
        """Validation: the first half hour still missing an answer."""
        return next((i for i, key in enumerate(self.queue)
                     if self.next_step(key) is not None), len(self.queue))

    def navigation(self):
        if self.validation:
            # Nothing past the window under assessment is on the wire: a later
            # window's id is its end minute, and "window at 100 h" says the
            # patient was still in the ICU then.
            edge = self.frontier()
            out = []
            for i, (alias, wid) in enumerate(self.queue):
                entry = {"index": i, "alias": self.case_labels[alias], "window_id": None,
                         "start_min": None, "end_min": None,
                         "reviewed": self.next_step((alias, wid)) is None}
                if i <= edge:
                    window = self.cases[alias].windows[wid]
                    entry.update(window_id=wid, start_min=window["start_min"],
                                 end_min=window["end_min"])
                out.append(entry)
            return out
        return [{"index": i, "alias": self.case_labels[alias] if self.ov else alias,
                 "window_id": wid,
                 "start_min": self.cases[alias].windows[wid]["start_min"],
                 "end_min": self.cases[alias].windows[wid]["end_min"],
                 "reviewed": (alias, wid) in self.saved}
                for i, (alias, wid) in enumerate(self.queue)]

    #: What of an agent run the physician is shown in step 2: its answer, its
    #: explanation and how it got there. Not which file or stay it came from.
    AGENT_VIEW = ("window_id", "window_start_min", "window_end_min", "model",
                  "prompt_version", "current_prompt", "patient_status", "domain_status",
                  "acute_problems_assessable", "acute_problems", "time_critical",
                  "recommended_actions", "key_evidence",
                  "what_would_change_this", "clinical_picture",
                  "most_informative_missing_data", "uncertainty", "boundary", "usage",
                  "finished_by_agent", "forced_finish", "tools", "conversation")

    def validation_payload(self, index):
        """One half hour of a physician-validation session (--validation --arm).

        Step 1 (arm P): the record as the blinded agent could read it at the
        window edge (``agent_can_read``), nothing after it - no discharge
        summary, no stay brief, no later windows, no alias. Step 2 (arm P+A):
        the same view plus the agent's assessment, sent only once the step-1
        answer is on disk and locked. The Oracle's label is never sent; it is
        the ground truth the summary scores against afterwards.
        """
        edge = self.frontier()
        if type(index) is not int or index != edge:
            raise ValueError("Half hours are assessed in order, and a finished one is locked. "
                             "Reload to continue with the current one.")
        alias, wid = self.queue[index]
        case, label = self.cases[alias], self.case_labels[alias]
        window = case.windows[wid]
        cutoff = window["end_min"]
        visible = agent_records(case.records, cutoff)
        steps = self.steps.get((alias, wid), {})
        step = self.next_step((alias, wid))
        self.started.setdefault((alias, wid, step), time.monotonic())
        p = case.payload
        agent = self.agent.get((alias, wid))      # absent only in an --inspect preview
        part = self.part_of((alias, wid))
        return {
            "index": index, "total": len(self.queue), "mode": "validation",
            "inspect": self.args.inspect, "operator": self.args.operator,
            "patient": {"alias": label, "age": p.get("age_years"), "sex": p.get("sex"),
                        "unit": p.get("first_care_unit"),
                        "diagnosis": p.get("admission_diagnosis_text")},
            "window": {k: window[k] for k in ("window_id", "start_min", "end_min")},
            "synopsis": None, "summary": None,
            "domains": [{"key": k, "label": DOMAIN_LABELS[k]} for k in STATUS_DOMAINS],
            "records": [{**r, "known": True} for r in visible],
            # The bedside monitor minute by minute up to the edge, as the agent reads it
            # (2026-09-29): the overview's fourth view.
            "monitor": monitor.minutes(case.entry.get("icustay_id"), cutoff),
            # ... and over the whole stay up to the edge, for the Record's chart (2026-10-05)
            "monitor_stay": monitor.stay(case.entry.get("icustay_id"), cutoff),
            # From the same records, so a mark never says more than the record on screen.
            "milestones": stay_milestones(visible, horizon=cutoff),
            # What runs at the edge, read like the agent's CurrentTherapy and Procedures
            # (2026-10-30): rate, trend, time running, the vasopressor load.
            "running_now": running_now(visible),
            # The orders the agent reads in Background and CurrentTherapy, by its rule: a
            # date without a time, shown once that day is over (2026-10-16).
            "orders": {**medication_orders.visible(
                medication_orders.for_stay(case.entry.get("hadm_id"), case.entry.get("icustay_id")),
                cutoff, agent_render.is_vehicle, agent_render.drug_group),
                "group_order": list(agent_render.GROUP_ORDER)},
            "ladder": [{k: w[k] for k in ("window_id", "start_min", "end_min")}
                       for w in (p.get("grid") or p["windows"]) if w["end_min"] <= cutoff],
            "groups": {k: {"label": GROUPS[k][0], "icon": GROUPS[k][1], "panels": panels(k)}
                       for k in GROUP_ORDER},
            "problem_suggestions": {},
            "navigation": self.navigation(), "saved_review": None, "revision": 0,
            "validation": {
                "step": step, "arm": self.arm_of((alias, wid)), "case_label": label,
                "practice": part["practice"],
                "visibility_rule": VISIBILITY_RULE,
                "agent": ({k: agent.get(k) for k in self.AGENT_VIEW}
                          if step == "aided" and agent else None),
                "agent_missing": step == "aided" and agent is None,
                # What an ICU physician knows about the patient before reading the
                # chart: who, where, and why they came in.
                "admission": {"age": p.get("age_years"), "sex": p.get("sex"),
                              "unit": p.get("first_care_unit"),
                              "diagnosis": p.get("admission_diagnosis_text"),
                              "chief_complaint": case.chief_complaint,
                              "pre_icu_min": p.get("icu_admission_offset_from_hospital_admission_min")},
                # the reader study's sitting and part (archived 2026-11-25); the page reads None as none
                "sitting": None, "part": None,
            },
        }

    def case_payload(self, index):
        if self.validation:
            return self.validation_payload(index)
        if type(index) is not int or not 0 <= index < len(self.queue):
            raise ValueError("Unknown review window.")
        self.ov_check_order(index)
        alias, wid = self.queue[index]
        case = self.cases[alias]
        window = case.windows[wid]
        prior = self.saved.get((alias, wid))
        self.started.setdefault((alias, wid), time.monotonic())
        p = case.payload
        response = {
            "index": index, "total": len(self.queue), "mode": self.args.mode,
            "inspect": self.args.inspect, "operator": self.args.operator,
            "patient": {"alias": self.case_labels[alias] if self.ov else alias,
                        "age": p.get("age_years"), "sex": p.get("sex"),
                        "unit": p.get("first_care_unit"),
                        "diagnosis": p.get("admission_diagnosis_text")},
            "window": {k: window[k] for k in ("window_id", "start_min", "end_min")},
            "synopsis": case.synopsis,
            "domains": [{"key": k, "label": DOMAIN_LABELS[k]} for k in STATUS_DOMAINS],
            "records": [{**r, "known": known(r, window["end_min"])} for r in case.records],
            "monitor": monitor.minutes(case.entry.get("icustay_id"), window["end_min"]),
            "monitor_stay": monitor.stay(case.entry.get("icustay_id"), window["end_min"]),
            "milestones": case.milestones,
            "ladder": [{k: w[k] for k in ("window_id", "start_min", "end_min")}
                       for w in (case.payload.get("grid") or case.payload["windows"])],
            "summary": case.summary,
            "groups": {k: {"label": GROUPS[k][0], "icon": GROUPS[k][1],
                           "panels": panels(k)}
                       for k in GROUP_ORDER},
            "problem_suggestions": {k: list(v) for k, v in PROBLEM_SUGGESTIONS.items()},
            "navigation": self.navigation(), "saved_review": prior["review"] if prior else None,
            "revision": prior["revision"] if prior else 0,
        }
        grid = response["ladder"]
        response["days"] = (calendar_days(case.entry.get("icustay_id"), grid[0]["start_min"],
                                          grid[-1]["end_min"]) if grid else None)
        if self.ov:
            response["sitting_info"] = self.ov_progress(index)
            if self.ov_view((alias, wid)) != "raw":
                response["support"] = self.ov_support(alias, wid)
        # Mode is fixed server-side. Query parameters cannot reveal Oracle data.
        if self.args.mode == "assisted":
            response["oracle"] = case.labels[wid]
        if self.args.developer:
            # Everything the two switches can show is sent; the switches decide
            # what is drawn. The fence is the --developer flag, not the page:
            # without it none of this is on the wire (see the tests).
            #
            # None is a meaningful answer and is sent as one: "no blinded run
            # for this window" and "a run that found nothing" are different
            # facts, and the panel says which. Same for a window the Oracle
            # never labelled.
            response["developer"] = True
            response["agent"] = self.agent.get((alias, wid))
            response["physicians"] = self.physicians.get((alias, wid)) or {}
            if self.args.mode != "assisted":
                response["oracle"] = case.labels.get(wid)
            response["ml"] = self.ml.window(alias, wid) if self.ml else None
            response["ml_meta"] = self.ml.meta if self.ml else {"available": False}
            response["tool_variants_key"] = f"{self.rundir.name}/{alias}|{wid}"
            response["tool_variants"] = ((self.tool_variants.get("windows") or {})
                                         .get(response["tool_variants_key"]))
            response["tool_variants_meta"] = self.tool_variants.get("meta") if self.tool_variants else None

            def ml_marks(w):
                found = self.ml.window(alias, w) if self.ml else None
                if not found:
                    return None
                return {d: {"label": v["label"], "p_det": v["p"]["det"]}
                        for d, v in found["domains"].items()}

            response["ladder_labels"] = {
                w: {"oracle": (case.labels.get(w) or {}).get("patient_status", {}).get("label"),
                    "agent": ((self.agent.get((alias, w)) or {}).get("patient_status")
                              or {}).get("label"),
                    "agent_current": bool((self.agent.get((alias, w)) or {})
                                          .get("current_prompt")),
                    # 1C, yes/no: only Oracle runs of the actions variant and agent
                    # runs from status-v10 answer it; None otherwise
                    "oracle_tc": ((case.labels.get(w) or {}).get("time_critical")
                                  or {}).get("label"),
                    "agent_tc": ((self.agent.get((alias, w)) or {}).get("time_critical")
                                 or {}).get("label"),
                    "ml": ml_marks(w),
                    "phys": {op: a["label"] for op, a in sorted((self.physicians.get((alias, w)) or {}).items())}}
                for w in case.windows
                if w in case.labels or (alias, w) in self.agent or (alias, w) in self.physicians
                or (self.ml is not None and (alias, w) in self.ml)}
        return response

    def submit_validation(self, body):
        """Lock one step. Step 1 first, once; step 2 once, after it.

        Under --inspect the steps are held in memory only, so the flow can be
        tried end to end without writing a file.
        """
        with self.lock:
            index = body.get("index")
            if type(index) is not int or index != self.frontier():
                raise ValueError("This is not the half hour under assessment. Reload.")
            alias, wid = self.queue[index]
            steps = self.steps.setdefault((alias, wid), {})
            expected = self.next_step((alias, wid))
            if body.get("step") != expected:
                raise FileExistsError("This half hour is already answered, or answered "
                                      "differently in this session. Reload.")
            case, window = self.cases[alias], self.cases[alias].windows[wid]
            review = clean_review(case, window, body.get("review"), False)
            agent = self.agent.get((alias, wid))    # absent only in an --inspect preview
            part = self.part_of((alias, wid))
            record = {
                "schema": VALIDATION_SCHEMA, "run_id": self.run_id,
                "written_at": datetime.now(timezone.utc).isoformat(),
                "operator": self.args.operator, "step": expected,
                "arm": "P" if expected == "unaided" else "P+A",
                # The arm this half hour was read in: P alone, PA with the agent.
                "session_arm": self.arm_of((alias, wid)),
                "agent_shown": expected == "aided" and bool(agent),
                "practice": part["practice"],
                "block": part["name"], "set": part["set"],
                "alias": alias, "case_label": self.case_labels[alias], "window_id": wid,
                "window": {k: window[k] for k in ("start_min", "end_min")},
                "subject_id": case.entry.get("subject_id"),
                "icustay_id": case.entry.get("icustay_id"),
                "rundir": str(self.rundir),
                "source_hashes": {"payload_sha256": case.hashes["payload_sha256"],
                                  "agent_run_sha256": agent["sha256"] if agent else None},
                # Which labels this answer will be scored against - not the label.
                "oracle_provenance": case.oracle_provenance(),
                "visibility_rule": VISIBILITY_RULE,
                "review": review,
                "elapsed_seconds_since_open": round(time.monotonic() - self.started.get(
                    (alias, wid, expected), time.monotonic()), 2),
            }
            # The agent's answer is on every record, shown or not: arm A is scored
            # on exactly the half hours the physicians read. Never sent to the
            # page in arm P; this file is not served.
            record["agent_answer"] = None if not agent else {
                "patient_status": agent["patient_status"], "domain_status": agent["domain_status"],
                "model": agent["model"], "prompt_version": agent["prompt_version"],
                "source_file": agent["source_file"]}
            if expected == "aided":
                record["agent_trace_opened"] = bool(body.get("agent_trace_opened"))
            if not self.args.inspect:
                self.records_path.parent.mkdir(parents=True, exist_ok=True)
                with self.records_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
            steps[expected] = record
            edge = self.frontier()
            return {"ok": True, "step": expected, "next_index": edge,
                    "done": edge >= len(self.queue), "navigation": self.navigation()}

    def submit(self, body):
        if self.validation:
            return self.submit_validation(body)
        if self.args.inspect:
            raise PermissionError("Preview mode does not save reviews.")
        with self.lock:
            index = body.get("index")
            if type(index) is not int or not 0 <= index < len(self.queue):
                raise ValueError("Unknown review window.")
            self.ov_check_order(index)
            alias, wid = self.queue[index]
            case = self.cases[alias]
            prior = self.saved.get((alias, wid))
            revision = prior["revision"] if prior else 0
            if body.get("expected_revision") != revision:
                raise FileExistsError("This review changed in another tab. Reload before saving.")
            ask = bool(getattr(self.args, "ask_problems", False))
            review = clean_review(case, case.windows[wid], body.get("review"), ask,
                                  ask_time_critical=self.time_critical)
            record = {
                "schema": "icu_gold_label_review_v4", "run_id": self.run_id,
                "written_at": datetime.now(timezone.utc).isoformat(),
                "operator": self.args.operator, "mode": self.args.mode,
                "label_source": ("independent_clinician" if self.args.mode == "independent"
                                 else "assisted_correction"),
                "adjudication_status": "unadjudicated", "revision": revision + 1,
                "alias": alias, "window_id": wid,
                "task": "oracle_validation" if self.ov else "review",
                "set": self.ov["name"] if self.ov else None,
                "window": {k: case.windows[wid][k] for k in ("start_min", "end_min")},
                "subject_id": case.entry.get("subject_id"),
                "icustay_id": case.entry.get("icustay_id"),
                "source_hashes": case.hashes, "rundir": str(self.rundir),
                "review": review, "acute_problems_asked": ask,
                "elapsed_seconds_since_open": round(time.monotonic() - self.started.get(
                    (alias, wid), time.monotonic()), 2),
            }
            if self.args.mode == "assisted":
                record["original_annotation"] = case.labels[wid]
            if self.ov:
                # What of the Oracle's answer was on screen, so a kept suggestion can be
                # told from an independent agreement afterwards.
                view = self.ov_view((alias, wid))
                record["view"] = view
                if self.view == "crossover":
                    record["session_view"] = "crossover"
                    record["block"], block = self.ov_block(alias)
                    record["crossover_row"] = self.ov_row
                if self.ov_practice:
                    record["practice"] = alias == self.ov_practice_alias
                if self.blind_info:
                    record["blind"] = (alias, wid) in self.blind
                    record["blind_why"] = next((w["why"] for w in self.blind_info["windows"]
                                                if (w["alias"], w["window_id"]) == (alias, wid)), None)
                if view != "raw":
                    shown = self.ov_support(alias, wid)
                    record["support_shown"] = {k: shown.get(k) for k in ("cited", "after", "label",
                                                                         "tc_cited", "findings_version")
                                               if k in shown}
                    if "tc" in shown:
                        record["support_shown"]["tc_label"] = shown["tc"]["label"]
                    record["oracle_provenance"] = case.oracle_provenance()
                if view == "suggestion":
                    record["changed_from_suggestion"] = (
                        review["patient_status"]["label"] != shown.get("label"))
                if view == "suggestion" and self.time_critical and "tc" in shown:
                    record["tc_changed_from_suggestion"] = (
                        review["time_critical"]["label"] != shown["tc"]["label"])
                record["time_critical_asked"] = self.time_critical
                if self.controls:
                    # a deliberately wrong suggestion: changed = caught
                    record["control"] = (alias, wid) in self.controls
            if self.args.developer:
                # Stamped on every record the flag was live for, and separately
                # on the ones where the panel was actually opened. A review
                # taken with the agent's answer on screen is not independent,
                # and the analysis has to be able to drop it.
                agent = self.agent.get((alias, wid))
                record["developer_mode"] = True
                # Whether each switch was on at any point while this window was
                # the one under review. Either being true means the review is
                # not independent.
                record["hindsight_labels_shown"] = bool(body.get("shown_hindsight_labels"))
                record["agent_assessment_shown"] = bool(body.get("shown_agent_assessment"))
                record["ml_model_shown"] = bool(body.get("shown_ml_model"))
                record["physician_answers_shown"] = bool(body.get("shown_physician_answers"))
                record["tool_variants_shown"] = bool(body.get("shown_tool_variants"))
                record["agent_run_available"] = agent is not None
                if agent is not None:
                    record["agent_answer"] = {
                        "patient_status": agent["patient_status"],
                        "domain_status": agent["domain_status"],
                        "source_file": agent["source_file"]}
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            with self.records_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
            self.saved[(alias, wid)] = record
            return {"ok": True, "revision": revision + 1, "navigation": self.navigation()}


def session_payload(console):
    """What GET /session answers: the session's mode, queue and definitions. Also the
    static HTML export's session (tools/export_console_html.py)."""
    nav = console.navigation()
    validation = console.validation
    developer = bool(console.args.developer)
    return {"token": console.token, "navigation": nav,
            "mode": "validation" if validation else console.args.mode,
            "inspect": console.args.inspect,
            "developer": developer,
            "validation": validation,
            "arm": console.arm if validation else None,
            "practice": validation and console.practice,
            # the reader study's sitting (archived 2026-11-25); kept as null so an exported file stays the same
            "study": None,
            "validation_done": validation
            and console.frontier() >= len(console.queue),
            "ask_problems": bool(getattr(console.args,
                                         "ask_problems", False)),
            # What the labels mean - the same text the Oracle
            # and the blinded agent receive, from the one module
            # that defines it. Not model output: safe in every mode.
            "definitions": label_definitions.for_console(),
            # Every run on disk, for the patient picker: which
            # prompt and teacher labelled each patient. Not in
            # validation - run names, aliases (p03_D_long) and
            # teachers all say something about the outcome.
            "catalogue": [] if validation or console.ov
            else CATALOGUE.get(console.rundir.parent),
            "current_run": None if validation or console.ov
            else console.rundir.name,
            "physician_answers": bool(getattr(console, "physicians", None)),
            "tool_variants": bool(getattr(console, "tool_variants", None)),
            "oracle_validation": None if not console.ov else {
                "name": console.ov["name"],
                "patients": len(console.ov["patients"]),
                "view": console.view,
                "controls": bool(console.controls),
                "blind": bool(getattr(console, "blind_info", None)),
                "time_critical": console.time_critical,
                # what the Oracle was asked, word for word (None unless the set's prompt is the one quoted)
                "task": console.ov_task},
            # What "Latest only" filters to (developer switch).
            "current_spec": {"oracle": catalogue.current_spec(),
                             "agent_prompt":
                                 agent_runs.current_prompt_version()}
            if developer else None,
            "agent_windows": [] if validation else sorted(
                f"{a}/{w}" for a, w in console.agent)}


class _Catalogue:
    """Scanned once per runs directory: a manifest and a record per patient.

    Keyed by the directory the open run lives in - normally oracle/runs, a
    temporary one in the tests - so the picker always lists the open run's
    siblings and nothing else.
    """

    def __init__(self):
        self._runs = {}
        self._lock = threading.Lock()

    def get(self, runs_dir):
        runs_dir = Path(runs_dir).resolve()
        with self._lock:
            if runs_dir not in self._runs:
                self._runs[runs_dir] = catalogue.scan(runs_dir)
            return self._runs[runs_dir]


CATALOGUE = _Catalogue()


def switch_console(current: "Console", run_name: str) -> "Console":
    """A console on another run, same reviewer, mode and flags.

    Reviews stay per run: each run has its own source fingerprint and so its
    own review file, exactly as if the console had been started on it. The
    session token is carried over so the open page keeps working. ``--only``
    is dropped because its aliases belonged to the previous run.
    """
    runs_dir = current.rundir.parent
    known = {r["run"] for r in CATALOGUE.get(runs_dir)}
    if run_name not in known:
        raise ValueError(f"No run called {run_name!r}.")
    args = copy.copy(current.args)
    args.only = None
    new = Console(runs_dir / run_name, args)
    if not new.queue:
        raise ValueError(f"{run_name} has no windows to review in {args.mode} mode.")
    new.token = current.token
    return new


class Handler(BaseHTTPRequestHandler):
    console: Console
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args):
        pass

    def send(self, value, status=200, mime="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; "
                         "style-src 'self'; img-src 'self' data:; connect-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlsplit(self.path)
        assets = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if parsed.path in assets:
            name, mime = assets[parsed.path]
            return self.send((WEB_DIR / name).read_bytes(), mime=mime)
        if parsed.path == "/session":
            return self.send(session_payload(self.console))
        if parsed.path == "/case":
            try:
                index = int(parse_qs(parsed.query).get("i", ["0"])[0])
                return self.send(self.console.case_payload(index))
            except ValueError as exc:
                return self.send({"error": str(exc)}, 400)
        return self.send({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path not in ("/submit", "/switch"):
            return self.send({"error": "Not found"}, 404)
        if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), self.console.token):
            return self.send({"error": "Reload this review session before saving."}, 403)
        if self.path == "/switch":
            return self._switch()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 500_000:
                raise ValueError("Invalid review size.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Invalid review.")
            return self.send(self.console.submit(body))
        except PermissionError as exc:
            return self.send({"error": str(exc)}, 403)
        except FileExistsError as exc:
            return self.send({"error": str(exc)}, 409)
        except (ValueError, TypeError) as exc:
            return self.send({"error": str(exc)}, 400)
        except OSError:
            return self.send({"error": "Could not save the review. Your answers remain on screen; retry."}, 500)

    def _switch(self):
        if self.console.validation or self.console.ov:
            return self.send({"error": "A validation session stays on its own queue."}, 400)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if 0 < length <= 10_000 else {}
            new = switch_console(self.console, str(body.get("run", "")))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return self.send({"error": str(exc)}, 400)
        # The class attribute every request reads - one console per server.
        type(self).console = new
        alias = body.get("alias")
        index = next((i for i, (a, _) in enumerate(new.queue) if a == alias), 0)
        first_open = next((i for i, (a, w) in enumerate(new.queue)
                           if a == alias and (a, w) not in new.saved), index)
        print(f"switched to {new.rundir.name} ({len(new.queue)} windows)", flush=True)
        return self.send({"ok": True, "index": first_open, "run": new.rundir.name})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--operator", required=True, help="Reviewer ID, e.g. P01")
    parser.add_argument("--rundir", type=Path, default=PROJECT_DIR / "runs/realicu3")
    parser.add_argument("--only", help="Comma-separated patient aliases")
    parser.add_argument("--out", type=Path, default=PROJECT_DIR / "runs/reviews")
    parser.add_argument("--mode", choices=("independent", "assisted"), default="independent")
    parser.add_argument("--windows", choices=("all", "review", "transitions"), default="all",
                        help="all: every window in the run. review: the payload's "
                             "two-hourly-plus-events subsample. transitions: only "
                             "where the model's label changes, with the window "
                             "before it (assisted mode only).")
    parser.add_argument("--developer", action="store_true",
                        help="Adds two switches to the header: the hindsight "
                             "(Oracle) labels, and the blinded MIRA agent's "
                             "assessment with its whole conversation, and the "
                             "Oracle-trained LightGBM's prediction. NOT for a "
                             "reader study: reviews go to a separate *-developer "
                             "file, and each records which switch was on.")
    parser.add_argument("--ml-predictions", type=Path, default=None,
                        help="Leave-one-patient-out predictions of the Oracle-trained "
                             "LightGBM, for the ML switch. Defaults to "
                             "lightgbm_deterioration_model/runs/lgbm_domains_batch23/loso_predictions.parquet.")
    parser.add_argument("--tool-variants", type=Path,
                        default=PROJECT_DIR.parent / "lightgbm_deterioration_model" / "runs" / "tool_variants_preview"
                        / "variants.json",
                        help="With --developer: the DeteriorationModel tool text in the refit variants A-F "
                             "(Tool_Output_Variants.ipynb), for the 'Tool variants' switch.")
    parser.add_argument("--agent-dir", type=Path, default=None,
                        help="Where the status runs live. Defaults to "
                             "agent/src/raw/evaluable_outputs/status.")
    parser.add_argument("--physician-set", default=None,
                        help="With --developer on a plain --rundir: the Oracle-check set (e.g. "
                             "oracle_validation_v5_gemini38flex) whose physician answers the 'Physician answers' "
                             "switch shows, matched by patient alias and window id.")
    parser.add_argument("--physician-reviews", type=Path, nargs="+", default=None,
                        help="With --developer and --oracle-validation: review folders whose answers "
                             "the 'Physician answers' switch shows. Defaults to runs/reviews and "
                             "runs/reviews_rater2.")
    parser.add_argument("--ask-problems", action="store_true",
                        help="Also ask the acute-problem list (RealICU 1B). Off by "
                             "default: left out of the physician evaluation for now.")
    parser.add_argument("--validation", action="store_true",
                        help="One physician-validation session on the agent's view, for "
                             "testing (with --arm P or PA). Per half hour: the record as "
                             "the blinded agent could read it at the window edge and "
                             "nothing after it, one answer, locked once saved, in time "
                             "order. Only windows with an agent run and an Oracle label.")
    parser.add_argument("--oracle-validation", type=Path,
                        help="Check the Oracle's labels on a drawn set "
                             "(bin/build_oracle_validation.py), as RealICU's physicians did: "
                             "blind to the Oracle, the whole stay in hindsight, one of "
                             "improving / stable / deteriorating per half hour.")
    parser.add_argument("--view", choices=OV_VIEWS,
                        help="With --oracle-validation: raw (default) shows the record only; "
                             "evidence also picks out the records the Oracle cited for the "
                             "half hour, without its label or reasoning; suggestion shows its "
                             "label and reasoning with those records, the label preselected; "
                             "crossover splits the patients into two blocks, first one with the "
                             "suggestion, then one with the records only; which set gets the "
                             "suggestion alternates over the set's readers (the Oracle "
                             "validation). "
                             "A set with practice.json (bin/add_oracle_practice.py) starts "
                             "with its practice patient, never scored.")
    parser.add_argument("--time-critical", action="store_true",
                        help="With --oracle-validation: also ask 1C - does the patient need a "
                             "time-critical intervention at the end of the half hour, yes or no "
                             "(exploratory). Needs a set the Oracle labelled with the actions "
                             "variant; --view evidence/suggestion show its 1C records/answer too.")
    parser.add_argument("--controls", action="store_true",
                        help="With --view suggestion: the half hours in the set's controls.json "
                             "(bin/draw_controls.py) suggest a deliberately wrong label. The "
                             "physicians are told beforehand that some suggestions are wrong.")
    parser.add_argument("--blind", action="store_true",
                        help="With --view suggestion: the half hours in the set's blind.json "
                             "(bin/draw_blind_windows.py) come without a suggestion, records only.")
    parser.add_argument("--arm", choices=tuple(ARM_STEPS),
                        help="With --validation: P = the physician alone, the agent never "
                             "shown; PA = the agent's assessment shown from the start. One "
                             "answer per half hour either way.")
    parser.add_argument("--inspect", action="store_true", help="Preview without saving reviews")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.operator):
        parser.error("operator must contain only letters, numbers, underscores or hyphens")
    # Selecting windows by where the model changed its mind is itself a
    # disclosure of the model's answers, so it cannot be offered to a reviewer
    # who is meant to be working blind.
    if args.windows == "transitions" and args.mode != "assisted":
        parser.error("--windows transitions reveals where the model's label changes; "
                     "it is available in --mode assisted only")
    if args.oracle_validation:
        # --developer is allowed: the switches show the Oracle's hindsight labels (and
        # the agent and ML model), the half hours are free to open in any order, and
        # the answers go to their own *-developer file, which the summary leaves out.
        if (args.validation or args.arm or args.only
                or args.mode != "independent" or args.windows != "all"):
            parser.error("--oracle-validation sets everything itself: no --validation, "
                         "--arm, --only, --mode or --windows")
        args.rundir = args.oracle_validation
        if args.controls and args.view != "suggestion":
            parser.error("--controls belongs to --view suggestion")
        if args.controls and not (args.oracle_validation / "controls.json").exists():
            parser.error(f"{args.oracle_validation.name} has no controls.json; draw them with "
                         "bin/draw_controls.py first")
        if args.blind and args.view != "suggestion":
            parser.error("--blind belongs to --view suggestion")
        if args.blind and not (args.oracle_validation / "blind.json").exists():
            parser.error(f"{args.oracle_validation.name} has no blind.json; draw it with "
                         "bin/draw_blind_windows.py first")
    elif args.view or args.controls or args.time_critical or args.blind:
        parser.error("--view, --controls, --blind and --time-critical belong to --oracle-validation")
    if args.validation and (args.developer or args.mode != "independent"
                            or args.windows != "all" or args.ask_problems):
        parser.error("--validation stands alone: no --developer, --mode assisted, "
                     "--windows or --ask-problems")
    if args.validation and not args.arm:
        parser.error("--validation needs --arm: P (alone) or PA (with the agent from the start)")
    if args.arm and not args.validation:
        parser.error("--arm belongs to --validation")
    try:
        console = Console(args.rundir, args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.developer and not console.agent:
        print("  ! --developer: no status runs matched this run's stays. The panel "
              "will say so rather than appear empty.", flush=True)
    for alias, wid in console.dropped_agent_runs:
        print(f"  ! agent run {alias} {wid} read past its window edge; left out.", flush=True)
    if args.validation and not console.queue:
        parser.error("No window in this run has both a blinded agent run and an Oracle "
                     "label. The agent has run on gold_sample_v6's p03_D_long: "
                     " --rundir oracle/runs/gold_sample_v6 --only p03_D_long")
    if not console.queue:
        parser.error("No windows available for this mode. Assisted mode requires annotations.")
    handler = type("ReviewHandler", (Handler,), {"console": console})
    for port in range(args.port, min(args.port + 40, 65536)):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No available local port.")
    url = f"http://127.0.0.1:{server.server_port}/"
    done = (sum(console.next_step(k) is None for k in console.queue)
            if args.validation else len(console.saved))
    print(f"Status Review UI: {url}\nMode: "
          + (f"ORACLE VALIDATION {console.ov['name']}: {len(console.ov['patients'])} patients, "
             + {"raw": "blind to the Oracle",
                "evidence": "the Oracle's cited records picked out, no label",
                "suggestion": "the Oracle's label suggested, with reasoning and records",
                "crossover": "crossover, block 1 with the suggestion, block 2 records only"
                + (f" (row {console.ov_row + 1}: block 1 "
                   f"{OV_CONDITION_TEXT[console.ov_blocks[0]['condition']]})" if console.ov_blocks else "")
                }[console.view]
             + (", practice patient first" if console.ov_practice else "")
             + (f", {len(console.controls)} suggestions deliberately wrong" if console.controls else "")
             + (", plus 1C (time-critical intervention?)" if console.time_critical else "")
             + ", whole stay in hindsight"
             if console.ov else
             f"PHYSICIAN VALIDATION ({ARM_TEXT[console.arm]})" if args.validation
             else args.mode)
          + (f" + DEVELOPER ({len(console.agent)} agent windows, "
             f"{len(console.ml) if console.ml else 0} ML windows)" if args.developer else "")
          + f" | {len(console.queue)} windows"
          + (f" over {len(console.case_labels)} patients" if args.validation else "")
          + f" | {done} {'complete' if args.validation else 'saved'}\n"
          + ("Preview only; saving disabled." if args.inspect else f"Reviews: {console.records_path}"), flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
