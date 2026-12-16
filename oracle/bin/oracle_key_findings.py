#!/usr/bin/env python
"""What matters in each half hour of an Oracle-check set, as a handover, without an assessment. B.Sc.

    python oracle/bin/oracle_key_findings.py oracle/runs/oracle_validation_v2 --only v01

Since 2026-11-08: the records the Oracle picks out for a half hour (63 of them as chips) were hard to take in at a
glance, so a separate request writes what matters, unassessed.

One request per patient, after the Oracle has labelled it (the model is a flag; the official set uses
Gemini 3.8 Flash on Vertex). It gets, per half hour, the records the Oracle cited that were
measured by the end of the half hour (since v6 its hindsight picks after the end stay out) plus the charted values of
the 4 hours before (since v5, for the course). It returns one short remark per organ system, always all four (RealICU
1A's domains, in the order and under the names the suggestion's reading per system uses), and since v6 under each of
the three answers one or two points that speak for it. Never a verdict in the remarks: the validator rejects the four
labels and grading words; every cited id must be one the model was given, so nothing after the half hour can appear.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import label_review_gui as console_mod  # noqa: E402
from icu_gold import runner  # noqa: E402

#: v2 (2026-11-08): a short handover paragraph per half hour instead of a list of time-stamped value dumps; still one
#: record list per sentence.
#: v3 (the same evening): v2 asked for every repeated value with its time and banned every word of change, which
#: made a list in sentence form. Now: 40-80 words,
#: one sentence per system, ranges and runs ("100 then 80 %") instead of readings, the usual abbreviations, an
#: invented example of the style; still no verdict (the four labels, better/worse), but words for how a value
#: moved are allowed.
#: v4 (later on 2026-11-08): v3 wrote a sentence only for the systems the records covered, so half hours differed in shape,
#: and the records-only view had no counterpart to the suggestion's reading per system. Now every half hour has
#: the same four lines - haemodynamics, respiratory, renal/metabolic, neurology, 1A's domains with 1A's measures,
#: as the suggestion lists them - each a few words of handover shorthand, "Nothing picked out." where no record
#: bears on the system; what was charted after the half hour gets its own line. [after] now follows the
#: console (charted time at or after the end), not record availability, which marked every lab "after".
#: The same evening, before any v4 file was used: the first batch failed on radiology comparisons ("oedema
#: minimally improved", "stable") and charted wake-up reasons ("unstable vent status"), which the validator
#: rightly rejects; the prompt now asks for the plain difference ("less oedema than the prior film"). All
#: patients were rerun with that prompt, so every v4 file comes from the same text.
#: v5 (2026-11-08 night, from a read of the e-mail console): a remark is now one or two sentences, up to 30 words, and
#: leads with the course - from what to what, since when, or unchanged. The Oracle's picked records rarely hold
#: the hours before, so each half hour also gets a trend context: every charted vital sign, ventilator setting,
#: neurological score, drug, output and lab of the 4 hours before it and within it, from the record itself
#: (TREND_MIN, TREND_GROUPS). The remarks may cite those too; the console's "All records it picked out" stays the
#: Oracle's selection.
#: v6 (2026-11-09, for the e-mailed P01/P02 files): under each of the three answers, one or two points that speak for
#: it, each with its reason and records, never which answer is right; and nothing after the half hour - the model
#: gets only records measured by its end (the Oracle's picked records after it are left out of the input), the
#: "later" line is gone, and every cited id must lie before the end.
#: v7 (2026-11-09 evening):
#: the labels keep RealICU 1A's wording ("relative to the provided context"), and the key findings now take their
#: reference from the Oracle instead of a fixed 4 h. v6 led every remark with the 4-h course, while the Oracle's label
#: often compared with something else (v07 w00750: the key findings read acid-base flat over 2 h, the Oracle read the
#: DKA improving since admission). The model now gets, per half hour, the Oracle's reading (overall and per system,
#: as the console's suggestion shows it) and leads each remark with the course against the same point of the stay
#: that reading compares with, named ("since admission", "since the intubation at 30:00"); the 4-h trend context stays
#: as detail and is the fallback where the reading names no reference or one after the half hour. Still no verdict
#: in the remarks, still nothing after the half hour (the reading is used for its reference only; ids are checked).
VERSION = "bsc-key-findings-v7"
ANSWERS = ("improving", "stable", "deteriorating")
TREND_MIN = 240
TREND_GROUPS = ("vital", "airway", "neuro", "drug", "output", "lab")
SYSTEMS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")
#: what each system covers: RealICU 1A, verbatim (label_definitions.DOMAIN_MEASURES)
from icu_gold.label_definitions import DOMAIN_MEASURES, LABEL_DEFINITIONS  # noqa: E402
NOTHING = "Nothing picked out."
#: the verdict on the half hour is the physician's: the four labels and their synonyms, and words that grade a
#: system, stay banned. Words for how a value moved (rose, fell, weaned, trend) are allowed since v3 (2026-11-08);
#: descriptive terms a value or the record defines (hypotensive, febrile, deeply sedated) too.
BANNED = re.compile(r"\b(improv\w*|deteriorat\w*|stable|stabili[sz]\w*|unstable|worsen\w*|better|worse|"
                    r"recover\w*|reassur\w*|concerning|alarming|worrying|unremarkable|unconcerning|"
                    r"critical(ly)?|within normal|instabilit\w*|insufficient_data)\b", re.I)
REMARK_WORDS = 36          # "at most 30" in the prompt, a little slack before a rejection
_REMARK = {"type": "object", "additionalProperties": False, "required": ["remark", "evidence_ids"],
           "properties": {"remark": {"type": "string"},
                          "evidence_ids": {"type": "array", "items": {"type": "string"}}}}
_ARG = {"type": "object", "additionalProperties": False, "required": ["point", "because", "evidence_ids"],
        "properties": {"point": {"type": "string"}, "because": {"type": "string"},
                       "evidence_ids": {"type": "array", "items": {"type": "string"}}}}
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["windows"],
    "properties": {"windows": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["window_id", "systems", "arguments"],
        "properties": {
            "window_id": {"type": "string"},
            "systems": {"type": "object", "additionalProperties": False, "required": list(SYSTEMS),
                        "properties": {k: _REMARK for k in SYSTEMS}},
            "arguments": {"type": "object", "additionalProperties": False, "required": list(ANSWERS),
                          "properties": {k: {"type": "array", "items": _ARG} for k in ANSWERS}}}}}},
}

PROMPT = """You hand over an ICU patient to a colleague at the bedside, one half hour at a time. The colleague will
judge for themselves whether the patient is improving, stable or deteriorating in that half hour; your
handover must let them see the picture and the course at a glance and must not judge it for them.

For each half hour below you get four things: the records that matter for it, picked out of the stay; the first
charted value of each measure in the stay; a trend context - the vital signs, ventilator settings, neurological scores, drugs, outputs and labs charted in the 4 hours
before the half hour and within it; and a reviewer's reading of the half hour, overall and per organ system. The
reading was written with the whole stay in view. Use it for one thing only: the point of reference. The answers are
defined "relative to the provided context", and your handover must describe the course against the same context the
reading compares with - since ICU admission, since an event (an intubation, an operation, a fluid bolus), since the
morning panel, or over the last hours. Do not copy its verdict or its words.

Every record you get was measured or documented by the end of that half hour; nothing later exists for this task:
never mention what came after it (a later result, a later intervention, how the stay went on or ended), even where
the reading does. Write a remark for each of the four organ systems - always all four, in this order, even when one
has little:

{systems}

- One or two sentences, at most 30 words, in the shorthand of a registrar's handover.
- Lead with the course against the reading's point of reference for that system, and name it: where the half
  hour's values stand and where they stood then - "since admission: glucose 268, from >700", "MAP 95-98, up from
  75-80 before the bolus at 30:00", "HR 100-101, unchanged over 4 h". The values of that point come from the
  picked-out records, the first charted values or the trend context. Every value you write must stand in a record
  you were given, and that record goes into evidence_ids; a value only the reading mentions is not yours to write.
  If the reading names no reference, or one after the half hour, or one whose values you were not given, take the
  course over the trend context's 4 h and say so.
- Then, in a few words, the last hours if they ran differently ("flat over the last 2 h").
- Then what was running or done: drugs and doses (and their changes), ventilator settings, fluids, procedures.
- Ranges and runs, not every reading; the usual abbreviations (HR, MAP, SpO2, FiO2, PEEP, RR, RASS, GCS); leave
  out the units clinicians take for granted (mmHg, bpm, cmH2O). Times as the records give them (hh:mm since ICU
  admission).
- Describe, never judge. Values, devices, drugs, what was done, and how values moved ("rose", "fell", "weaned",
  "unchanged") are the handover; terms the values or the record define (intubated, hypotensive, febrile, deeply
  sedated) are fine. No verdict on a system or the patient: not improving, stable, deteriorating, better, worse,
  unremarkable, reassuring, concerning, critical - that is the colleague's call.
- Do not carry over a grading word from the record either. Where a report compares with an earlier study, say what
  is there and how it differs: "CXR: less oedema than the prior film, small left effusion", "CXR oedema and
  right-base opacity unchanged" - not the report's improved, worsened or stable. A charted reason in such words
  becomes its plain content: "wake-up deferred: ICP, vent settings", not "unstable".
- Imaging, a culture or a note goes under the system it concerns (a chest film under respiratory); leave out what
  concerns none of the four.
- If no record in either list bears on a system, the remark is exactly "{nothing}" with no records.
- No diagnosis the records do not state, no recommendation.
- evidence_ids: the records the remark rests on, ids from that half hour's two lists only.

The style, with invented values:
- hemodynamic: "MAP 95-98, up from 75-80 at 30:00; HR 100-101 in sinus tachycardia, unchanged over 4 h. No
  vasopressor."
- respiratory: "SpO2 97 % on 2 L nasal cannula throughout; RR 19, down from 26 at 31:00. CT: bilateral nodules,
  effusions."
- renal_metabolic: "Urine 110 mL/h, 60-80 mL/h in the hours before; creatinine 0.5, urea 8, unchanged from the
  morning panel."
- neurological: "Alert and oriented, GCS 15 since 32:00 (14 before); RASS 0, no sedation."

Then the three answers the colleague chooses from, as defined for them:
{answers}
Under each answer give one or two short points that speak for it ("point"), each with its reason ("because") and the
records it rests on (evidence_ids). Judge each point against the same point of reference as the remarks, and name it
in the reason. Give every answer its strongest point, even when it is weak; a point says what speaks for that answer,
never which answer you think is right, and never anything after the half hour.

Patient: {patient}

{windows}

Answer with JSON: {{"windows": [{{"window_id": "...", "systems": {{{keys}}}, "arguments": {{"improving": [...], "stable": [...], "deteriorating": [...]}}}}]}},
each system as {{"remark": "...", "evidence_ids": ["..."]}}, each argument as {{"point": "...", "because": "...", "evidence_ids": ["..."]}};
one entry per half hour above, in the same order."""


def hhmm(minute):
    if minute is None:
        return "undated"
    neg, a = minute < 0, abs(minute)
    return f"{'-' if neg else ''}{int(a // 60)}:{int(a % 60):02d}"


def charted_after(r, end):
    """The console's rule (Console.ov_support): charted at or after the half hour's end. Not record
    availability - every lab has an unknown one, which would mark every gas "after"."""
    return r.get("t") is not None and r["t"] >= end


def line(r, end):
    tag = " [after]" if charted_after(r, end) else ""
    if r.get("type") == "note":
        text = re.sub(r"\s+", " ", str(r.get("text") or "")).strip()
        return f"[{r['id']}] {hhmm(r.get('t'))}{tag} {r.get('name')}" \
               f"{' (' + r['description'] + ')' if r.get('description') else ''}: {text[:2500]}"
    value = "" if r.get("value") is None else f" {r['value']}{' ' + r['unit'] if r.get('unit') else ''}"
    return f"[{r['id']}] {hhmm(r.get('t'))}{tag} {r.get('group')}: {r.get('name')}{value}"


def cited(label):
    st = label.get("patient_status") or {}
    return list(dict.fromkeys((st.get("available_evidence_ids") or [])
                              + (st.get("hindsight_or_unknown_availability_ids") or [])))


def reading(label):
    """v7: the Oracle's reading of the half hour, as the console's suggestion shows it - for its point of reference."""
    st, dom = label.get("patient_status") or {}, label.get("domain_status") or {}
    rows = [f"- {k}: {(dom.get(k) or {}).get('rationale', '').strip()}" for k in SYSTEMS
            if (dom.get(k) or {}).get("rationale")]
    if not st.get("rationale") and not rows:
        return "The reviewer's reading: none.\n"
    return ("The reviewer's reading (for its point of reference only):\n"
            f"- overall: {st.get('rationale', '').strip()}\n" + "\n".join(rows) + "\n")


def validate(result, wanted):
    """wanted: {window_id: the ids the model was given - all measured before the end of the half hour}."""
    errors = []
    got = {w.get("window_id"): w for w in result.get("windows") or []}
    for wid in wanted:
        w = got.get(wid)
        if not w:
            errors.append(f"{wid}: missing")
            continue
        for name in SYSTEMS:
            item = (w.get("systems") or {}).get(name) or {}
            text, ev = (item.get("remark") or "").strip(), item.get("evidence_ids") or []
            words = len(text.split())
            if words > REMARK_WORDS:
                errors.append(f"{wid} {name}: {words} words, want at most {REMARK_WORDS - 6}")
            bad = sorted({m.group(0).lower() for m in BANNED.finditer(text)})
            if bad:
                errors.append(f"{wid} {name}: grading word(s) {', '.join(bad)} in: {text[:90]}")
            stray = [i for i in ev if i not in wanted[wid]]
            if stray:
                errors.append(f"{wid} {name}: ids not in this half hour's lists: {', '.join(stray)}")
            if not text:
                errors.append(f'{wid} {name}: empty; write "{NOTHING}" if no record bears on it')
            elif not ev and text != NOTHING:
                errors.append(f'{wid} {name}: a remark without records (or exactly "{NOTHING}"): {text[:90]}')
            elif ev and text == NOTHING:
                errors.append(f'{wid} {name}: "{NOTHING}" with records')
        for answer in ANSWERS:
            points = (w.get("arguments") or {}).get(answer) or []
            if not 1 <= len(points) <= 2:
                errors.append(f"{wid} arguments.{answer}: give one or two points")
            for pt in points:
                ev = pt.get("evidence_ids") or []
                if not ev:
                    errors.append(f"{wid} arguments.{answer}: a point without records: {pt.get('point', '')[:80]}")
                stray = [i for i in ev if i not in wanted[wid]]
                if stray:
                    errors.append(f"{wid} arguments.{answer}: ids not in this half hour's lists (nothing after it): "
                                  f"{', '.join(stray)}")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("set", type=Path)
    p.add_argument("--only", required=True, help="comma-separated aliases")
    p.add_argument("--backend", default="vertex")
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--effort", default="high")
    p.add_argument("--force", action="store_true")
    p.add_argument("--service-tier", default=None, help="vertex: flex (default there) or standard")
    a = p.parse_args()
    setdir = a.set.resolve()
    args = argparse.Namespace(operator="KEYFINDINGS", rundir=setdir, only=None, out=setdir / ".unused",
                              mode="independent", windows="all", developer=False, ml_predictions=None,
                              agent_dir=None, ask_problems=False, validation=False, oracle_validation=setdir,
                              view="raw", time_critical=False, controls=False, study=None, arm=None,
                              inspect=True, port=0, no_browser=True)
    con = console_mod.Console(setdir, args)
    manifest = {e["alias"]: e for e in json.loads((setdir / "manifest.json").read_text())["patients"]}
    practice = json.loads((setdir / "practice.json").read_text()) if (setdir / "practice.json").exists() else None
    if practice:
        manifest[practice["alias"]] = practice["entry"]
    for alias in a.only.split(","):
        out = setdir / alias / "key_findings.json"
        if out.exists() and not a.force:
            print(f"{alias}: present; --force to replace")
            continue
        case = con.cases[alias]
        p_ = case.payload
        patient = (f"{p_.get('age_years')} y, {p_.get('sex')}, {p_.get('first_care_unit')}, admitted for "
                   f"{p_.get('admission_diagnosis_text') or 'not stated'}")
        wanted, blocks = {}, []
        for wid in manifest[alias]["study_window_ids"]:
            w, label = case.windows[wid], case.labels.get(wid) or {}
            # v6: only what was measured by the end of the half hour - the Oracle's hindsight picks after it stay out
            ids = [i for i in cited(label) if i in case.by_id and not charted_after(case.by_id[i], w["end_min"])]
            recs = sorted((case.by_id[i] for i in ids), key=lambda r: (r.get("t") is None, r.get("t") or 0))
            # v5: the course into the half hour, from the record itself
            trend = [r for r in case.records
                     if r.get("type") == "measurement" and r.get("group") in TREND_GROUPS and r["id"] not in ids
                     and r.get("t") is not None and w["start_min"] - TREND_MIN <= r["t"] < w["end_min"]]
            # v7: where the stay started, for a reference since admission - the first charted value of each measure
            seen, first = set(ids) | {r["id"] for r in trend}, {}
            for r in case.records:
                if (r.get("type") == "measurement" and r.get("group") in TREND_GROUPS and r.get("t") is not None
                        and r["t"] < w["start_min"] - TREND_MIN and r["id"] not in seen):
                    k = (r.get("group"), r.get("name"))
                    if k not in first or r["t"] < first[k]["t"]:
                        first[k] = r
            first = sorted(first.values(), key=lambda r: r["t"])
            wanted[wid] = set(ids) | {r["id"] for r in trend} | {r["id"] for r in first}
            blocks.append(f"## Half hour {wid}: {hhmm(w['start_min'])}-{hhmm(w['end_min'])}\n"
                          + reading(label)
                          + "Picked out of the whole stay:\n"
                          + "\n".join(line(r, w["end_min"]) for r in recs)
                          + "\nFirst charted value of each measure in this stay (for a reference since admission):\n"
                          + "\n".join(line(r, w["end_min"]) for r in first)
                          + f"\nTrend context, {hhmm(w['start_min'] - TREND_MIN)} to {hhmm(w['end_min'])}:\n"
                          + "\n".join(line(r, w["end_min"]) for r in trend))
        systems = "\n".join(f"- {k} ({DOMAIN_MEASURES[k]['name']}): {DOMAIN_MEASURES[k]['measures']}"
                            for k in SYSTEMS)
        answers = "\n".join(f"- {k}: {LABEL_DEFINITIONS[k]}" for k in ANSWERS)
        prompt = PROMPT.format(patient=patient, windows="\n\n".join(blocks), systems=systems, answers=answers,
                               nothing=NOTHING, keys=", ".join(f'"{k}": {{...}}' for k in SYSTEMS))
        errors, result, transport = [], None, None
        for attempt in (1, 2, 3, 4):
            text = prompt if attempt == 1 else prompt + "\n\nYour previous answer was rejected:\n- " + \
                "\n- ".join(errors) + "\nWrite it again without these problems."
            key = hashlib.sha256((text + a.model + a.effort).encode()).hexdigest()[:16]
            workdir = setdir / alias / "job_key_findings" / key
            saved, runner.SCHEMA = runner.SCHEMA, SCHEMA
            try:
                raw, transport = runner._call(a.backend, text, workdir, a.model, 1800, reasoning_effort=a.effort,
                                              service_tier=a.service_tier)
            finally:
                runner.SCHEMA = saved
            try:
                result = json.loads(raw) if raw else None
            except json.JSONDecodeError as exc:
                result, errors = None, [f"invalid JSON: {exc}"]
                continue
            errors = validate(result or {}, wanted) if result else ["no output"]
            print(f"{alias} attempt {attempt}: {'valid' if not errors else '; '.join(errors)[:600]}", flush=True)
            if not errors:
                break
        run = {"alias": alias, "version": VERSION, "model": a.model, "effort": a.effort, "backend": a.backend,
               "status": "valid" if not errors else "invalid", "errors": errors,
               "usage": (transport or {}).get("usage"), "seconds": (transport or {}).get("seconds")}
        (setdir / alias / "key_findings_run.json").write_text(json.dumps(run, indent=1))
        if errors:
            continue
        windows, arguments = {}, {}
        for w in result["windows"]:
            arguments[w["window_id"]] = {k: w["arguments"][k] for k in ANSWERS}
            # one finding per system, in the suggestion's order, then the later line if there is one;
            # "after_window" from the record times (validated above), not the model's word
            rows = [{"system": k, "finding": w["systems"][k]["remark"].strip(),
                     "evidence_ids": w["systems"][k]["evidence_ids"], "after_window": False} for k in SYSTEMS]
            windows[w["window_id"]] = rows
        out.write_text(json.dumps({"version": VERSION, "model": a.model, "effort": a.effort, "backend": a.backend,
                                   "windows": windows, "arguments": arguments}, indent=1, ensure_ascii=False))
        print(json.dumps(windows, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
