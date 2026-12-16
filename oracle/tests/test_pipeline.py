"""Synthetic end-to-end checks. No patient data, no network, no model call.

Proves the parts that must not be taken on trust: that the validator rejects
leakage and invention rather than passing a plausible-looking answer, and that
the trigger derivation masks what it cannot observe instead of calling it a
negative.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from icu_gold import targets
from icu_gold.contract import (PROMPT_PROVENANCE, REALICU_ASSESSMENT,
                               format_prompt, resolve_evidence, validate_result)

# Two contiguous windows and one after a gap, so the gap mask is exercised.
WINDOWS = [
    {"window_id": "w00030", "start_min": 0, "end_min": 30, "is_anchor_window": False},
    {"window_id": "w00060", "start_min": 30, "end_min": 60, "is_anchor_window": True},
    {"window_id": "w00300", "start_min": 270, "end_min": 300, "is_anchor_window": False},
]
EVENTS = [
    # known before w00030 closes
    {"id": "e1", "t": 10.0, "a": 12.0, "k": "hearrate", "v": 88.0, "u": "bpm"},
    # charted inside w00060 but filed after it closes: hindsight at 60
    {"id": "e2", "t": 40.0, "a": 95.0, "k": "meanartepresarte", "v": 55.0, "u": "mmHg"},
    # a lab: no storetime column exists, so availability is unknown forever
    {"id": "e3", "t": 45.0, "a": None, "k": "lactbloo", "v": 4.2, "u": "mmol/L"},
    {"id": "e4", "t": 280.0, "a": 281.0, "k": "hearrate", "v": 130.0, "u": "bpm"},
]
NOTES = [
    {"id": "n1", "t": 50.0, "a": 58.0, "category": "Physician", "description": "ICU note",
     "availability_basis": "storetime", "src": "NOTEEVENTS:1",
     "text": "Hypotensive, starting norepinephrine."},
    {"id": "n2", "t": 1000.0, "a": None, "category": "Discharge summary",
     "description": "Report", "availability_basis": "unknown_date_only",
     "date_only": True, "hindsight_only": True, "src": "NOTEEVENTS:2",
     "text": "Septic shock on day 1."},
]
PAYLOAD = {
    "version": "test", "patient_alias": "t01", "windows": WINDOWS,
    "dictionary": {"hearrate": "Heart rate", "meanartepresarte": "MAP (arterial)",
                   "lactbloo": "Lactate (Blood)"},
    "events": EVENTS, "notes": NOTES,
}


def evidence(available=(), hindsight=()):
    return {"available_evidence_ids": list(available),
            "hindsight_or_unknown_availability_ids": list(hindsight)}


def domains(**overrides):
    """The four 1A domains, defaulting to stable so a test names only the one
    it is about."""
    from icu_gold.contract import STATUS_DOMAINS
    return {name: {"label": overrides.get(name, "stable"), "rationale": "synthetic"}
            for name in STATUS_DOMAINS}


def problem(key, change, available=(), hindsight=(), domain="hemodynamic"):
    return {"problem_key": key, "problem_name": key.replace("_", " "),
            "domain": domain, "state": "active", "change": change,
            "rationale": "synthetic", **evidence(available, hindsight)}


GOOD = {"patient_alias": "t01", "windows": [
    {"window_id": "w00030", "domain_status": domains(),
     "patient_status": {"label": "stable", "rationale": "s", **evidence(["e1"])},
     "acute_problems_assessable": True, "acute_problems": [], "uncertainties": []},
    {"window_id": "w00060",
     "domain_status": domains(hemodynamic="deteriorating", neurological="insufficient_data"),
     "patient_status": {"label": "deteriorating", "rationale": "s",
                        **evidence(["n1"], ["e2", "e3"])},
     "acute_problems_assessable": True,
     "acute_problems": [problem("shock", "new", ["n1"], ["e2", "e3"])],
     "uncertainties": ["lactate release time unknown"]},
    {"window_id": "w00300", "domain_status": domains(hemodynamic="deteriorating"),
     "patient_status": {"label": "deteriorating", "rationale": "s", **evidence(["e4"])},
     "acute_problems_assessable": True,
     "acute_problems": [problem("shock", "worsening", ["e4"])],
     "uncertainties": []},
]}


def tamper(mutate):
    import copy
    clone = copy.deepcopy(GOOD)
    mutate(clone)
    return validate_result(PAYLOAD, clone)


def main():
    import ast
    import copy
    import hashlib
    import json
    import tempfile
    from unittest.mock import patch
    from icu_gold.runner import annotate
    checks = []

    prompt = format_prompt(PAYLOAD)
    upstream = Path(__file__).resolve().parents[1] / "RealICU-Bench/prompts/oracle_prompt.py"
    module = ast.parse(upstream.read_text(encoding="utf-8"))
    assignment = next(n for n in module.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "ORACLE_PROMPT_TEMPLATE"
                              for t in n.targets))
    original = ast.literal_eval(assignment.value.func.value).strip()
    expected = original[original.index("### 1A. Current Status"):
                        original.index("\n\n## PART 2 — ACTION REVIEW")]
    checks.append(("1A and 1B match the released upstream prompt byte for byte",
                   REALICU_ASSESSMENT.encode() == expected.encode()
                   and expected in prompt))
    checks.append(("clinical sections occur once; action-review sections are excluded",
                   prompt.count("### 1A.") == prompt.count("### 1B.") == 1
                   and "### 2A." not in prompt and "### 2B." not in prompt))
    checks.append(("prompt carries every record id",
                   all(f"\n{r['id']}|" in prompt or f'"id":"{r["id"]}"' in prompt
                       for r in EVENTS) and "n1" in prompt and "n2" in prompt))
    checks.append(("prompt is deterministic", prompt == format_prompt(PAYLOAD)))
    with_src = copy.deepcopy(PAYLOAD)
    with_src["events"][0]["src"] = "CHARTEVENTS:123456"
    rendered = format_prompt(with_src)
    checks.append(("source row ids never reach the prompt; the record ids do",
                   '"src"' not in rendered and "CHARTEVENTS:123456" not in rendered
                   and "NOTEEVENTS:1" not in rendered
                   and all(f"\n{e['id']}|" in rendered for e in EVENTS)
                   and all(f'"id":"{n["id"]}"' in rendered for n in NOTES)))
    checks.append(("the prompt never reveals which window holds the event",
                   any(w["is_anchor_window"] for w in WINDOWS)
                   and not any(flag in prompt for flag in
                               ("is_anchor_window", "holds_documented_event",
                                "in_review_subsample"))
                   and all(f'"window_id":"{w["window_id"]}"' in prompt
                           for w in WINDOWS)))

    checks.append(("clean annotation validates", validate_result(PAYLOAD, GOOD) == []))

    # Exercise the real runner with synthetic responses, never a model call.
    with tempfile.TemporaryDirectory() as folder:
        patient_dir = Path(folder)
        (patient_dir / "payload.json").write_text(json.dumps(PAYLOAD))
        answers = [(json.dumps(dict(GOOD, windows=GOOD["windows"][:2])),
                    {"backend": "synthetic"}),
                   (json.dumps(dict(GOOD, windows=GOOD["windows"][2:])),
                    {"backend": "synthetic"})]
        with patch("icu_gold.runner._call", side_effect=answers) as backend:
            run = annotate(patient_dir, backend="synthetic", windows_per_request=2)
        checks.append(("runner records prompt provenance separately from payload version",
                       run["status"] == "valid"
                       and run["payload_version"] == "test"
                       and run["prompt_provenance"] == PROMPT_PROVENANCE))
        calls = backend.call_args_list
        checks.append(("each chunk preserves the exact input sent and its hash",
                       all((c.args[2] / "prompt.txt").read_text() == c.args[1]
                           and hashlib.sha256(c.args[1].encode()).hexdigest()
                           == t["prompt_sha256"]
                           and json.loads((c.args[2] / "prompt_provenance.json").read_text())
                           == PROMPT_PROVENANCE
                           for c, t in zip(calls, run["transports"]))
                       and len(calls) == 2))
        second = calls[1].args[1]
        checks.append(("later chunk retains established problem identity with new prompt",
                       'ESTABLISHED PROBLEM KEYS' in second
                       and '[{"domain":"hemodynamic","problem_key":"shock",'
                           '"problem_name":"shock"}]' in second))
        checks.append(("a patient's chunks share the whole record as a prefix",
                       second.index("ESTABLISHED PROBLEM KEYS")
                       > second.index("Septic shock on day 1.")
                       and calls[0].args[1][:calls[0].args[1].index("REQUESTED WINDOWS")]
                       == second[:second.index("ESTABLISHED PROBLEM KEYS")]))
        checks.append(("the chunk states how many windows it wants",
                       "assess all 2 of these" in calls[0].args[1]
                       and "return exactly 2 window objects" in calls[0].args[1]
                       and "assess all 1 of these" in second))

    def leak(c):
        c["windows"][1]["patient_status"]["available_evidence_ids"] = ["e2"]
        c["windows"][1]["patient_status"]["hindsight_or_unknown_availability_ids"] = ["e3"]
    checks.append(("misbucketed evidence is not a fatal error", tamper(leak) == []))

    leaked = copy.deepcopy(GOOD); leak(leaked)
    fixed, notes, _ = resolve_evidence(PAYLOAD, leaked)
    status = fixed["windows"][1]["patient_status"]
    checks.append(("a late-filed event is moved out of available",
                   status["available_evidence_ids"] == []
                   and set(status["hindsight_or_unknown_availability_ids"]) == {"e2", "e3"}))
    checks.append(("the disagreement is recorded, not swallowed",
                   any(n["record_id"] == "e2" and n["model_said"] == "available"
                       and n["actually"] == "hindsight_or_unknown" for n in notes)))
    checks.append(("the model's own claim is preserved for audit",
                   status["model_claimed_available_ids"] == ["e2"]))

    lab_claim = copy.deepcopy(GOOD)
    lab_claim["windows"][1]["acute_problems"][0]["available_evidence_ids"] = ["n1", "e3"]
    lab_claim["windows"][1]["acute_problems"][0][
        "hindsight_or_unknown_availability_ids"] = ["e2"]
    lab_fixed, _, _ = resolve_evidence(PAYLOAD, lab_claim)
    checks.append(("a lab with no release time can never resolve to available",
                   "e3" not in lab_fixed["windows"][1]["acute_problems"][0][
                       "available_evidence_ids"]))

    # An invented id among good ones is dropped and counted. An invented id
    # that is the label's ONLY support is fatal: there is nothing to repair.
    partly = copy.deepcopy(GOOD)
    partly["windows"][2]["patient_status"]["available_evidence_ids"] = ["e4", "e999"]
    checks.append(("an invented id alongside real ones is not fatal",
                   validate_result(PAYLOAD, partly) == []))
    pfixed, _, prep = resolve_evidence(PAYLOAD, partly)
    checks.append(("the invented id is dropped and counted",
                   "e999" not in pfixed["windows"][2]["patient_status"]["available_evidence_ids"]
                   and any(r["record_id"] == "e999"
                           and r["fault"] == "citation_not_in_payload" for r in prep)))

    def invent(c):
        c["windows"][0]["patient_status"]["available_evidence_ids"] = ["e999"]
    checks.append(("a label whose every id is invented is rejected",
                   any("every cited id is invented" in e for e in tamper(invent))))

    def drop(c):
        c["windows"].pop()
    checks.append(("missing window is rejected",
                   any("windows missing" in e for e in tamper(drop))))

    def bare(c):
        c["windows"][0]["patient_status"]["available_evidence_ids"] = []
    checks.append(("non-abstaining label with no evidence is rejected",
                   any("lacks evidence" in e for e in tamper(bare))))

    dup = copy.deepcopy(GOOD)
    dup["windows"][2]["patient_status"]["hindsight_or_unknown_availability_ids"] = ["e4"]
    checks.append(("an id in both lists is not fatal",
                   validate_result(PAYLOAD, dup) == []))
    dfixed, _, drep = resolve_evidence(PAYLOAD, dup)
    st = dfixed["windows"][2]["patient_status"]
    checks.append(("the duplicate is collapsed to one bucket and counted",
                   st["available_evidence_ids"] == ["e4"]
                   and st["hindsight_or_unknown_availability_ids"] == []
                   and any(r["fault"] == "duplicate_citation" for r in drep)))

    # Since 2026-09-23 a key filed under a second domain is repaired, not fatal
    # (contract.validate_result): the domain is only an index, and resolve_evidence
    # keeps the first domain and records the repair.
    redomain = copy.deepcopy(GOOD)
    redomain["windows"][2]["acute_problems"][0]["domain"] = "respiratory"
    checks.append(("a problem_key changing domain is not fatal",
                   validate_result(PAYLOAD, redomain) == []))
    rfixed, _, rrep = resolve_evidence(PAYLOAD, redomain)
    keyed = {p["problem_key"]: p["domain"] for w in rfixed["windows"] for p in w["acute_problems"]}
    checks.append(("the second domain is normalised to the first and counted",
                   any(r["fault"] == "problem_domain_normalised" for r in rrep)
                   and len({(p["problem_key"], p["domain"]) for w in rfixed["windows"]
                            for p in w["acute_problems"]}) == len(keyed)))

    def ghost(c):
        c["windows"][0]["acute_problems_assessable"] = False
        c["windows"][0]["acute_problems"] = [problem("x", "new", ["e1"])]
    checks.append(("problems under assessable=false are rejected",
                   any("marked unassessable" in e for e in tamper(ghost))))

    resolved, _, _ = resolve_evidence(PAYLOAD, GOOD)
    rows = targets.derive(PAYLOAD, resolved)
    stats = targets.summarise(rows)
    checks.append(("first window with nothing qualifying is a negative",
                   rows[0]["y_review_now"] == 0))

    first_new = copy.deepcopy(GOOD)
    first_new["windows"][0]["acute_problems"] = [problem("shock", "new", ["e1"])]
    first_rows = targets.derive(PAYLOAD, first_new)
    checks.append(("a new problem in the first window is masked, not positive",
                   first_rows[0]["y_review_now"] is None
                   and first_rows[0]["masks"] == ["first_window_new:shock"]))

    abstain = copy.deepcopy(GOOD)
    abstain["windows"][0]["patient_status"] = {
        "label": "insufficient_data", "rationale": "no data", **evidence()}
    abstain_rows = targets.derive(PAYLOAD, abstain)
    checks.append(("an abstained window is masked, never a negative",
                   abstain_rows[0]["y_review_now"] is None
                   and "insufficient_data" in abstain_rows[0]["reason"]))
    checks.append(("contiguous new problem triggers",
                   rows[1]["y_review_now"] == 1
                   and rows[1]["triggers"][0]["change"] == "new"))
    checks.append(("worsening across a 210-minute gap is masked",
                   rows[2]["y_review_now"] is None
                   and any(m.startswith("after_gap") for m in rows[2]["masks"])))
    checks.append(("a positive supported only by a note is flagged observable",
                   rows[1]["observable_now"] is True))
    checks.append(("summary counts agree",
                   stats["positive"] == 1 and stats["negative"] == 1
                   and stats["masked"] == 1))

    # --- v4: the four 1A domains -------------------------------------------
    def drop_domains(c):
        del c["windows"][1]["domain_status"]
    checks.append(("a window without the four domain statuses is rejected",
                   any("domain_status" in e for e in tamper(drop_domains))))

    def bad_domain(c):
        c["windows"][0]["domain_status"]["hemodynamic"]["label"] = "worsening"
    checks.append(("a domain label outside the four-value set is rejected",
                   tamper(bad_domain) != []))

    def extra_domain(c):
        c["windows"][0]["domain_status"]["infectious"] = {"label": "stable",
                                                          "rationale": "x"}
    checks.append(("a fifth status domain is rejected",
                   tamper(extra_domain) != []))

    checks.append(("the overall status may differ from the domain majority",
                   validate_result(PAYLOAD, GOOD) == []
                   and GOOD["windows"][1]["patient_status"]["label"] == "deteriorating"
                   and sum(d["label"] == "deteriorating" for d in
                           GOOD["windows"][1]["domain_status"].values()) == 1))

    checks.append(("y_status maps improving/stable/deteriorating to +1/0/-1",
                   [r["y_status"] for r in rows] == [0, -1, -1]))
    checks.append(("an abstained status has no y_status, not a zero",
                   abstain_rows[0]["y_status"] is None))
    checks.append(("domain labels survive derivation and the deteriorating ones "
                   "are listed",
                   rows[1]["domain_status"]["neurological"] == "insufficient_data"
                   and rows[1]["deteriorating_domains"] == ["hemodynamic"]))
    checks.append(("the alarm fires on a contiguous entry into deteriorating only",
                   [r["entered_deteriorating"] for r in rows] == [False, True, False]))
    checks.append(("summary counts the entries and the per-domain labels",
                   stats["entries_into_deteriorating"] == 1
                   and stats["y_status_counts"] == {"-1": 2, "0": 1}
                   and stats["domain_status_counts"]["hemodynamic"]
                   == {"deteriorating": 2, "stable": 1}))

    # An interrupted run stops a patient mid-way; the rerun must not pay twice.
    def interrupted(outcomes):
        def call(backend, prompt, workdir, model, timeout, **options):
            ok, raw = outcomes.pop(0)
            if ok:                                  # the backend writes its answer to result.json
                (workdir / "result.json").write_text(raw)
            return (raw if ok else None), {"backend": "vertex", "fatal_error": not ok}
        return call
    first_half = json.dumps(dict(GOOD, windows=GOOD["windows"][:2]))
    second_half = json.dumps(dict(GOOD, windows=GOOD["windows"][2:]))
    with tempfile.TemporaryDirectory() as folder:
        patient_dir = Path(folder)
        (patient_dir / "payload.json").write_text(json.dumps(PAYLOAD))
        with patch("icu_gold.runner._call",
                   side_effect=interrupted([(True, first_half), (False, None)])) as first_try:
            stopped = annotate(patient_dir, windows_per_request=2)
        with patch("icu_gold.runner._call",
                   side_effect=interrupted([(True, second_half)])) as resumed:
            finished = annotate(patient_dir, windows_per_request=2)
        with patch("icu_gold.runner._call",
                   side_effect=interrupted([(True, first_half), (True, second_half)])) as fresh:
            forced = annotate(patient_dir, windows_per_request=2, reuse=False)
    checks.append(("a rerun after an interrupted run re-sends only the unfinished chunk",
                   stopped["status"] == "invalid" and first_try.call_count == 2
                   and finished["status"] == "valid" and resumed.call_count == 1
                   and finished["transports"][0].get("reused_from_cache") is True
                   and not finished["transports"][1].get("reused_from_cache")))
    checks.append(("reuse=False (--fresh) re-sends every chunk",
                   forced["status"] == "valid" and fresh.call_count == 2))

    import numpy as np
    import pandas as pd
    from icu_gold.extract import draw_sample
    nan = np.nan
    pool = pd.DataFrame({       # stays 100-109 have a vent onset at 5 h, inside the span
        "icustay_id": list(range(100, 120)), "subject_id": [1, 1] + list(range(2, 20)),
        "vent_h": [5.0] * 10 + [nan] * 10, "vaso_h": nan, "sepsis_h": nan, "death_h": nan,
        "span_start_min": 0, "span_end_min": 1200})
    drawn = draw_sample(pool, 4, seed=7, exclude_subjects={2})
    again = draw_sample(pool, 4, seed=7, exclude_subjects={2})
    checks.append(("the sampled draw is seeded, stratified, one stay per patient, "
                   "and skips annotated patients",
                   drawn.icustay_id.tolist() == again.icustay_id.tolist()
                   and drawn.stratum.value_counts().to_dict() == {"E_onset": 2, "N_other": 2}
                   and drawn.subject_id.is_unique and 2 not in set(drawn.subject_id)
                   and 101 not in set(drawn.icustay_id)
                   and drawn[drawn.stratum == "E_onset"].vent_h.notna().all()
                   and drawn.groupby("stratum").inclusion_probability.first().round(3).to_dict()
                   == {"E_onset": 0.25, "N_other": 0.2}))

    from icu_gold.extract import in_span, longest_monitored_run
    ends = [30, 60, 90, 120, 150, 180, 210]
    minutes = [0, 30, 30, 10, 30, 30, 30]        # 10 of 30 at w00120: not monitored
    checks.append(("the labelled span is the longest monitored run; a gap is never bridged",
                   longest_monitored_run(ends, minutes, [True] * 7) == (120, 210)))
    checks.append(("a window of unknown coverage never counts as monitored; ties go early",
                   longest_monitored_run(ends, minutes, [True] * 6 + [False]) == (30, 90)))
    checks.append(("a stay with no monitored window has no span",
                   longest_monitored_run([30, 60], [0, 14], [True, True]) is None))
    stay = {"span_start_min": 120, "span_end_min": 210}
    checks.append(("only windows inside the span are requested",
                   [in_span({"start_min": e - 30, "end_min": e}, stay) for e in (120, 150, 210, 240)]
                   == [False, True, True, False]))
    flagged = copy.deepcopy(PAYLOAD)
    flagged["windows"][0]["in_monitored_span"] = True
    checks.append(("the monitored-span flag never reaches the prompt",
                   "in_monitored_span" not in format_prompt(flagged)))

    width = max(len(name) for name, _ in checks)
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}")
    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
