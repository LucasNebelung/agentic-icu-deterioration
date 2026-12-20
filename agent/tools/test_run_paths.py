"""
Exercise the full run path offline, on real MIMIC-III data, with a fake LLM.

Every path here is one a paid run can take. Each was previously untested, and
an untested path in a run that costs money and takes forty minutes is the
expensive kind of untested.

    python tools/test_run_paths.py

No API key is read and no request leaves the machine. The data is real: the
tools, the clock, the handoff packet and the status join all run for real
against the parquet mirror. Only the model is fake.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "runs"))

import pandas as pd  # noqa: E402

import llm_compat  # noqa: E402


def _stay_of(run_set, alias_prefix):
    """icustay_id of a patient of a local official set (oracle/runs/<set>/manifest.json), by its alias."""
    root = next(p for p in Path(__file__).resolve().parents if (p / "oracle").is_dir())
    man = json.loads((root / "oracle" / "runs" / run_set / "manifest.json").read_text())
    pts = man["patients"] if isinstance(man["patients"], list) else list(man["patients"].values())
    return next(int(p["icustay_id"]) for p in pts if p["alias"].split("_")[0] == alias_prefix)


FAILURES: list[str] = []


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def _msg(content=None, tool_calls=None):
    return types.SimpleNamespace(content=content, tool_calls=tool_calls)


def _call(name, arguments):
    return types.SimpleNamespace(
        function=types.SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def _wrap(message):
    usage = types.SimpleNamespace(prompt_tokens=100, completion_tokens=20,
                                  completion_tokens_details=None)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)],
                                 usage=usage, service_tier="flex",
                                 system_fingerprint="fp")


class Script:
    """Serves a scripted sequence, then repeats its fallback forever. Records every call's arguments.

    ``fallback`` gets the call's keyword arguments, so it can tell the forced close (tool_choice "required") and
    the planning call (no tools) from the agent's ordinary turns.
    """

    def __init__(self, steps, fallback):
        self.steps, self.fallback, self.n, self.calls = list(steps), fallback, 0, []

    def __call__(self, client, **kwargs):
        self.n += 1
        self.calls.append(kwargs)
        return _wrap(self.steps.pop(0) if self.steps else self.fallback(kwargs))


def install(script):
    llm_compat.create_completion = script
    import mimic_assistants
    mimic_assistants.create_completion = script
    import config
    config.make_client = lambda: object()


_DOMAIN = {"label": "stable", "rationale": "test"}
FINISH_ARGS = {
    "clinical_picture": "test", "most_informative_missing_data": "test",
    "status": {"domain_status": {d: dict(_DOMAIN) for d in
                                 ("hemodynamic", "respiratory", "renal_metabolic", "neurological")},
               "patient_status": {"label": "deteriorating", "rationale": "test"},
               "acute_problems_assessable": True, "acute_problems": [],
               "key_evidence": "test", "what_would_change_this": "test"},
}
#: A validation patient's window (official_v2_val p001, w00510), read with the status rule. The stay id is resolved
#: from the local manifest (not published).
STAY, CUTOFF = _stay_of("official_v2_val", "p001"), 510
FINISH = "Finish"


def finish_when_forced(kwargs):
    """The fake model's answer to the forced close; anything else gets a line of text."""
    if kwargs.get("tool_choice") == "required":
        return _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])
    return _msg(content="...")


async def scenario(name, steps, fallback, **run_kwargs):
    import run_mimic
    script = Script(steps, fallback)
    install(script)
    result = await run_mimic.run_case(STAY, CUTOFF, max_steps=run_kwargs.pop("max_steps", 6), **run_kwargs)
    return result, script


def verdict(result):
    return ((result.get("status") or {}).get("student") or {}).get("patient_status", {}).get("label")


async def main() -> None:
    import mimic_tool_execs
    from mimic_assistants import ICUPhysician
    print(f"full run path, real data, fake model (stay {STAY}, t={CUTOFF})\n")

    # 1. Normal completion, with a plan: the agent's calls run without thinking, the planning call with it.
    steps = [_msg(tool_calls=[_call("Plan", {"current_understanding": "test"})]),
             _msg(content="1. Read Background."),                       # the planning call's answer
             _msg(tool_calls=[_call("Background", {})]),
             _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("normal", steps, finish_when_forced)
    meta = r["metadata"]
    expect("a normal run closes", meta["finished_by_agent"] and meta["forced_finish"] is None)
    expect("the verdict is captured", verdict(r) == "deteriorating", str(verdict(r)))
    expect("the answer is flagged as answered", meta["answered"] and meta["finish_logged"])
    expect("the window is joined", (r.get("status") or {}).get("window_id") == f"w{CUTOFF:05d}")
    expect("no boundary violation", not r["boundary"]["violations"])
    expect("tools_offered holds Plan and Finish", {"Plan", "Finish"} <= set(meta["tools_offered"]),
           str(meta["tools_offered"]))
    expect("planner_tools leaves Plan out", "Plan" not in meta["planner_tools"])
    planning = [c for c in s.calls if c.get("label") == "planning"]
    agent = [c for c in s.calls if c.get("label") != "planning"]
    expect("the planning call thinks", planning and all(c.get("thinking") is True for c in planning))
    expect("the agent's calls do not think", agent and all(c.get("thinking") is False for c in agent))
    expect("no leftover output blocks", not {"series", "ground_truth", "outcome_labels", "benchmark"} & set(r))

    # 2. The agent never calls a tool and only talks: ten replies, the wrap-up prompt, then the forced close.
    r, s = await scenario("never finishes", [], lambda kw: (finish_when_forced(kw) if kw.get("tool_choice") ==
                                                              "required" else _msg(content="I am still thinking.")),
                          max_steps=4)
    meta = r["metadata"]
    expect("a run that only talks is force-closed at the step limit", meta["forced_finish"] == "step_limit",
           str(meta["forced_finish"]))
    expect("it is not counted as finished by the agent", meta["finished_by_agent"] is False)
    expect("the forced close still records an answer", meta["answered"], str(verdict(r)))
    expect("it does not loop unboundedly", s.n < 20, f"{s.n} model calls")
    expect("the wrap-up prompt was given once",
           sum(1 for m in r["conversation"]["icu_physician"] if m.get("role") == "system") == 2)

    # 3. The agent calls tools without end: the tool-call limit closes it.
    r, s = await scenario("tool spam", [], lambda kw: (finish_when_forced(kw) if kw.get("tool_choice") ==
                                                         "required" else _msg(tool_calls=[_call("Labs", {})])),
                          max_tool_calls=12)
    meta = r["metadata"]
    expect("tool spam is force-closed at the tool-call limit", meta["forced_finish"] == "tool_call_limit",
           str(meta["forced_finish"]))
    expect("it stops at the limit", meta["tool_calls"] == 13, f"{meta['tool_calls']} tool calls (12 + Finish)")
    expect("the forced close records an answer", meta["answered"] and not meta["finished_by_agent"])

    # 4. The forced call fails to produce a Finish: the run ends without an answer, flagged for the retry.
    r, s = await scenario("forced close fails", [], lambda kw: _msg(tool_calls=[_call("Labs", {})])
                          if kw.get("tool_choice") != "required" else _msg(content="no tool call"),
                          max_tool_calls=5)
    meta = r["metadata"]
    expect("a failed forced close ends the run", meta["forced_finish"] == "tool_call_limit" and s.n < 10,
           f"{s.n} calls")
    expect("it is flagged as unanswered", meta["answered"] is False and meta["finish_logged"] is False)
    expect("a forced call without a tool call is asked again, three calls in all", s.n == 5 + 3, f"{s.n} calls")

    # 4b. The server lets another tool through on the forced call (MedGemma 2 on vLLM 0.34.0, 2026-12-07): it does
    #     not run, the agent is told that only Finish is left, and the next forced call closes the run.
    forced = iter([_msg(tool_calls=[_call("Vitals", {})]), _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])])
    r, s = await scenario("forced call answered with a reading tool", [],
                          lambda kw: next(forced) if kw.get("tool_choice") == "required"
                          else _msg(tool_calls=[_call("Labs", {})]), max_tool_calls=3)
    meta = r["metadata"]
    expect("a reading tool on the forced call is refused", meta["forced_close_refused"] == ["Vitals"],
           str(meta["forced_close_refused"]))
    expect("it does not run", not any(e["tool"] == "Vitals" for e in r["tool_log"]),
           str([e["tool"] for e in r["tool_log"]]))
    refusals = [m for m in r["conversation"]["icu_physician"] if m.get("role") == "tool" and m.get("name") == "Vitals"]
    expect("the agent is told that only Finish is left",
           len(refusals) == 1 and refusals[0]["content"] == ICUPhysician.FINISH_ONLY_NOTE.format(name="Vitals"))
    expect("the next forced call records the answer",
           meta["answered"] and meta["forced_finish"] == "tool_call_limit" and not meta["finished_by_agent"])

    # 4c. The forced call never names Finish: three forced calls, nothing run after the limit, no answer.
    r, s = await scenario("forced call never names Finish", [],
                          lambda kw: _msg(tool_calls=[_call("Vitals", {})]) if kw.get("tool_choice") == "required"
                          else _msg(tool_calls=[_call("Labs", {})]), max_tool_calls=3)
    meta = r["metadata"]
    expect("three forced calls, then the run ends unanswered",
           s.n == 3 + 3 and meta["answered"] is False and meta["forced_close_refused"] == ["Vitals"] * 3,
           f"{s.n} calls, refused {meta['forced_close_refused']}")
    expect("no reading tool runs after the limit", [e["tool"] for e in r["tool_log"]] == ["Labs"] * 3,
           str([e["tool"] for e in r["tool_log"]]))

    # 5. Tool errors and unknown tools are handed back, not raised; arm A cannot reach the deterioration model.
    def broken(ctx, **kwargs):
        raise RuntimeError("boom")
    original = mimic_tool_execs.TOOL_EXECUTORS["Labs"]
    async def broken_labs(ctx, **kwargs):
        broken(ctx)
    mimic_tool_execs.TOOL_EXECUTORS["Labs"] = broken_labs
    try:
        steps = [_msg(tool_calls=[_call("Labs", {})]),
                 _msg(tool_calls=[_call("NoSuchTool", {})]),
                 _msg(tool_calls=[_call("DeteriorationModel", {})]),
                 _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
        r, s = await scenario("bad tool calls", steps, finish_when_forced, arm="A")
    finally:
        mimic_tool_execs.TOOL_EXECUTORS["Labs"] = original
    expect("bad tool calls do not kill the run", r["metadata"]["finished_by_agent"])
    errs = [m for m in r["conversation"]["icu_physician"]
            if m.get("role") == "tool"
            and str(m.get("content", "")).startswith(("Runtime error", "Invalid arguments", "No tool named"))]
    expect("the errors are handed back to the agent, not raised", len(errs) == 3, f"{len(errs)} error results")
    expect("arm A cannot call the deterioration model",
           any(str(m.get("content", "")).startswith("No tool named DeteriorationModel") for m in errs))

    # 5b. Arm B (status-v22, 2026-12-08): the model's reading shown with the handoff, arm A's tools.
    steps = [_msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("arm B, model shown", list(steps), finish_when_forced, arm="B")
    ra, _ = await scenario("arm A", list(steps), finish_when_forced, arm="A")
    meta = r["metadata"]
    opening = next(m["content"] for m in r["conversation"]["icu_physician"] if m.get("role") == "user")
    shown = [e for e in r["tool_log"] if e["tool"] == "DeteriorationModel"]
    expect("arm B offers arm A's tools, not the model", "DeteriorationModel" not in meta["tools_offered"]
           and meta["tools_offered"] == ra["metadata"]["tools_offered"]
           and meta["deterioration_model_given"] == "shown with the handoff", str(meta["tools_offered"]))
    expect("eight reading tools, Plan and Finish in both arms",
           len(meta["tools_offered"]) == 10 and not {"Notes", "NursingAssessment", "RespiratorySupport",
                                                     "UrineChemistry", "Microbiology"} & set(meta["tools_offered"]),
           str(meta["tools_offered"]))
    expect("the reading stands in the opening, after the handoff and before the task",
           "Decision support: the deterioration model's reading of this half hour." in opening
           and opening.index("Decision support") < opening.index("You are taking over"))
    expect("it is the tool's text, logged once", len(shown) == 1 and shown[0]["output"] in opening,
           f"{len(shown)} log entries")
    expect("the model is read once, at the edge of the half hour", not r["boundary"]["violations"]
           and sum(a.get("tool") == "DeteriorationModel" for a in r["boundary"]["accesses"]) == 1)
    expect("the planning call still sees it (the conversation holds the opening)",
           "Decision support" in __import__("mimic_assistants").format_conversation(
               r["conversation"]["icu_physician"]))
    expect("arm A's opening carries no reading", "Decision support" not in str(ra["conversation"]["icu_physician"][1])
           and ra["metadata"]["deterioration_model_given"] is None
           and not any(e["tool"] == "DeteriorationModel" for e in ra["tool_log"]))

    # 5c. (2026-12-08) NursingAssessmentAndNotes: the notes first, newest first, then the nurses' examination.
    #     Nothing of the record is printed here.
    import mimic_fetch, mimic_clock, status_assessment
    from mimic_source import MimicSource
    stay = MimicSource().load_stay(STAY)
    clock = mimic_clock.tasked_clock(STAY, stay.intime, CUTOFF, mode=status_assessment.STATUS_MODE,
                                     grace=status_assessment.STATUS_GRACE)
    out = await mimic_tool_execs.TOOL_EXECUTORS["NursingAssessmentAndNotes"](mimic_tool_execs.ToolContext(stay, clock))
    expect("NursingAssessmentAndNotes opens with the notes, the examination after them",
           out.startswith("**Clinical notes**") and out.index("**Clinical notes**") < out.index("**Bedside assessment**"))
    notes = mimic_fetch.fetch_free_text(stay, clock, None, None).get("notes") or []
    offsets = [n["offset"] for n in notes if not n.get("prior_admission")]
    expect("its notes are newest first", offsets == sorted(offsets, reverse=True), f"{len(offsets)} notes")

    # 5d. (2026-12-11) The post hoc ablation's arms R (the reading without the explanation) and E (the explanation
    #     only), PLAN_ABLATION.md 2.3: arm A's tools, the reading with the handoff cut to the arm's blocks. Every path a
    #     run can take to a model call is exercised - the opening, the planning call, a refused DeteriorationModel
    #     call, a refused Finish, the wrap-up and the forced close - and no message of any request carries what the
    #     arm is not shown. The record keeps the model's whole result.
    import run_mimic
    leak = {"E": ("probabilit", "Its call", "calls for the half hours", "How far to trust", "AUROC",
                  "average precision", "calibrated"),
            "R": ("What moved it most", "SHAP", "Largest part")}
    signal_line = re.compile(r"^- .+ [+-]\d+\.\d\d, towards ", re.M)
    b_opening, b_meta = opening, meta
    partial_finish = json.loads(json.dumps(FINISH_ARGS))
    partial_finish["status"]["acute_problems"] = [{"problem_key": "test", "rationale": "test"}]
    expect("arm B's opening holds every string the ablation arms must not (the leak check is not empty)",
           all(w in b_opening for w in leak["E"] + leak["R"]) and len(signal_line.findall(b_opening)) == 4)
    b_result = shown[0]["data"]
    for arm in ("R", "E"):
        steps = [_msg(tool_calls=[_call("Plan", {"current_understanding": "test"})]),
                 _msg(content="1. Read Background."),                       # the planning call's answer
                 _msg(tool_calls=[_call("DeteriorationModel", {})]),
                 _msg(tool_calls=[_call("Background", {})]),
                 _msg(tool_calls=[_call(FINISH, partial_finish)]),
                 _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
        r, s = await scenario(f"arm {arm}", steps, finish_when_forced, arm=arm)
        rt, st = await scenario(f"arm {arm}, forced close", [], lambda kw: (
            finish_when_forced(kw) if kw.get("tool_choice") == "required" else _msg(content="I am still thinking.")),
            arm=arm, max_steps=2)
        meta = r["metadata"]
        opening_arm = next(m["content"] for m in r["conversation"]["icu_physician"] if m.get("role") == "user")
        requests = s.calls + st.calls
        planning = [c for c in requests if c.get("label") == "planning"]
        sent = [json.dumps(c.get("messages"), ensure_ascii=False) + json.dumps(c.get("tools")) for c in requests]
        expect(f"arm {arm}: the run went through planning, a refused model call, a refused Finish and the forced "
               "close", planning and meta["finished_by_agent"] and len(meta["finish_rejected"]) == 1
               and rt["metadata"]["forced_finish"] == "step_limit" and rt["metadata"]["answered"]
               and any(str(m.get("content", "")).startswith("No tool named DeteriorationModel")
                       for m in r["conversation"]["icu_physician"] if m.get("role") == "tool"),
               f"{len(planning)} planning calls, forced {rt['metadata']['forced_finish']}")
        hits = sorted({w for text in sent for w in leak[arm] if w in text})
        expect(f"arm {arm}: no message of any of its {len(requests)} requests carries what it is not shown",
               not hits, str(hits))
        expect(f"arm {arm}: the planning call sees the arm's reading", all(
            "Decision support" in c["messages"][0]["content"] for c in planning))
        expect(f"arm {arm}: arm A's tools, the reading with the handoff, its blocks recorded",
               meta["tools_offered"] == ra["metadata"]["tools_offered"]
               and meta["deterioration_model_given"] == "shown with the handoff"
               and meta["reading_parts"] == list(run_mimic.READING_PARTS[arm]), str(meta.get("reading_parts")))
        expect(f"arm {arm}: the announcing sentence is the arm's own, once",
               opening_arm.count(run_mimic.READINGS[arm][1]) == 1
               and run_mimic.ANNOUNCE_ALL not in opening_arm)
        expect(f"arm {arm}: {'four signal lines' if arm == 'E' else 'no signal line'}",
               len(signal_line.findall(opening_arm)) == (4 if arm == "E" else 0))
        logged = [e for e in r["tool_log"] if e["tool"] == "DeteriorationModel"]
        expect(f"arm {arm}: the record keeps the model's whole result, shown with the handoff",
               len(logged) == 1 and logged[0]["data"] == b_result and logged[0]["data"]["shown"] == "with the handoff"
               and logged[0]["data"].get("call") and set(logged[0]["data"]["p"]) == {"det", "stable", "imp"}
               and len(logged[0]["data"]["signals"]) == 4 and logged[0]["output"] in opening_arm,
               str(sorted(logged[0]["data"]) if logged else None))
    expect("arm B's record names all three blocks", b_meta.get("reading_parts") == ["reading", "explanation", "trust"],
           str(b_meta.get("reading_parts")))

    # 5e. (2026-12-18) The post hoc call-rule rerun's arm S: arm B's reading with the call-rule
    #     sentence decided on 2026-12-07 after the call line, which no official reading carried (PLAN_ABLATION.md
    #     11.6). The sentence is written out here from the decision, not taken from call_rule_text. The same run path
    #     as R and E; every request carries the sentence once, arm B carries none, the record keeps the result as run.
    import mimic_vitals_model
    sentence = (" The call is the class it scores highest before calibration: it was trained with the deteriorating "
                "half hours weighted about twice as high as the others, so it may call deteriorating where the "
                "probabilities above make another class more likely.")
    call_line = f"Its call for this half hour: **{b_result['call']}**."
    expect("arm B carries no call-rule sentence (the official text, as run), and one call line",
           sentence.strip() not in b_opening and b_opening.count(call_line) == 1
           and sentence.strip() not in shown[0]["output"])
    rb, sb = await scenario("arm B, first request", [_msg(tool_calls=[_call(FINISH, FINISH_ARGS)])],
                            finish_when_forced, arm="B")
    steps = [_msg(tool_calls=[_call("Plan", {"current_understanding": "test"})]),
             _msg(content="1. Read Background."),                       # the planning call's answer
             _msg(tool_calls=[_call("DeteriorationModel", {})]),
             _msg(tool_calls=[_call("Background", {})]),
             _msg(tool_calls=[_call(FINISH, partial_finish)]),
             _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("arm S", steps, finish_when_forced, arm="S")
    rt, st = await scenario("arm S, forced close", [], lambda kw: (
        finish_when_forced(kw) if kw.get("tool_choice") == "required" else _msg(content="I am still thinking.")),
        arm="S", max_steps=2)
    meta = r["metadata"]
    opening_s = next(m["content"] for m in r["conversation"]["icu_physician"] if m.get("role") == "user")
    requests = s.calls + st.calls
    planning = [c for c in requests if c.get("label") == "planning"]
    expect("arm S: the run went through planning, a refused model call, a refused Finish and the forced close",
           planning and meta["finished_by_agent"] and len(meta["finish_rejected"]) == 1
           and rt["metadata"]["forced_finish"] == "step_limit" and rt["metadata"]["answered"]
           and any(str(m.get("content", "")).startswith("No tool named DeteriorationModel")
                   for m in r["conversation"]["icu_physician"] if m.get("role") == "tool"),
           f"{len(planning)} planning calls, forced {rt['metadata']['forced_finish']}")
    expect("arm S: its opening is arm B's with the sentence after the call line, nothing else changed",
           opening_s == b_opening.replace(call_line, call_line + sentence, 1) and opening_s != b_opening)
    counts = [json.dumps(c.get("messages"), ensure_ascii=False).count(sentence.strip()) for c in requests]
    expect(f"arm S: each of its {len(requests)} requests carries the sentence once, the planning call included",
           counts and all(k == 1 for k in counts) and all("Decision support" in c["messages"][0]["content"]
                                                          for c in planning), str(counts))
    first_s, first_b = s.calls[0], sb.calls[0]
    expect("arm S: its first request is arm B's but for the sentence: system prompt, tool schemas, settings",
           first_s["messages"][0] == first_b["messages"][0]
           and json.dumps(first_s.get("tools"), sort_keys=True) == json.dumps(first_b.get("tools"), sort_keys=True)
           and {k: v for k, v in first_s.items() if k not in ("messages",)}
           == {k: v for k, v in first_b.items() if k not in ("messages",)}
           and first_s["messages"][1]["content"] == first_b["messages"][1]["content"].replace(
               call_line, call_line + sentence, 1),
           str(sorted(k for k in first_s if first_s.get(k) != first_b.get(k))))
    expect("arm S: arm A's tools, the reading with the handoff, its blocks recorded",
           meta["tools_offered"] == ra["metadata"]["tools_offered"]
           and meta["deterioration_model_given"] == "shown with the handoff"
           and meta["reading_parts"] == ["reading", "explanation", "trust", "call_rule"]
           and meta["reading_parts"] == list(run_mimic.READING_PARTS["S"]), str(meta.get("reading_parts")))
    expect("arm S: arm B's announcing sentence, once; four signal lines",
           opening_s.count(run_mimic.ANNOUNCE_ALL) == 1 and len(signal_line.findall(opening_s)) == 4)
    logged = [e for e in r["tool_log"] if e["tool"] == "DeteriorationModel"]
    expect("arm S: the record keeps the model's whole result as run (no call rule added to it), its reading with the "
           "sentence", len(logged) == 1 and logged[0]["data"] == b_result and "call_rule" not in logged[0]["data"]["model"]
           and logged[0]["data"]["shown"] == "with the handoff"
           and logged[0]["output"] == shown[0]["output"].replace(call_line, call_line + sentence, 1),
           str(len(logged)))
    # 5f. (2026-12-19) Arm Q: arm R with the same sentence, for the ablation beside arm S. Every request of Q is arm R's
    #     with the sentence after the call line, and nothing else differs.
    runs = {}
    for arm in ("R", "Q"):
        runs[arm] = await scenario(f"arm {arm}, as arm S", [
            _msg(tool_calls=[_call("Plan", {"current_understanding": "test"})]), _msg(content="1. Read Background."),
            _msg(tool_calls=[_call("Background", {})]), _msg(tool_calls=[_call(FINISH, partial_finish)]),
            _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])], finish_when_forced, arm=arm)
    (rr, sr), (rq, sq) = runs["R"], runs["Q"]
    plain = lambda c: json.dumps({k: v for k, v in c.items()}, sort_keys=True, ensure_ascii=False, default=repr)
    counts = [plain(c).count(sentence.strip()) for c in sq.calls]
    expect(f"arm Q: each of its {len(sq.calls)} requests carries the sentence once, arm R's none; a planning call among them",
           counts and all(k == 1 for k in counts) and not any(sentence.strip() in plain(c) for c in sr.calls)
           and any(c.get("label") == "planning" for c in sq.calls), str(counts))
    expect("arm Q: every request is arm R's once the sentence is taken out (messages, tools, settings)",
           len(sq.calls) == len(sr.calls)
           and all(plain(q).replace(sentence, "") == plain(c) for q, c in zip(sq.calls, sr.calls)))
    logged = [e for e in rq["tool_log"] if e["tool"] == "DeteriorationModel"]
    expect("arm Q: its blocks recorded, no signal line, the model's whole result in the record as run",
           rq["metadata"]["reading_parts"] == ["reading", "trust", "call_rule"] == list(run_mimic.READING_PARTS["Q"])
           and rq["metadata"]["arm"] == "Q" and len(logged) == 1 and logged[0]["data"] == b_result
           and not signal_line.findall(next(m["content"] for m in rq["conversation"]["icu_physician"]
                                            if m.get("role") == "user")), str(rq["metadata"].get("reading_parts")))
    try:
        mimic_vitals_model.render(b_result, CUTOFF, ("reading", "nonsense"))
        refused = False
    except ValueError:
        refused = True
    expect("render refuses a part it does not know; its default is the official text",
           refused and mimic_vitals_model.render(b_result, CUTOFF) == shown[0]["output"])
    unknown = Script([], finish_when_forced)
    install(unknown)
    try:
        await run_mimic.run_case(STAY, CUTOFF, arm="X")
        refused = False
    except ValueError:
        refused = True
    expect("an unknown arm is refused before any model call", refused and unknown.n == 0)

    # 6. Malformed JSON in the tool arguments.
    bad = types.SimpleNamespace(function=types.SimpleNamespace(name="Vitals", arguments="{not json"))
    steps = [_msg(tool_calls=[bad]), _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("malformed json", steps, finish_when_forced)
    expect("malformed tool arguments do not kill the run", r["metadata"]["finished_by_agent"])

    # 7. A planning call that returns no text (cut off while thinking) hands the agent a plain line.
    steps = [_msg(tool_calls=[_call("Plan", {"current_understanding": "test"})]),
             _msg(content=None),
             _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("empty plan", steps, finish_when_forced)
    plans = [m for m in r["conversation"]["icu_physician"] if m.get("role") == "tool" and m.get("name") == "Plan"]
    expect("an empty plan is named as such", plans and plans[0]["content"] == ICUPhysician.EMPTY_PLAN,
           repr(plans[0]["content"] if plans else None))

    # 8. Finish is checked against its schema, as the console checks its form (2026-12-07): an incomplete answer
    #    (MedGemma 2's problems without name, domain and state) is not recorded, the agent is told which fields to
    #    fix, and the next valid Finish closes the run. The schemas sent carry no $ref (MedGemma 2's template
    #    drops $defs).
    partial = json.loads(json.dumps(FINISH_ARGS))
    partial["status"]["acute_problems"] = [{"problem_key": "test", "rationale": "test"}]
    steps = [_msg(tool_calls=[_call(FINISH, partial)]), _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("incomplete Finish", steps, finish_when_forced)
    meta = r["metadata"]
    rejections = [m for m in r["conversation"]["icu_physician"] if m.get("role") == "tool"
                  and m.get("name") == FINISH and str(m.get("content", "")).startswith("Finish was not accepted")]
    expect("an incomplete Finish is not recorded", len(rejections) == 1
           and sum(e["tool"].startswith("Finish") for e in r["tool_log"]) == 1, f"{len(rejections)} rejections")
    expect("the agent is told which fields to fix",
           bool(rejections) and "- status.acute_problems[0].problem_name: missing" in rejections[0]["content"],
           rejections[0]["content"][:300] if rejections else "")
    expect("the next valid Finish closes the run", meta["finished_by_agent"] and meta["answered"]
           and len(meta["finish_rejected"]) == 1, str(meta["finish_rejected"]))
    sent = json.dumps(s.calls[0]["tools"])
    expect("the schemas sent carry no $ref or $defs, and a problem's fields are in them",
           "$ref" not in sent and "$defs" not in sent and "problem_name" in sent)
    expect("Finish has no top-level uncertainty (merged into what_would_change_this, 2026-12-08)",
           '"uncertainty"' not in sent and "what remains unresolved" in sent)
    no_status = {k: v for k, v in FINISH_ARGS.items() if k != "status"}
    forced = iter([_msg(tool_calls=[_call(FINISH, no_status)]), _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])])
    r, s = await scenario("forced Finish without its status", [],
                          lambda kw: next(forced) if kw.get("tool_choice") == "required"
                          else _msg(tool_calls=[_call("Labs", {})]), max_tool_calls=3)
    meta = r["metadata"]
    expect("a forced Finish without its status is asked again, and the next one records the answer",
           meta["answered"] and meta["forced_finish"] == "tool_call_limit"
           and meta["finish_rejected"] == [["status (at the top level): missing"]], str(meta["finish_rejected"]))

    # 8b. (2026-12-08) A field written at the wrong place is named where it was written and where it belongs
    #     (MedGemma 2's loop of 2026-12-07 had uncertainty inside status and what_would_change_this beside it;
    #     uncertainty is gone since, the same shape with the other top-level sentence).
    swapped = json.loads(json.dumps(FINISH_ARGS))
    swapped["status"]["most_informative_missing_data"] = swapped.pop("most_informative_missing_data")
    swapped["what_would_change_this"] = swapped["status"].pop("what_would_change_this")
    steps = [_msg(tool_calls=[_call(FINISH, swapped)]), _msg(tool_calls=[_call(FINISH, FINISH_ARGS)])]
    r, s = await scenario("fields at the wrong level", steps, finish_when_forced)
    meta = r["metadata"]
    text = next((m["content"] for m in r["conversation"]["icu_physician"] if m.get("role") == "tool"
                 and str(m.get("content", "")).startswith("Finish was not accepted")), "")
    expect("a field at the wrong level is named where it was written and where it belongs",
           "- most_informative_missing_data (at the top level): missing - you wrote it at "
           "status.most_informative_missing_data; it belongs at most_informative_missing_data" in text and "- status.what_would_change_this: missing - you wrote it at what_would_change_this; it belongs "
           "at status.what_would_change_this" in text and "not a field there" not in text, text[:400])
    expect("the corrected Finish closes the run", meta["answered"] and len(meta["finish_rejected"]) == 1
           and meta["finish_recorded_with_faults"] is None)

    # 8c. Three refusals at most: the fourth faulty Finish is recorded as written, its faults in the metadata, so
    #     the check never costs a run that the code before it would have answered.
    steps = [_msg(tool_calls=[_call(FINISH, partial)]) for _ in range(4)]
    r, s = await scenario("four faulty Finish calls", steps, finish_when_forced)
    meta = r["metadata"]
    expect("three refusals, then the answer is recorded as written",
           len(meta["finish_rejected"]) == 3 and meta["answered"] and meta["finished_by_agent"]
           and "status.acute_problems[0].problem_name: missing" in (meta["finish_recorded_with_faults"] or []),
           f"{len(meta['finish_rejected'])} refusals, recorded with {meta['finish_recorded_with_faults']}")
    expect("its 1A answer is kept", verdict(r) == "deteriorating", str(verdict(r)))

    # 8d. In the forced close the last forced call is recorded as written.
    r, s = await scenario("forced close, every Finish faulty", [],
                          lambda kw: _msg(tool_calls=[_call(FINISH, partial)]) if kw.get("tool_choice") == "required"
                          else _msg(tool_calls=[_call("Labs", {})]), max_tool_calls=3)
    meta = r["metadata"]
    expect("the last forced Finish is recorded as written",
           len(meta["finish_rejected"]) == 2 and meta["answered"] and bool(meta["finish_recorded_with_faults"]),
           f"{len(meta['finish_rejected'])} refusals, answered {meta['answered']}")

    # 8e. A complete Finish with a stray field is recorded; the stray field is noted, not a fault.
    stray = json.loads(json.dumps(FINISH_ARGS))
    stray["status"]["note"] = "test"
    r, s = await scenario("complete Finish with a stray field", [_msg(tool_calls=[_call(FINISH, stray)])],
                          finish_when_forced)
    meta = r["metadata"]
    expect("a stray field alone is no fault, and it is noted", meta["answered"] and not meta["finish_rejected"]
           and meta["finish_extra_fields"] == ["status.note"], str(meta["finish_extra_fields"]))

    print(f"\n{'ALL PASS' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    asyncio.run(main())
