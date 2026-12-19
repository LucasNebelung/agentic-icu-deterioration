"""
Payload check for the call-rule rerun (2026-12-18): what arms A and S send
to the server, offline, against arm B and against the official runs' traces.

    MIRA_MIMIC_VLLM_PLANNING_EFFORT=xhigh .venv-wfdb/bin/python tools/callrule_payload_check.py qwen4
    .venv-wfdb/bin/python tools/callrule_payload_check.py medgemma2

The real run path and the real llm_compat.create_completion run with a fake OpenAI client. The client records the
keyword arguments of every chat.completions.create call, i.e. the request as the SDK would send it (model, messages,
tools, tool_choice, sampling, max_tokens, seed, extra_body with chat_template_kwargs), and answers like a model that
calls Plan, then gives the planning call its text, then calls Finish. On the eight probe windows of the smoke
(validation patients, the windows of smoke_v22_P), arms A, B and S:

1. S against B, request by request: the same number of requests; every field but the messages the same; the
   messages the same once the call-rule sentence is taken out; the sentence once in every request of S (the planning
   call included), in no request of A or B.
2. Against the official smoke runs' traces of the same windows (src/raw/traces_smoke_v22_P): the first request of A
   equals the official arm-A one, of B the official arm-B one, of S the official arm-B one but for the sentence
   (system prompt, opening, tool names and every setting the trace records); the planning call's settings equal those
   of the official planning calls (Qwen4 with reasoning_effort xhigh, MedGemma 2 with none).

The sentence is written out here from the decision of 2026-12-07 (PLAN_ABLATION.md 11.6), not taken from the code.
No network, no LLM. Prints counts and field names, no record text. Exit 1 on any failure.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import types
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
PROFILES = {"qwen4": ("Qwen/Qwen4-35B-A3B-FP8", "xhigh"), "medgemma2": ("google/medgemma-2-26B-A4B-it", None)}
PROBES = "p058:5790,p074:4710,p037:5670,p044:630,p089:1710,p079:870,p061:30,p097:150"   # the smoke's eight windows
SENTENCE = (" The call is the class it scores highest before calibration: it was trained with the deteriorating half "
            "hours weighted about twice as high as the others, so it may call deteriorating where the probabilities "
            "above make another class more likely.")
FINISH_ARGS = {
    "clinical_picture": "check", "most_informative_missing_data": "check",
    "status": {"domain_status": {d: {"label": "stable", "rationale": "check"} for d in
                                 ("hemodynamic", "respiratory", "renal_metabolic", "neurological")},
               "patient_status": {"label": "stable", "rationale": "check"},
               "acute_problems_assessable": True, "acute_problems": [],
               "key_evidence": "check", "what_would_change_this": "check"},
}
#: The settings a trace's request event records, and where they stand in the SDK call.
TRACE_FIELDS = {"model": lambda kw: kw.get("model"),
                "temperature_sent": lambda kw: kw.get("temperature"),
                "top_p_sent": lambda kw: kw.get("top_p"),
                "presence_penalty_sent": lambda kw: kw.get("presence_penalty"),
                "max_tokens_sent": lambda kw: kw.get("max_tokens"),
                "seed": lambda kw: kw.get("seed"),
                "top_k_sent": lambda kw: (kw.get("extra_body") or {}).get("top_k"),
                "min_p_sent": lambda kw: (kw.get("extra_body") or {}).get("min_p"),
                "repetition_penalty_sent": lambda kw: (kw.get("extra_body") or {}).get("repetition_penalty"),
                "chat_template_kwargs_sent": lambda kw: (kw.get("extra_body") or {}).get("chat_template_kwargs"),
                "tool_names": lambda kw: [t["function"]["name"] for t in kw.get("tools") or []]}

P = sys.argv[1] if len(sys.argv) == 2 else None
if P not in PROFILES:
    sys.exit(f"usage: {Path(__file__).name} qwen4|medgemma2")
MODEL, EFFORT = PROFILES[P]
if (os.environ.get("MIRA_MIMIC_VLLM_PLANNING_EFFORT") or None) != EFFORT:
    sys.exit(f"{P}: MIRA_MIMIC_VLLM_PLANNING_EFFORT must be {EFFORT!r} as in its official runs, "
             f"is {os.environ.get('MIRA_MIMIC_VLLM_PLANNING_EFFORT')!r}")
os.environ.update({"MIRA_MIMIC_PROVIDER": "vllm", "VLLM_MODEL": MODEL, "VLLM_API_KEY": "offline-check"})
os.environ.pop("MIRA_TRACE_FILE", None)
sys.path.insert(0, str(PORT / "src"))
sys.path.insert(0, str(PORT / "src" / "runs"))

import config  # noqa: E402

CALLS: list = []


class _Completions:
    def create(self, **kwargs):
        CALLS.append(copy.deepcopy(kwargs))
        if not kwargs.get("tools"):                                   # the planning call
            message = types.SimpleNamespace(content="1. Read Background.", tool_calls=None)
        else:
            agent_calls = sum(1 for c in CALLS if c.get("tools"))
            name, args = (("Plan", {"current_understanding": "check"}) if agent_calls == 1 else ("Finish", FINISH_ARGS))
            call = types.SimpleNamespace(function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))
            message = types.SimpleNamespace(content=None, tool_calls=[call])
        usage = types.SimpleNamespace(prompt_tokens=1, completion_tokens=1, completion_tokens_details=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")],
                                     usage=usage, service_tier=None, system_fingerprint=None)


class FakeClient:
    def __init__(self):
        self.chat = types.SimpleNamespace(completions=_Completions())

    def with_options(self, **_):
        return self


config.make_client = lambda: FakeClient()

import llm_compat  # noqa: E402
import run_mimic  # noqa: E402

FAILED: list = []


def expect(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def dump(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def official_requests(stay: int, cutoff: int, arm: str) -> list:
    path = (PORT / f"src/raw/traces_smoke_v22_{P}" /
            f"case_{stay}_realistic_t{cutoff}_status_none{'' if arm == 'A' else '_armB'}.jsonl")
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("event") == "request"]


def main() -> None:
    assert llm_compat.VLLM_PLANNING_EFFORT == EFFORT, llm_compat.VLLM_PLANNING_EFFORT
    manifest = json.loads((PORT.parent / "oracle/runs/official_v2_val/manifest.json").read_text())
    stay_of = {p["alias"].split("_")[0]: int(p["icustay_id"]) for p in manifest["patients"]}
    windows = [(stay_of[a], int(c)) for a, c in (item.split(":") for item in PROBES.split(","))]
    print(f"payload check, {P} ({MODEL}, planning effort {EFFORT}), {len(windows)} probe windows x arms A, B, S\n")

    sent = {}
    for stay, cutoff in windows:
        for arm in ("A", "B", "S"):
            CALLS.clear()
            record = asyncio.run(run_mimic.run_case(stay, cutoff, arm=arm))
            assert record["metadata"]["finished_by_agent"], (stay, cutoff, arm)
            sent[(stay, cutoff, arm)] = list(CALLS)

    print("1. S against B, request by request (the fake model answers both alike)")
    same_n = same_fields = same_messages = once_s = none_ab = 0
    differing = set()
    for stay, cutoff in windows:
        b, s, a = (sent[(stay, cutoff, arm)] for arm in ("B", "S", "A"))
        same_n += len(b) == len(s)
        fields = [k for kw_b, kw_s in zip(b, s) for k in set(kw_b) | set(kw_s)
                  if k != "messages" and dump(kw_b.get(k)) != dump(kw_s.get(k))]
        differing |= set(fields)
        same_fields += not fields and len(b) == len(s)
        same_messages += all(dump(kw_s["messages"]).replace(SENTENCE, "") == dump(kw_b["messages"])
                             for kw_b, kw_s in zip(b, s)) and len(b) == len(s)
        once_s += all(dump(kw["messages"]).count(SENTENCE.strip()) == 1 for kw in s)
        none_ab += not any(SENTENCE.strip() in dump(kw["messages"]) for kw in a + b)
    n = len(windows)
    calls_per_run = sorted({len(sent[(st, c, "S")]) for st, c in windows})
    expect(f"the same number of requests in S and B ({calls_per_run} per run: agent, planning, agent)", same_n == n)
    expect("every field but the messages the same in S and B (model, tools, tool_choice, sampling, max_tokens, seed, "
           "extra_body)", same_fields == n, str(sorted(differing)))
    expect("the messages of S equal those of B once the call-rule sentence is taken out", same_messages == n,
           f"{same_messages} of {n} windows")
    expect("the sentence stands once in every request of S, the planning call included", once_s == n,
           f"{once_s} of {n} windows")
    expect("no request of A or B carries it", none_ab == n, f"{none_ab} of {n} windows")
    planning = [kw for st, c in windows for kw in sent[(st, c, "S")] if not kw.get("tools")]
    want_ctk = {"enable_thinking": True, **({"reasoning_effort": EFFORT} if EFFORT else {})}
    expect(f"the planning call of S thinks with the effort of the official runs ({want_ctk})",
           planning and all((kw.get("extra_body") or {}).get("chat_template_kwargs") == want_ctk for kw in planning))

    print("\n2. Against the official smoke runs' traces (smoke_v22_%s, the same windows)" % P)
    first_ok = {"A": 0, "B": 0, "S": 0}
    bad_fields = {"A": set(), "B": set(), "S": set()}
    official_planning = []
    for stay, cutoff in windows:
        for arm in ("A", "B", "S"):
            official = official_requests(stay, cutoff, "A" if arm == "A" else "B")
            official_planning += [r for r in official if r.get("label") == "planning"]
            ours = sent[(stay, cutoff, arm)][0]
            ref = official[0]
            bad = [f for f, get in TRACE_FIELDS.items() if dump(get(ours)) != dump(ref.get(f))]
            messages = dump(ours["messages"])
            if arm == "S":
                messages = messages.replace(SENTENCE, "")
            if messages != dump(ref.get("messages")):
                bad.append("messages")
            bad_fields[arm] |= set(bad)
            first_ok[arm] += not bad
    for arm, ref in (("A", "A"), ("B", "B"), ("S", "B")):
        expect(f"the first request of {arm} == the official arm-{ref} one"
               + (" but for the sentence" if arm == "S" else "")
               + " (system prompt, opening, tool names, sampling, max_tokens, seed, chat_template_kwargs)",
               first_ok[arm] == n, f"{first_ok[arm]} of {n} windows; differing: {sorted(bad_fields[arm])}")
    planning_fields = [f for f in TRACE_FIELDS if f != "model"]
    official_settings = {dump({f: r.get(f) for f in planning_fields}) for r in official_planning}
    ours_settings = {dump({f: get(kw) for f, get in TRACE_FIELDS.items() if f != "model"}) for kw in planning}
    expect("the planning call's settings == the official planning calls' (one set in both)",
           len(official_settings) == 1 and ours_settings == official_settings,
           f"{len(official_planning)} official planning calls, {len(official_settings)} setting set(s)")

    print(f"\nRESULT: {'PASS' if not FAILED else 'FAIL'}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
