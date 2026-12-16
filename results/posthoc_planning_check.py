"""Post hoc run-health check of the official agent runs (2026-12-10): did the planning calls think, how often was Plan
called, and what came back?

Raised 2026-12-10: whether MedGemma 2 had run as intended, since it appeared to reason far less than Qwen4.
Read-only: the traces of the official runs
(agent/src/raw/traces_official_v2_<llm>/*.jsonl, one request and one response line per model call) and the run records.
No new run, nothing scored that the official analysis does not score, except the last block, which splits each arm of
MedGemma 2 by whether the run held a planning call (descriptive, no intervals, the agent chose itself whether to plan).

    python results/posthoc_planning_check.py        # -> results/output/posthoc_planning_check/summary.txt
"""
import glob
import json
import os
import statistics as st
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "agent/src/raw"
OUT = REPO / "results/output/posthoc_planning_check"
LLMS = {"MedGemma 2": "medgemma2", "Qwen4": "qwen4"}
det = lambda x: x == "deteriorating"
q = lambda v, p: (sorted(v)[int(p * (len(v) - 1))] if v else None)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def read(llm):
    """One record per run and per model call."""
    runs, calls = [], []
    for f in sorted(glob.glob(str(RAW / f"traces_official_v2_{llm}" / "case_*.jsonl"))):
        arm = "B" if f.endswith("_armB.jsonl") else "A"
        key = os.path.basename(f).replace("_armB", "").replace(".jsonl", "")
        requests, sequence, mine = {}, [], []
        for line in open(f):
            r = json.loads(line)
            if r["event"] == "request":
                requests[r["call_id"]] = r
            elif r["event"] == "response":
                rq = requests.get(r["call_id"], {})
                u = r.get("usage") or {}
                mine.append(dict(arm=arm, key=key, planning=rq.get("label") == "planning", think=rq.get("enable_thinking"),
                                 kwargs=json.dumps(rq.get("chat_template_kwargs_sent"), sort_keys=True),
                                 finish=r.get("finish_reason"), reasoning=len((r.get("reasoning") or "").strip()),
                                 content=len((r.get("content") or "").strip()), rtok=u.get("reasoning_tokens") or 0,
                                 ctok=u.get("completion_tokens") or 0))
            elif r["event"] == "tool_result":
                sequence.append(r.get("tool"))
        calls += mine
        plan = [c for c in mine if c["planning"]]
        runs.append(dict(arm=arm, key=key, n_plan=len(plan), plan_ctok=sum(c["ctok"] for c in plan),
                         plan_rtok=sum(c["rtok"] for c in plan), sequence=sequence))
    return runs, calls


def labels(llm, run):
    d = json.load(open(RAW / "evaluable_outputs" / f"official_v2_{llm}" / f"{run['key']}{'_armB' if run['arm'] == 'B' else ''}.json"))
    try:
        s, o = d["status"]["student"]["patient_status"]["label"], d["status"]["oracle"]["patient_status"]["label"]
    except (KeyError, TypeError):
        return None
    if s is None or o is None:
        return None
    return dict(S=det(s), O=det(o), seconds=d["metadata"].get("elapsed_seconds"))


def scores(rows):
    pos, neg = [r for r in rows if r["O"]], [r for r in rows if not r["O"]]
    recall = 100 * sum(r["S"] for r in pos) / len(pos)
    spec = 100 * sum(not r["S"] for r in neg) / len(neg)
    return (recall + spec) / 2, recall, spec


data = {name: read(llm) for name, llm in LLMS.items()}

say("Planning calls of the official agent runs (traces), post hoc run-health check 2026-12-10")
say("Plan is a tool the agent chooses (tool_choice auto, never forced); the prompt asks for it after the handover and")
say("again once results are in. Only the planning call is sent with thinking on.")
for name, (runs, calls) in data.items():
    say(f"\n== {name}: {len(runs)} runs")
    for arm in "AB":
        rs = [r for r in runs if r["arm"] == arm]
        with_plan = [r for r in rs if r["n_plan"]]
        say(f"arm {arm}: {len(rs)} runs, a planning call in {len(with_plan)} ({100 * len(with_plan) / len(rs):.1f} %); "
            f"planning calls per run {dict(sorted(Counter(r['n_plan'] for r in rs).items()))}")
        say(f"  first tool: {Counter(r['sequence'][0] if r['sequence'] else None for r in rs).most_common(3)}; reading tools "
            f"per run median {st.median([len([t for t in r['sequence'] if t not in ('Plan', 'Finish')]) for r in rs])}")
        pc = [c for c in calls if c["arm"] == arm and c["planning"]]
        ac = [c for c in calls if c["arm"] == arm and not c["planning"]]
        rt, ct = [c["rtok"] for c in pc], [c["ctok"] for c in pc]
        say(f"  planning calls: {len(pc)}; thinking switch sent {dict(Counter(c['kwargs'] for c in pc))}")
        say(f"    reasoning text returned in {sum(c['reasoning'] > 0 for c in pc)} ({100 * sum(c['reasoning'] > 0 for c in pc) / len(pc):.1f} %); "
            f"plan text returned in {sum(c['content'] > 0 for c in pc)}, none in {sum(c['content'] == 0 for c in pc)}; "
            f"finish reasons {dict(Counter(c['finish'] for c in pc))}")
        say(f"    per call: reasoning tokens median {st.median(rt):.0f} (p10 {q(rt, .1)}, p90 {q(rt, .9)}, max {max(rt)}; none in "
            f"{sum(t == 0 for t in rt)} calls), generated tokens median {st.median(ct):.0f}, plan text median "
            f"{st.median([c['ctok'] - c['rtok'] for c in pc]):.0f}")
        say(f"    per run with a planning call: generated tokens in planning median "
            f"{st.median([r['plan_ctok'] for r in with_plan]):.0f}, of them reasoning {st.median([r['plan_rtok'] for r in with_plan]):.0f}")
        say(f"  the agent's own calls: {len(ac)}; thinking switch sent {dict(Counter(c['kwargs'] for c in ac))}; reasoning text "
            f"returned in {sum(c['reasoning'] > 0 for c in ac)} ({100 * sum(c['reasoning'] > 0 for c in ac) / len(ac):.2f} %)")

say("\n== Each arm by whether the run held a planning call (descriptive; the agent chose; no intervals)")
for name, llm in LLMS.items():
    runs = data[name][0]
    rec = {(r["key"], r["arm"]): dict(lab, plan=r["n_plan"] > 0) for r in runs if (lab := labels(llm, r))}
    say(f"{name}")
    for arm in "AB":
        rows = [v for (k, a), v in rec.items() if a == arm]
        for what, sub in (("all runs", rows), ("with a planning call", [r for r in rows if r["plan"]]),
                          ("without", [r for r in rows if not r["plan"]])):
            if len(sub) < 10 or not any(r["O"] for r in sub):
                say(f"  arm {arm}, {what}: {len(sub)} windows")
                continue
            ba, recall, spec = scores(sub)
            say(f"  arm {arm}, {what}: {len(sub)} windows, reference deteriorating {100 * sum(r['O'] for r in sub) / len(sub):.1f} %, "
                f"called deteriorating {100 * sum(r['S'] for r in sub) / len(sub):.1f} %, balanced accuracy {ba:.1f} "
                f"(recall {recall:.1f}, specificity {spec:.1f}), median run time {st.median([r['seconds'] for r in sub]):.0f} s")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
