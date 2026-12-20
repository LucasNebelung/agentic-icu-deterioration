#!/usr/bin/env python3
"""Reasoning effort high against xhigh, Agents P and E on Qwen4 (POST HOC, exploratory; thesis Figure 10 and Table 13).

The ablation on Qwen4 ran twice: ablation_v1_qwen4 at the model's default planning effort, high, and ablation_v2_qwen4 at
xhigh, the effort of Agents A and B. In both rounds Agent P (arm R) read the prediction without the sentence on the call
rule, so the two rounds differ in the effort only. They are compared window by window: every metric of the frozen
results/official_analysis.py, the share of windows with the same binary answer as the deterioration model, in all windows
and by whether the model contradicted Agent A and was right, and the tokens of the runs from the traces. Patient bootstrap
of the official analysis (2,000 resamples, seed 20261209). No new run; only aggregates are written.

    agent/.venv-wfdb/bin/python results/posthoc_effort_comparison.py   # -> results/output/posthoc_effort_comparison/result.json
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as oa  # noqa: E402
import posthoc_ablation_recount as rc  # noqa: E402

OUT = REPO / "results/output/posthoc_effort_comparison"
#: agent and effort -> folder of the runs, arm letter in the file names
SOURCE = {"A": ("official_v2_qwen4", "A"),
          "P_high": ("ablation_v1_qwen4", "R"), "P_xhigh": ("ablation_v2_qwen4", "R"),
          "E_high": ("ablation_v1_qwen4", "E"), "E_xhigh": ("ablation_v2_qwen4", "E")}
ROUNDS = [a for a in SOURCE if a != "A"]


def stem(window, letter):
    return f"case_{window[0]}_realistic_t{window[1]}_status_none" + ("" if letter == "A" else f"_arm{letter}")


def answer(folder, letter, window):
    d = json.loads((rc.RUNS / folder / f"{stem(window, letter)}.json").read_text())
    return (((d.get("status") or {}).get("student") or {}).get("patient_status") or {}).get("label")


def tokens(folder, letter, window):
    """Reasoning tokens of the planning calls, generated tokens and all tokens of one run, from its trace."""
    planning = generated = total = plans = 0
    labels = {}
    for line in open(REPO / f"agent/src/raw/traces_{folder}/{stem(window, letter)}.jsonl"):
        e = json.loads(line)
        if e["event"] == "request":
            labels[e["call_id"]] = e.get("label")
        elif e["event"] == "response":
            usage = e.get("usage") or {}
            generated += usage.get("completion_tokens") or 0
            total += (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
            if labels.get(e["call_id"]) == "planning":
                planning += usage.get("reasoning_tokens") or 0
                plans += 1
    return {"planning": planning, "generated": generated, "total": total, "plans": plans}


def triple(v):
    return [v["value"], v["ci_low"], v["ci_high"]]


def main():
    drawn = [(int(p["icustay_id"]), int(e)) for p in json.loads(rc.MANIFEST.read_text())["patients"] for e in p["window_ends_min"]]
    runs = {a: rc.read_arm(rc.RUNS / folder, letter, drawn) for a, (folder, letter) in SOURCE.items()}
    call = rc.read_arm(rc.RUNS / "official_v2_qwen4", "B", drawn).call          # the model's call, logged with arm B's reading
    windows = [w for w in drawn if all(runs[a].state[w] == "ok" for a in runs)
               and call[w] in rc.CLASSES and runs["A"].reference[w] in rc.CLASSES]
    patient = np.array([int(runs["A"].patient[w]) for w in windows])
    reference = oa.codes([runs["A"].reference[w] for w in windows])
    model = oa.codes([call[w] for w in windows])
    given = {a: oa.codes([answer(*SOURCE[a], w) for w in windows]) for a in SOURCE}
    boot = oa.Bootstrap(patient)
    scores = oa.score(boot, patient, reference, {a: given[a] for a in ROUNDS}, (("P_high", "P_xhigh"), ("E_high", "E_xhigh")))

    det = lambda codes: codes == oa.DET
    right, contradicts = det(model) == det(reference), det(model) != det(given["A"])
    groups = {"all windows": np.ones(len(windows), bool), "model right, Agent A wrong": contradicts & right,
              "model wrong, Agent A right": contradicts & ~right, "model and Agent A agreed": ~contradicts}
    used = {a: [tokens(*SOURCE[a], w) for w in windows] for a in ROUNDS}
    result = {"windows": len(windows), "patients": len(set(patient)), "deteriorating": int(det(reference).sum()),
              "group_windows": {g: int(m.sum()) for g, m in groups.items()},
              "metrics": {a: {m: triple(v) for m, v in scores["readers"][a].items()} for a in ROUNDS},
              "xhigh - high": {p: {m: triple(v) for m, v in scores["differences"][f"{p}_xhigh - {p}_high"].items()} for p in "PE"},
              "different_binary_answer": {p: int((det(given[p + "_high"]) != det(given[p + "_xhigh"])).sum()) for p in "PE"},
              "same_answer_as_model": {}, "same_answer_as_model, xhigh - high": {}, "median_tokens": {}}
    for g, mask in groups.items():
        same = {a: mask & (det(given[a]) == det(model)) for a in ROUNDS}
        result["same_answer_as_model"][g] = {a: triple(oa.proportion(boot, patient, same[a], mask)) + [int(same[a].sum())] for a in ROUNDS}
        result["same_answer_as_model, xhigh - high"][g] = {
            p: triple(oa.proportion_diff(boot, patient, same[p + "_high"], mask, same[p + "_xhigh"], mask)) for p in "PE"}
        result["median_tokens"][g] = {a: {  # planning: over the runs with at least one planning call
            "planning": st.median(t["planning"] for t, m in zip(used[a], mask) if m and t["plans"]),
            "generated": st.median(t["generated"] for t, m in zip(used[a], mask) if m),
            "total": st.median(t["total"] for t, m in zip(used[a], mask) if m)} for a in ROUNDS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=1) + "\n")

    pc = lambda v: f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    print(f"{result['windows']} windows of {result['patients']} patients, {result['deteriorating']} deteriorating; "
          f"different binary answer at high and xhigh: {result['different_binary_answer']}")
    for g in groups:
        print(f"same answer as the model, {g} ({result['group_windows'][g]}):",
              {a: pc(v) for a, v in result["same_answer_as_model"][g].items()},
              {p: pc(v) for p, v in result["same_answer_as_model, xhigh - high"][g].items()}, result["median_tokens"][g])
    for m in oa.METRICS:
        print(f"{m}:", {a: pc(result["metrics"][a][m]) for a in ROUNDS}, {p: pc(result["xhigh - high"][p][m]) for p in "PE"})


if __name__ == "__main__":
    main()
