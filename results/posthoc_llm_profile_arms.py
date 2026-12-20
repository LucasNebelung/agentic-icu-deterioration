#!/usr/bin/env python3
"""How Qwen4 and MedGemma 2 worked, for all four agents A, E, P and B (POST HOC, descriptive; thesis Table 14).

Extends results/posthoc_llm_profile.py, results/posthoc_llm_effort.py and results/posthoc_planning_check.py by the two
arms of the ablation: label distribution, problems listed, sources read, runs with a planning call and tokens, on the 896
windows analysed for both LLMs. The columns of Agents A and B must equal the stored outputs of these three scripts in
results/output/posthoc_callrule_dependents, otherwise the script stops. Agent B is arm S, Agent P arm Q (both with the
sentence on the call rule), Agent E arm E (Qwen4 at planning effort xhigh). No new run; only aggregates are written.

    agent/.venv-wfdb/bin/python results/posthoc_llm_profile_arms.py     # -> results/output/posthoc_llm_profile_arms/result.json
"""
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "agent/src/raw"
RUNS = RAW / "evaluable_outputs"
STORED = REPO / "results/output/posthoc_callrule_dependents"
OUT = REPO / "results/output/posthoc_llm_profile_arms"
CLASSES = ("improving", "stable", "deteriorating")
TOOLS = ("Background", "NursingAssessmentAndNotes", "Vitals", "FluidBalance", "Procedures", "CurrentTherapy", "Labs", "Imaging")
#: LLM and agent -> folder of the runs, ending of the file names
SOURCE = {("qwen4", "A"): ("official_v2_qwen4", ""), ("medgemma2", "A"): ("official_v2_medgemma2", ""),
          ("qwen4", "E"): ("ablation_v2_qwen4", "_armE"), ("medgemma2", "E"): ("ablation_v1_medgemma2", "_armE"),
          ("qwen4", "P"): ("ablation_v3_qwen4", "_armQ"), ("medgemma2", "P"): ("ablation_v3_medgemma2", "_armQ"),
          ("qwen4", "B"): ("callrule_v1_qwen4", "_armS"), ("medgemma2", "B"): ("callrule_v1_medgemma2", "_armS")}
#: median reasoning tokens of the planning calls per run with one, from results/posthoc_planning_check.py
PLANNING = {("qwen4", "A"): 6781, ("medgemma2", "A"): 832, ("qwen4", "B"): 6807, ("medgemma2", "B"): 1050}


def read_run(folder, ending, stay, end):
    stem = f"case_{stay}_realistic_t{end}_status_none{ending}"
    d = json.loads((RUNS / folder / f"{stem}.json").read_text())
    given, boundary = (d.get("status") or {}).get("student") or {}, d.get("boundary") or {}
    label = (given.get("patient_status") or {}).get("label")
    usable = (label in CLASSES and d["metadata"].get("answered", True)
              and not (boundary.get("violations") or boundary.get("late_entry_accesses")))
    labels, tokens, reasoning, plans = {}, 0, 0, 0
    for line in open(RAW / f"traces_{folder}" / f"{stem}.jsonl"):
        e = json.loads(line)
        if e["event"] == "request":
            labels[e["call_id"]] = e.get("label")
        elif e["event"] == "response":
            usage = e.get("usage") or {}
            tokens += (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
            if labels.get(e["call_id"]) == "planning":
                plans += 1
                reasoning += usage.get("reasoning_tokens") or 0
    rows = {x["domain"]: x["rows_in_window"] for x in d["handoff"]["inventory"]["domains"]}
    return {"usable": usable, "label": label, "problems": len(given.get("acute_problems") or []),
            "tools": {e.get("tool") for e in d["tool_log"]}, "tokens": tokens, "reasoning": reasoning, "plans": plans,
            "has_imaging": rows["Imaging"] > 0}


def main():
    drawn = [(int(p["icustay_id"]), int(e)) for p in json.loads(
        (REPO / "oracle/runs/official_v2_test_agent/manifest.json").read_text())["patients"] for e in p["window_ends_min"]]
    assert len(drawn) == 897
    effort = json.loads((STORED / "posthoc_llm_effort/result.json").read_text())
    profile = json.loads((STORED / "posthoc_llm_profile/result.json").read_text())
    runs = {key: {w: read_run(*source, *w) for w in drawn} for key, source in SOURCE.items()}
    windows = [w for w in drawn if all(runs[(llm, a)][w]["usable"] for llm in ("qwen4", "medgemma2") for a in "AB")]
    assert len(windows) == effort["n_windows"] == 896
    result = {"windows": len(windows), "agents": {}, "oracle": {
        "classes": effort["oracle_classes"], "problems": profile["arms"]["A"]["problems"]["oracle"]["mean"],
        "record_holds": effort["record_holds"]}}
    for (llm, agent), of in runs.items():
        use = [of[w] for w in windows if of[w]["usable"]]
        imaging = [r for r in use if r["has_imaging"]]
        r = result["agents"][f"{llm}_{agent}"] = {
            "runs": "/".join(SOURCE[(llm, agent)]), "n": len(use),
            "classes": {c: sum(x["label"] == c for x in use) for c in CLASSES},
            "problems": sum(x["problems"] for x in use) / len(use),
            "read": {t: sum(t in x["tools"] for x in use) for t in TOOLS},
            "imaging_read_where_present": [sum("Imaging" in x["tools"] for x in imaging), len(imaging)],
            "with_planning_call": sum("Plan" in x["tools"] for x in use),
            "tokens": sum(x["tokens"] for x in use), "median_tokens_per_run": st.median(x["tokens"] for x in use),
            "median_planning_tokens_all_897": st.median(x["reasoning"] for x in of.values() if x["plans"])}
        if agent in "AB":
            e = effort["runs"][f"{llm}_{agent}"]
            assert (r["n"], r["read"], r["classes"], r["imaging_read_where_present"]) == (
                896, e["read"], e["classes"], e["imaging_read_where_present"])
            assert (r["tokens"], r["median_tokens_per_run"]) == (e["input_tokens"] + e["output_tokens"], e["median_tokens_per_run"])
            assert abs(r["problems"] - profile["arms"][agent]["problems"][llm]["mean"]) < 1e-9
            assert abs(r["with_planning_call"] / r["n"] - profile["work"][f"{llm}_{agent}"]["plan"]) < 1e-9
            assert r["median_planning_tokens_all_897"] == PLANNING[(llm, agent)]
    print("Agents A and B equal the stored outputs")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for name, r in result["agents"].items():
        pc = lambda k: f"{100 * k / r['n']:.1f} %"
        with_report, held = r["imaging_read_where_present"]
        print(f"{name} ({r['n']} runs): " + ", ".join(f"{c} {pc(k)}" for c, k in r["classes"].items())
              + f"; {r['problems']:.2f} problems; read " + ", ".join(f"{t} {pc(k)}" for t, k in r["read"].items())
              + f"; imaging where the record held any {100 * with_report / held:.1f} % of {held}; planning call in {pc(r['with_planning_call'])}, "
              f"median {r['median_planning_tokens_all_897']:,.0f} tokens; {r['tokens'] / 1e6:.1f} million tokens")


if __name__ == "__main__":
    main()
