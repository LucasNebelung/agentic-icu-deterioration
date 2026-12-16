"""Tool use of the official agent test runs as counts (2026-12-10), for redrawing the tool-use figure of Appendix E
(fig:app-tool-use). Descriptive, no label is read.

Counted as fig_tools() in latex/figures_src/agent_validation_preview.py counts with --day official: a run's tools are
the entries of its tool log in order; in arm B the first entry is the model's reading shown with the handover, which is
not one of the agent's own calls. Per group (LLM x arm, all 897 test runs):
  runs; per reading tool the runs that called it; runs with at least one Plan call; reading tools per run, median
  (distinct reading tools); the call number of the first Plan call among the agent's own calls, as counts; the median
  number of own calls in the runs that ended with Finish, and how many did; the largest number of own calls.

    python results/posthoc_tool_use.py       # -> results/output/posthoc_tool_use/tool_use_numbers.json, summary.txt

Checks, each must hold or the script stops: 897 runs per group; in arm B the handover reading is the first entry of
every tool log and appears nowhere else, in arm A never; the runs whose first own call is Plan equal the counts of
results/output/posthoc_planning_check/summary.txt (283 / 45 on Qwen4, 6 / 2 on MedGemma 2, arms A / B).
"""
import json
import statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "agent/src/raw/evaluable_outputs"
OUT = REPO / "results/output/posthoc_tool_use"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
# the reading tools in the order of the figure script's READING, as offered since status-v21
READING = ("Background", "NursingAssessmentAndNotes", "Vitals", "FluidBalance", "Procedures", "CurrentTherapy", "Labs",
           "Imaging")
MODEL_TOOL, HANDOFF = "DeteriorationModel", "with the handoff"
PLAN_FIRST = {("qwen4", "A"): 283, ("qwen4", "B"): 45, ("medgemma2", "A"): 6, ("medgemma2", "B"): 2}


def runs_of(folder, arm):
    out = []
    for path in sorted((ROOT / folder).glob("case_*.json")):
        d = json.loads(path.read_text())
        if (d["metadata"].get("arm") or "A") != arm:
            continue
        log = d.get("tool_log") or []
        assert log, f"{path.name}: empty tool log"
        tools = [t.get("tool") for t in log]
        shown = [(t.get("data") or {}).get("shown") == HANDOFF for t in log]
        if arm == "B":
            assert tools[0] == MODEL_TOOL and shown[0] and MODEL_TOOL not in tools[1:], path.name
            own = tools[1:]
        else:
            assert MODEL_TOOL not in tools and not any(shown), path.name
            own = tools
        assert set(own) <= set(READING) | {"Plan", "Finish"}, (path.name, set(own) - set(READING))
        out.append(own)
    return out


def main():
    res, lines = {}, []
    for llm, folder in FOLDERS.items():
        for arm in ("A", "B"):
            rs = runs_of(folder, arm)
            n = len(rs)
            assert n == 897, (llm, arm, n)
            first_plan = Counter(own.index("Plan") + 1 for own in rs if "Plan" in own)
            assert first_plan.get(1, 0) == PLAN_FIRST[(llm, arm)], (llm, arm, first_plan.get(1))
            finished = [own for own in rs if own and own[-1] == "Finish"]
            g = {"runs": n,
                 "runs_calling": {t: sum(t in own for own in rs) for t in READING},
                 "runs_with_plan": sum("Plan" in own for own in rs),
                 "reading_tools_per_run_median": statistics.median(len(set(own) & set(READING)) for own in rs),
                 "first_plan_call_number": {str(k): first_plan[k] for k in sorted(first_plan)},
                 "runs_without_plan": n - sum(first_plan.values()),
                 "finish_call_number_median": statistics.median(len(own) for own in finished),
                 "runs_ending_with_finish": len(finished),
                 "own_calls_max": max(len(own) for own in rs),
                 "own_calls_median": statistics.median(len(own) for own in rs)}
            res[f"{llm}_{arm}"] = g
            lines += [f"\n{llm}, arm {arm}: {n} runs",
                      "  runs calling each reading tool: " + ", ".join(f"{t} {k}" for t, k in g["runs_calling"].items()),
                      f"  Plan in {g['runs_with_plan']} runs ({n - g['runs_with_plan']} without); reading tools per run, "
                      f"median {g['reading_tools_per_run_median']:g}",
                      "  first Plan call at own call number: " + ", ".join(f"{k}: {v}" for k, v in g["first_plan_call_number"].items()),
                      f"  Finish: last call in {g['runs_ending_with_finish']} runs, at own call number median "
                      f"{g['finish_call_number_median']:g}; own calls per run median {g['own_calls_median']:g}, "
                      f"largest {g['own_calls_max']}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tool_use_numbers.json").write_text(json.dumps(
        {"note": "official test runs, all 897 per group; counted as fig_tools() of agent_validation_preview.py "
                 "--day official; own calls exclude the reading shown with the handover (arm B); no label read",
         "reading_tools": list(READING), "groups": res}, indent=1))
    text = "Tool use of the official agent test runs (own calls; the handover reading of arm B is not a call).\n" + "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
