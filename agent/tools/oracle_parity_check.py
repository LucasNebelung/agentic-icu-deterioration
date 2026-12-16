"""Does the blinded agent get what the Oracle gets, up to the window end? Four checks, no LLM call, no label read.

    .venv-wfdb/bin/python tools/oracle_parity_check.py                 # validation p001-p020, 3 windows each
    .venv-wfdb/bin/python tools/oracle_parity_check.py --first 40

1. Same windows: the agent's official test windows (official_v1_test plan, k = 3: the draw the v2 sets were rebuilt
   from) against the windows the Oracle labels for them (official_v2_test_agent, and its retest); validation payload
   windows against the manifest. The official sets are the v2 ones (Oracle v9) since 2026-12-06.
2. Same label attached: which run status_assessment.oracle_record would take each agent window's label from
   (status_assessment.label_rank on the manifests and annotation_run.json; the labels themselves are not read).
3. Same question: the RealICU 1A/1B text and the shared reporting rules, verbatim in the Oracle prompt as sent
   (prompt.txt of the first validation patient) and in the agent's task sections (status_assessment).
4. Same record: for each validation window, the Oracle's payload rows the shared availability rule admits at the
   window end (oracle/tools/label_review_gui.agent_can_read, the rule the console and the agent share) against the
   rows the agent's reading tools and its handover admit (captured from StayClock.clip* and
   mimic_fetch._admitted_notes). Reported both ways: Oracle rows the agent misses, agent rows the rule had not yet
   admitted, and rows only the agent reads (sources and chart items outside the Oracle's payload).

Validation patients only: the test payloads are never opened. Writes checks/oracle_parity/report.md and
report.json with counts and item names only, no stay ids. First run 2026-11-25.
"""
import argparse
import asyncio
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
RUNS = ROOT / "oracle" / "runs"
OUT = PORT / "checks" / "oracle_parity"
sys.path.insert(0, str(PORT / "src"))
sys.path.insert(0, str(ROOT / "oracle" / "src"))
# No network: mimic_waveforms would fetch a missing record from PhysioNet and cache it in the mirror.
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402


def _offline(*a, **k):
    raise urllib.error.URLError("oracle_parity_check: no network")


urllib.request.urlopen = _offline
try:                                          # label_review_gui imports contract, which validates Oracle answers
    import jsonschema  # noqa: F401,E402      # with jsonschema; none are validated here (as in canary_test.py)
except ImportError:
    import types
    _stub = types.ModuleType("jsonschema")

    class _Validator:
        def __init__(self, *a, **k):
            raise RuntimeError("jsonschema is not installed in .venv-wfdb")
    _stub.Draft202012Validator = _Validator
    sys.modules["jsonschema"] = _stub

import mimic_clock  # noqa: E402
import mimic_fetch  # noqa: E402
import mimic_handoff as handoff  # noqa: E402
import mimic_tool_execs as execs  # noqa: E402
import mimic_tools  # noqa: E402
import status_assessment as status  # noqa: E402
from mimic_clock import tasked_clock  # noqa: E402
from mimic_source import MimicSource  # noqa: E402

TABLE = {"chart": "CHARTEVENTS", "lab": "LABEVENTS", "micro": "MICROBIOLOGY", "input_mv": "INPUTEVENTS",
         "input_cv": "INPUTEVENTS_CV", "output": "OUTPUTEVENTS", "procedure_mv": "PROCEDUREEVENTS",
         "note": "NOTEEVENTS", "prescription": "PRESCRIPTIONS", "datetime_event": "DATETIMEEVENTS",
         "transfer": "TRANSFERS", "service": "SERVICES"}


def manifest(name):
    return json.loads((RUNS / name / "manifest.json").read_text())


# ---------------------------------------------------------------- 1 and 2: windows and attached label
def windows_and_labels(rep, first):
    from icu_gold import catalogue
    test = manifest("official_v1_test")
    plan = json.loads((RUNS / "official_v1_test" / "official_plan.json").read_text())
    stay = {p["alias"]: p["icustay_id"] for p in test["patients"]}
    agent = {(stay[a], int(w[1:])) for a, ws in plan["agent_windows"].items() for w in ws[:3]}
    rep["windows"] = {"agent_test_windows_k3": len(agent)}
    for name in ("official_v2_test_agent", "official_v2_test_agent_retest"):
        oracle = {(p["icustay_id"], int(e)) for p in manifest(name)["patients"] for e in p["window_ends_min"]}
        rep["windows"][name] = {"oracle_windows": len(oracle), "agent_windows_without_oracle_window": len(agent - oracle),
                                "oracle_windows_without_agent_run": len(oracle - agent)}
    val = manifest("official_v2_val")["patients"][:first]
    rep["windows"]["val_payload_windows_equal_manifest"] = sum(
        sorted(w["end_min"] for w in json.loads((RUNS / "official_v2_val" / p["alias"] / "payload.json").read_text())["windows"])
        == sorted(p["window_ends_min"]) for p in val)
    rep["windows"]["val_patients"] = len(val)

    spec = status._current_teacher()
    holders = defaultdict(list)          # (stay, end) -> runs whose patient has labels and lists that window
    for path in sorted(RUNS.glob("*/manifest.json")):
        m = json.loads(path.read_text())
        for p in m.get("patients", []):
            folder = path.parent / p["alias"]
            if not (folder / "annotation_resolved.json").exists():
                continue
            run = json.loads((folder / "annotation_run.json").read_text()) if (folder / "annotation_run.json").exists() else {}
            prompt = (run.get("prompt_provenance") or {}).get("prompt_version") or (m.get("prompt_provenance") or {}).get("prompt_version")
            current = catalogue.is_current(prompt, catalogue._teacher(run), spec)
            for e in p.get("window_ends_min", []):
                holders[(p["icustay_id"], int(e))].append((status.label_rank(path.parent.name, current), path.parent.name))
    # the test agent windows are labelled by official_v2_test_agent; count as if done (its labels are not read)
    for p in manifest("official_v2_test_agent")["patients"]:
        for e in p["window_ends_min"]:
            h = holders[(p["icustay_id"], int(e))]
            if not any(n == "official_v2_test_agent" for _, n in h):
                h.append((status.label_rank("official_v2_test_agent", False), "official_v2_test_agent"))
    rep["attached"] = {}
    for label, keys, want in (("validation", {(p["icustay_id"], int(e)) for p in val for e in p["window_ends_min"]}, "official_v2_val"),
                              ("test_k3", agent, "official_v2_test_agent")):
        picks = Counter(min(holders[k])[1] if holders.get(k) else None for k in keys)
        rep["attached"][label] = {"windows": len(keys), "from_official_set": picks.get(want, 0),
                                  "from_other_runs": {str(k): v for k, v in picks.items() if k != want}}


# ---------------------------------------------------------------- 3: the question
def question(rep, first):
    from icu_gold import label_definitions as d
    # the Oracle prompt as sent (contract.format_prompt reproduces it byte for byte); contract itself needs
    # jsonschema, which this venv does not carry
    alias = manifest("official_v2_val")["patients"][0]["alias"]
    oracle_prompt = (RUNS / "official_v2_val" / alias / "prompt.txt").read_text()
    sections = status.status_task_sections(480, 510)
    blocks = {"RealICU 1A/1B (verbatim)": d.REALICU_1A_1B, "OUTPUT_MAPPING": d.OUTPUT_MAPPING,
              "PROBLEM_REPORTING": d.PROBLEM_REPORTING, "DOMAIN_REPORTING (agent)": d.DOMAIN_REPORTING,
              "ANSWER_SET, 3 labels (agent)": d.ANSWER_SET, "ORACLE_ANSWER_SET, 4 labels (Oracle)": d.ORACLE_ANSWER_SET}
    rep["question"] = {k: {"oracle": v in oracle_prompt, "agent": v in sections} for k, v in blocks.items()}


# ---------------------------------------------------------------- 4: the record
def oracle_side(first):
    spec = importlib.util.spec_from_file_location("label_review_gui", ROOT / "oracle/tools/label_review_gui.py")
    gui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gui)
    out, why = {}, Counter()
    for entry in manifest("official_v2_val")["patients"][:first]:
        case = gui.Case(RUNS / "official_v2_val" / entry["alias"], entry)
        for end in entry["window_ends_min"]:
            rec = defaultdict(lambda: defaultdict(set))
            for r in case.records:
                src = str(r.get("source") or "")
                if ":" not in src or r.get("t") is None:
                    continue
                table, rid = src.split(":", 1)
                rid = int(rid) if rid.isdigit() else rid
                if gui.agent_can_read(r, end):
                    state = "readable"
                elif r["t"] > end:
                    state = "after_end"
                    why["charted after the window end (hindsight)"] += 1
                else:
                    state = "not_yet"
                    if table == "LABEVENTS" and r["t"] < -gui.AGENT_PRE_ICU_LOOKBACK_MIN:
                        why[f"lab more than {gui.AGENT_PRE_ICU_LOOKBACK_MIN // 60} h before ICU admission (the agent's "
                            f"and the Oracle's lab floor)"] += 1
                    elif r["type"] == "note" and str(r.get("name") or "").strip() in gui.AGENT_WITHHELD_NOTES:
                        why[f"withheld from the agent: {str(r.get('name')).strip()}"] += 1
                    else:
                        why[f"{table}: charted before the end, not yet stored or resulted"] += 1
                rec[table][state].add(rid)
            out[(entry["icustay_id"], int(end))] = rec
    return out, why


def agent_side(keys):
    captured, notes = [], []

    def wrap(name):
        orig = getattr(mimic_clock.StayClock, name)

        def f(self, frame, *a, **k):
            out = orig(self, frame, *a, **k)
            if isinstance(out, pd.DataFrame) and "row_id" in out.columns and len(out):
                captured.append((frozenset(c for c in out.columns if not str(c).startswith("_")),
                                 set(pd.to_numeric(out["row_id"], errors="coerce").dropna().astype(int))))
            return out
        setattr(mimic_clock.StayClock, name, f)
    for n in ("clip", "clip_spans", "clip_delayed"):
        wrap(n)
    orig_notes = mimic_fetch._admitted_notes

    def admitted_notes(*a, **k):
        adm, pending = orig_notes(*a, **k)
        notes.append(set(pd.to_numeric(adm["row_id"], errors="coerce").dropna().astype(int)) if len(adm) else set())
        return adm, pending
    mimic_fetch._admitted_notes = admitted_notes
    # the discharge summaries of earlier admissions (since 2026-12-07), admitted by mimic_fetch._prior_summary_rows
    orig_prior = mimic_fetch._prior_summary_rows

    def prior_summary_rows(*a, **k):
        adm = orig_prior(*a, **k)
        notes.append(set(pd.to_numeric(adm["row_id"], errors="coerce").dropna().astype(int)) if len(adm) else set())
        return adm
    mimic_fetch._prior_summary_rows = prior_summary_rows
    # the medication orders (in the Oracle's payload since v3): admitted by mimic_fetch._prescription_window, which
    # the clock does not see (2026-12-06; until then counted as missed)
    orig_rx, orders = mimic_fetch._prescription_window, []

    def prescription_window(*a, **k):
        adm = orig_rx(*a, **k)
        orders.append(set(pd.to_numeric(adm["row_id"], errors="coerce").dropna().astype(int))
                      if len(adm) and "row_id" in adm.columns else set())
        return adm
    mimic_fetch._prescription_window = prescription_window
    tools = [m.__name__ for m in mimic_tools.tools_for_arm("A") if m.__name__ != "Finish"]
    source, out, text, items = MimicSource(threads=2), {}, {}, {}
    for stay_id in sorted({k[0] for k in keys}):
        stay = source.load_stay(int(stay_id))
        ids = {k: set(pd.to_numeric(v["row_id"], errors="coerce").dropna().astype(int))
               for k, v in stay.frames.items() if isinstance(v, pd.DataFrame) and "row_id" in v.columns}
        cols = {k: set(v.columns) for k, v in stay.frames.items() if isinstance(v, pd.DataFrame)}
        chart = stay.frames["chart"]
        label = stay.dictionaries["d_items"].set_index("itemid")["label"]
        items[stay_id] = chart.set_index("row_id")["itemid"].map(label).to_dict()
        for end in sorted(e for s, e in keys if s == stay_id):
            captured.clear(), notes.clear(), orders.clear()
            clock = tasked_clock(int(stay_id), stay.intime, end, mode=status.STATUS_MODE, grace=status.STATUS_GRACE)
            ctx = execs.ToolContext(stay=stay, clock=clock)
            shown = []

            async def everything():
                for name in tools:
                    shown.append(str(await execs.TOOL_EXECUTORS[name](ctx)))
            asyncio.run(everything())
            shown.append(handoff.build_handoff(stay, tasked_clock(int(stay_id), stay.intime, end, mode=status.STATUS_MODE,
                                                                  grace=status.STATUS_GRACE)).as_text())
            served = defaultdict(set)
            for columns, rows in captured:
                cand = [k for k in ids if rows <= ids[k] and columns <= cols[k]] or [k for k in ids if rows <= ids[k]]
                served[TABLE.get(cand[0], cand[0]) if cand else "UNMATCHED"].update(rows)
            served["NOTEEVENTS"] = set().union(*notes) if notes else set()
            served["PRESCRIPTIONS"] = set().union(*orders) if orders else set()
            out[(stay_id, end)] = served
            text[(stay_id, end)] = "\n".join(shown).lower()
    return out, text, items


def record(rep, first):
    t0 = time.time()
    oracle, why = oracle_side(first)
    agent, text, items = agent_side(set(oracle))
    per = defaultdict(Counter)
    windows_with = defaultdict(Counter)
    extra_items, extra_windows, extra_shown = Counter(), Counter(), Counter()
    for key, o in oracle.items():
        a = agent[key]
        for table in set(o) | set(a):
            readable, not_yet, after = o[table]["readable"], o[table]["not_yet"], o[table]["after_end"]
            served = a.get(table, set())
            c = {"oracle_readable": len(readable), "agent_has_them": len(readable & served),
                 "agent_misses": len(readable - served),
                 "agent_reads_before_the_rule": len(served & not_yet), "agent_reads_after_end": len(served & after),
                 "agent_only": len(served - readable - not_yet - after)}
            per[table].update(c)
            windows_with[table].update({k: 1 for k, v in c.items() if v})
        extra = a.get("CHARTEVENTS", set()) - set().union(*o["CHARTEVENTS"].values())
        names = Counter(str(items[key[0]].get(r)) for r in extra)
        extra_items.update(names)
        extra_windows.update({n: 1 for n in names})
        extra_shown.update({n: 1 for n in names if mimic_fetch.display_label(n).lower() in text[key]})
    rep["record"] = {"windows": len(oracle), "per_source": {t: dict(per[t]) for t in sorted(per)},
                     "windows_with": {t: dict(windows_with[t]) for t in sorted(windows_with)},
                     "oracle_only_at_end_by_reason": dict(why.most_common()),
                     "agent_only_chart_items": len(extra_items),
                     "agent_only_chart_rows_of_items_the_tools_print": sum(n for i, n in extra_items.items() if extra_shown[i]),
                     "agent_only_chart_top": [{"item": i, "rows": n, "windows": extra_windows[i], "printed_in": extra_shown[i]}
                                              for i, n in extra_items.most_common(25)],
                     "minutes": round((time.time() - t0) / 60, 1)}


def write_md(rep, path):
    L = [f"# Agent vs Oracle parity - {rep['when']}", "", f"`{rep['command']}`", "",
         "## 1 Same windows", ""]
    w = rep["windows"]
    L += [f"- Agent test windows (k = 3): {w['agent_test_windows_k3']}"]
    for name in ("official_v2_test_agent", "official_v2_test_agent_retest"):
        x = w[name]
        L += [f"- {name}: {x['oracle_windows']} Oracle windows; agent windows without one {x['agent_windows_without_oracle_window']}, "
              f"Oracle windows the agent never runs {x['oracle_windows_without_agent_run']}"]
    L += [f"- Validation: payload windows = manifest windows for {w['val_payload_windows_equal_manifest']}/{w['val_patients']} patients",
          "", "## 2 Label attached to the agent's output (status_assessment.oracle_record)", ""]
    for k, v in rep["attached"].items():
        L += [f"- {k}: {v['from_official_set']}/{v['windows']} from the official set; other runs: {v['from_other_runs'] or 'none'}"]
    L += ["", "## 3 Same question", "", "| block | Oracle prompt | agent prompt |", "|---|---|---|"]
    L += [f"| {k} | {'yes' if v['oracle'] else 'no'} | {'yes' if v['agent'] else 'no'} |" for k, v in rep["question"].items()]
    r = rep["record"]
    L += ["", f"## 4 Same record ({r['windows']} validation windows)", "",
          "| source | Oracle rows readable at the end | agent has them | agent misses | agent reads before the rule | agent reads after the end | agent only |",
          "|---|---|---|---|---|---|---|"]
    for t, c in r["per_source"].items():
        L += [f"| {t} | {c.get('oracle_readable', 0)} | {c.get('agent_has_them', 0)} | {c.get('agent_misses', 0)} | "
              f"{c.get('agent_reads_before_the_rule', 0)} | {c.get('agent_reads_after_end', 0)} | {c.get('agent_only', 0)} |"]
    L += ["", "Oracle-only at the window end, by reason (rows summed over windows):", ""]
    L += [f"- {v} {k}" for k, v in r["oracle_only_at_end_by_reason"].items()]
    L += ["", f"Agent-only chart items: {r['agent_only_chart_items']}; rows of items the tools print: "
              f"{r['agent_only_chart_rows_of_items_the_tools_print']}", "", "| item | rows | windows | printed in |", "|---|---|---|---|"]
    L += [f"| {x['item']} | {x['rows']} | {x['windows']} | {x['printed_in']} |" for x in r["agent_only_chart_top"]]
    L += ["", "Not compared row by row: the bedside monitor (one renderer for both since payload v3; compared line by line "
              "in oracle_text_parity_check.py). The medication orders are compared since 2026-12-06. A chart row counts as "
              "the agent's once a tool admits it; whether every admitted row is also printed is checked by item name only "
              "(last column) and, for every record, on the printed text by oracle_text_parity_check.py."]
    path.write_text("\n".join(L) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--first", type=int, default=20, help="validation patients in draw order (default: the 20 agent-validation patients)")
    args = parser.parse_args()
    rep = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "command": "python tools/oracle_parity_check.py " + " ".join(sys.argv[1:])}
    windows_and_labels(rep, args.first)
    question(rep, args.first)
    record(rep, args.first)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    write_md(rep, OUT / "report.md")
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()
