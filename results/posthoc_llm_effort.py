"""POST HOC, descriptive (study protocol, second row of 2026-12-16, written before this ran): what the two LLMs read, what
the record held, the classes they gave, their total tokens and their GPU time, on the 895 windows analysed for both.

Only aggregates are written, no text of an answer.

    agent/.venv-wfdb/bin/python results/posthoc_llm_effort.py    # -> results/output/posthoc_llm_effort/
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import official_analysis as OA  # noqa: E402

OUT = REPO / "results/output/posthoc_llm_effort"
FOLDERS = {"qwen4": "official_v2_qwen4", "medgemma2": "official_v2_medgemma2"}
TOOLS = ["Background", "NursingAssessmentAndNotes", "Vitals", "FluidBalance", "Procedures", "CurrentTherapy", "Labs", "Imaging"]
oracle = OA.load_oracle_set(REPO / OA.DEFAULT_ORACLE, True, "Oracle set")
lgbm = OA.load_lgbm(REPO / OA.DEFAULT_LGBM)
mains = {k: OA.load_agent_folder(OA.OUTPUTS / f, "main", True) for k, f in FOLDERS.items()}
kept = {k: OA.paired_set(OA.records(mains[k]), oracle, (mains[k], "A"), (mains[k], "B"), lgbm)[0] for k in FOLDERS}
common = sorted(set(kept["qwen4"]) & set(kept["medgemma2"]))
n = len(common)
name = lambda s, t, a: f"case_{s}_realistic_t{t}_status_none{'' if a == 'A' else '_armB'}"
res = {"n_windows": n, "runs": {}, "gpu": {}}

# what the record held by the end of the half hour (inventory of the handover; the same for both LLMs and arms)
inv = {}
for k, f in FOLDERS.items():
    for a in "AB":
        x = [{d["domain"]: d["rows_in_window"] for d in json.loads((OA.OUTPUTS / f / f"{name(s, t, a)}.json").read_text())["handoff"]["inventory"]["domains"]} for s, t in common]
        assert not inv or x == inv["x"], "inventories differ"
        inv["x"] = x
res["record_holds"] = {d: sum(y[d] > 0 for y in inv["x"]) for d in inv["x"][0]}
res["record_holds"]["Labs, urine chemistry or microbiology"] = sum(any(v > 0 for d, v in y.items() if "Labs" in d) for y in inv["x"])
has_img = np.array([y["Imaging"] > 0 for y in inv["x"]])

for k, f in FOLDERS.items():
    traces = OA.OUTPUTS.parent / f"traces_{f}"
    dur, span, tok = {}, [], {}
    for p in sorted(traces.glob("case_*.jsonl")):
        ev = [json.loads(x) for x in p.open()]
        a, b = (datetime.fromisoformat(ev[i]["ts"]) for i in (0, -1))
        span.append((a, b))
        dur[p.stem] = (b - a).total_seconds()
        us = [e.get("usage") or {} for e in ev if e.get("event") == "response"]
        tok[p.stem] = (sum(u.get("prompt_tokens") or 0 for u in us), sum(u.get("completion_tokens") or 0 for u in us))
    assert len(dur) == 1794
    span.sort()
    end = span[0][1]
    for a, b in span[1:]:
        assert a <= end, "the session has a gap"
        end = max(end, b)
    wall = (end - span[0][0]).total_seconds()
    res["gpu"][k] = {"session_hours": wall / 3600, "runs_in_parallel": sum(dur.values()) / wall}
    for a in "AB":
        ids = [name(s, t, a) for s, t in common]
        runs = [mains[k]["runs"][(s, t, a)] for s, t in common]
        read = {x: np.array([x in r["reading_calls"] for r in runs]) for x in TOOLS}
        cls = Counter(r["label"] for r in runs)
        res["runs"][f"{k}_{a}"] = {
            "read": {x: int(v.sum()) for x, v in read.items()},
            "imaging_read_where_present": [int((read["Imaging"] & has_img).sum()), int(has_img.sum())],
            "classes": {c: cls[c] for c in OA.CLASSES},
            "input_tokens": sum(tok[i][0] for i in ids), "output_tokens": sum(tok[i][1] for i in ids),
            "median_tokens_per_run": float(np.median([sum(tok[i]) for i in ids])),
            "gpu_hours": wall * sum(dur[i] for i in ids) / sum(dur.values()) / 3600}
res["oracle_classes"] = {c: sum(oracle["labels"][w] == c for w in common) for c in OA.CLASSES}

OUT.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT / "result.json", "w"), indent=1, default=int)
print(json.dumps(res, indent=1, default=int))
