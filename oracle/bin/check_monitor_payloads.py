#!/usr/bin/env python
"""Every patient of every official v2 set: does its payload carry the monitor (summary lines and the raw minute block
of each labelled window with HR/SpO2/BP values)? Reads payloads only, never a label. Exit 1 if any does not.

    python oracle/bin/check_monitor_payloads.py                       # the official v2 sets + the physician set
    python oracle/bin/check_monitor_payloads.py official_v2_test_agent

Added 2026-12-08: the first build of test p101-p300 went out without the monitor (no minute tables for those stays;
monitor_data.load_minutes builds a missing one only where wfdb is installed, else returns None silently). Every
official window is drawn as monitored (>= 15 of 30 minutes), so a window without a minute block is a build fault."""
import json, os, sys
from pathlib import Path
RUNS = Path(__file__).resolve().parents[1] / "runs"
bad = 0
sets = sys.argv[1:] or ["official_v2_train", "official_v2_val", "official_v2_test_agent", "official_v2_test_agent_retest",
                        "oracle_validation_v6_test_retest"]
for name in sets:
    mf = RUNS / name / "manifest.json"
    if not mf.exists():
        print(f"{name}: no manifest"); continue
    pats = json.loads(mf.read_text())["patients"]
    no_mon, no_raw_win, n_win, no_table = [], 0, 0, 0
    for p in pats:
        pay = json.loads((RUNS / name / p["alias"] / "payload.json").read_text()) if (RUNS / name / p["alias"] / "payload.json").exists() else None
        if pay is None:
            continue
        if not os.path.exists(RUNS / "monitor_minutes" / f"{int(p['icustay_id'])}.parquet"):
            no_table += 1
        mon = pay.get("monitor") or []
        if not any(("HR " in m["text"]) or ("SpO2 " in m["text"]) for m in mon):
            no_mon.append(p["alias"])
        raw = {r["window_id"]: r["text"] for r in (pay.get("monitor_raw") or [])}
        for w in pay["windows"]:
            n_win += 1
            t = raw.get(w["window_id"], "")
            if not any(k in t for k in ("HR:", "SpO2:", "ABP", "NBP")):
                no_raw_win += 1
    bad += len(no_mon) + no_raw_win
    print(f"{name:34s} patients {len(pats):4d} | without monitor summary {len(no_mon):3d} | windows {n_win:4d}, "
          f"without raw minute block {no_raw_win:3d} | stays without minute table now {no_table}"
          + (f" | e.g. {no_mon[:4]}" if no_mon else ""))
sys.exit(1 if bad else 0)
