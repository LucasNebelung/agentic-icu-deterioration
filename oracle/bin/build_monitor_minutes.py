#!/usr/bin/env python
"""Write the monitor minute tables (``icu_gold.monitor_data``): the single source of every monitor number that the
agent, the Oracle and the LightGBM model read (information parity, 2026-11-27; the planning note PLAN_PARITY.md step 1).

    agent/.venv-wfdb/bin/python oracle/bin/build_monitor_minutes.py --runs official_v1_val oracle_validation_v5_gemini38flex
    agent/.venv-wfdb/bin/python oracle/bin/build_monitor_minutes.py --stays <icustay_id> [<icustay_id> ...]
    agent/.venv-wfdb/bin/python oracle/bin/build_monitor_minutes.py --pool          # every eligible stay

Needs the ``wfdb`` package (the agent's venv has it). Output: ``oracle/runs/monitor_minutes/<icustay_id>.parquet``
(index = minute since ICU admission; patient-level, never in git) and ``index.json`` (records and channels per stay).
The rules are documented in ``icu_gold/monitor_data.py``.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "oracle" / "src"))
from icu_gold import monitor_data as md  # noqa: E402


def stays_from_runs(names):
    out = set()
    for name in names:
        manifest = ROOT / "oracle" / "runs" / name / "manifest.json"
        out |= {int(p["icustay_id"]) for p in json.loads(manifest.read_text())["patients"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stays", nargs="*", type=int, default=[])
    ap.add_argument("--runs", nargs="*", default=[], help="oracle/runs/<name> with a manifest.json")
    ap.add_argument("--pool", action="store_true", help="every stay of oracle/runs/pool_eligible_v7.parquet")
    ap.add_argument("--force", action="store_true", help="rebuild stays that already have a file")
    args = ap.parse_args()
    stays = set(args.stays) | stays_from_runs(args.runs)
    if args.pool:
        stays |= set(pd.read_parquet(ROOT / "oracle/runs/pool_eligible_v7.parquet").icustay_id.astype(int))
    records = md.all_records()
    md.MINUTES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = md.MINUTES_DIR / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    done = 0
    for stay in sorted(stays):
        path = md.MINUTES_DIR / f"{stay}.parquet"
        if path.exists() and not args.force:
            continue
        m, used = md.minutes_for_stay(records[records.icustay_id == stay])
        if m is None:
            index[str(stay)] = {"minutes": 0, "records": used}
            continue
        m.to_parquet(path)
        index[str(stay)] = {"minutes": int(m["HR"].notna().sum()), "first": int(m.index.min()),
                            "last": int(m.index.max()), "records": used,
                            "channels": [c for c in md.COLUMNS if m[c].notna().any()]}
        done += 1
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
    print(f"{done} stays written to {md.MINUTES_DIR} ({len(stays)} asked)", file=sys.stderr)


if __name__ == "__main__":
    main()
