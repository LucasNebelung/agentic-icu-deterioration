#!/usr/bin/env python
"""Information parity, LightGBM -> agent: is every input of the model's four calls in the text the agent's tools print?

    agent/.venv-wfdb/bin/python agent/tools/lgbm_input_parity_check.py [--patients 60]

Agent B reads the model's call for the window ending at t and its calls for the three half hours before (t-30, t-60,
t-90). For each of the four call times c, the inputs that reach back in time are compared with what the agent's tools
print at t (2026-12-03):

* monitor minutes: the model's 60 minutes before c (monitor_features, raw lags) against the agent's minute block in
  Vitals (150 minutes before t), value by value;
* ventilator and oxygen: every row the model's 24-hour features at c use (build_chartvitals.py rules: stored by c,
  charted in (c-24 h, c], valid range) against the table in RespiratorySupport (the stay so far since 2026-12-06; 26 h before);
* temperature: the same rows against the Vitals flowsheet (one point per 15 minutes: a row counts as shown when its
  quarter hour shows its value; a second reading in the same quarter hour is printed beside it);
* vasopressors: every administration the model's dose features at c read (running at c or c-30, or within the 6 h
  before c) against CurrentTherapy's entries (since 2026-12-03 the whole stay so far).

Labels are never read. Windows: the official validation patients (agent validation first), each labelled window.
Writes counts only (no patient values) to agent/checks/lgbm_parity/report.json and report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
sys.path.insert(0, str(PORT / "src"))
sys.path.insert(0, str(ROOT / "oracle" / "src"))

import mimic_fetch as fetch  # noqa: E402
import mimic_tool_execs as execs  # noqa: E402
import status_assessment as status  # noqa: E402
from icu_gold import monitor_data as md  # noqa: E402
from icu_gold import monitor_features as mf  # noqa: E402
from icu_gold import monitor_view as mv  # noqa: E402
from mimic_clock import tasked_clock  # noqa: E402
from mimic_source import MimicSource  # noqa: E402
import os

PQ = Path(os.environ.get("MIMIC3_PARQUET_DIR") or "~/!Developing_Code/Datasets/mimic-iii_parquet").expanduser()
OUT = PORT / "checks" / "lgbm_parity"
CALLS = (0, 30, 60, 90)
#: build_chartvitals.py: items, valid ranges (outside -> not used by the model)
VENT = {224685: (10, 3000), 224686: (10, 3000), 224687: (0.1, 60), 224689: (0, 80), 224690: (0, 80),
        224695: (0, 100), 224696: (0, 100), 224697: (0, 60), 224700: (0, 50), 220339: (0, 50), 224684: (10, 3000),
        224688: (0, 80), 224701: (0, 60), 223835: (21, 100), 223834: (0, 80), 227287: (0, 80)}
TEMP_F, TEMP_C = 223761, 223762
PRESSORS = {221906, 221289, 221749, 221662, 222315}


def chart_rows(con, stay, intime):
    ids = ",".join(map(str, [*VENT, TEMP_F, TEMP_C]))
    ev = con.execute(f"""SELECT itemid, charttime, storetime, valuenum FROM '{PQ / 'CHARTEVENTS.parquet'}'
        WHERE icustay_id = {stay} AND itemid IN ({ids}) AND valuenum IS NOT NULL AND (error IS NULL OR error = 0)""").df()
    if ev.empty:
        return ev
    ev["charttime"] = pd.to_datetime(ev.charttime)
    ev["storetime"] = pd.to_datetime(ev.storetime).fillna(ev.charttime)
    ev["ch"] = (ev.charttime - intime).dt.total_seconds() / 60
    ev["av"] = (ev[["charttime", "storetime"]].max(axis=1) - intime).dt.total_seconds() / 60
    v = ev.valuenum.astype(float)
    f = ev.itemid.eq(TEMP_F)
    v[f] = (v[f] - 32.0) * 5.0 / 9.0
    fio2 = ev.itemid.eq(223835) & v.between(0.21, 1.0)
    v[fio2] = v[fio2] * 100.0
    ev["v"] = v
    keep = pd.Series(True, index=ev.index)
    for item, (lo, hi) in VENT.items():
        keep &= ~(ev.itemid.eq(item) & ~ev.v.between(lo, hi))
    keep &= ~(ev.itemid.isin([TEMP_F, TEMP_C]) & ~ev.v.between(30, 42))
    return ev[keep]


def pressor_rows(con, stay, intime):
    r = con.execute(f"""SELECT itemid, starttime, endtime, storetime, amount, statusdescription, cancelreason
        FROM '{PQ / 'INPUTEVENTS_MV.parquet'}' WHERE icustay_id = {stay}
        AND itemid IN ({','.join(map(str, PRESSORS))})""").df()
    if r.empty:
        return r
    r = r[(r.statusdescription != "Rewritten") & (r.cancelreason.fillna(0) == 0)].copy()
    r["a"] = (pd.to_datetime(r.starttime) - intime).dt.total_seconds() / 60
    r["b"] = (pd.to_datetime(r.endtime) - intime).dt.total_seconds() / 60
    return r[(r.b - r.a > 1) & ~(pd.to_numeric(r.amount, errors="coerce") <= 0)]


def check_window(src, con, stay_id, t, tally):
    stay = src.load_stay(stay_id)
    intime = pd.Timestamp(stay.intime)
    clock = tasked_clock(stay_id, stay.intime, t, mode=status.STATUS_MODE, grace=status.STATUS_GRACE)
    # monitor: the agent's minute block at t
    text, _ = execs.monitor_text(stay, clock)
    parsed = mf.parse(text)
    minutes = md.load_minutes(stay_id, build_if_missing=False)
    if minutes is not None and not minutes.empty and parsed.raw:
        chart = stay.chart
        rh = md.rhythm_rows(chart[chart["itemid"].astype("Int64") == md.RHYTHM_ITEMID], stay.intime) \
            if chart is not None and not chart.empty else None
        start = t - mv.RAW_MINUTES
        for back in CALLS:
            c = t - back
            x, _ = mf.features_at(minutes, rh, c, check=False)
            for ch in mf.RAW:
                shown = parsed.raw.get(ch)
                for k in range(mf.RAW_LAGS):
                    want = x[mf.INDEX[f"mon_raw_{ch}_lag{k}"]]
                    if want != want:
                        continue
                    tally["monitor_values"] += 1
                    m = c - 1 - k
                    got = shown[m - start] if shown is not None and 0 <= m - start < len(shown) else None
                    if got is None or got != got or abs(got - want) > 1e-6:
                        tally["monitor_missing"] += 1
    # ventilator, oxygen, temperature: rows the model uses at each call time
    ev = chart_rows(con, stay_id, intime)
    table = fetch.fetch_ventilator_table(stay, clock)
    shown_vent = {(r["minute"], i, v) for r in table["rows"] for i, vals in r["values"].items() for v in vals}
    series = fetch.fetch_vital_series(stay, clock, 15)
    temp = (series.get("series") or {}).get("Temperature")
    grid = series.get("grid") or []
    temp_at = {g: v for g, v in zip(grid, temp["values"])} if temp else {}
    seen_rows = set()
    for back in CALLS:
        c = t - back
        used = ev[(ev.av <= c) & (ev.ch <= c) & (ev.ch > c - 24 * 60)] if len(ev) else ev
        for r in used.itertuples():
            key = (r.itemid, round(r.ch, 3), round(r.v, 4))
            if key in seen_rows:
                continue
            seen_rows.add(key)
            if r.itemid in (TEMP_F, TEMP_C):
                tally["temperature_rows"] += 1
                got = temp_at.get(int(r.ch // 15) * 15)
                got = got if isinstance(got, list) else [] if got is None else [got]
                if not any(abs(g - r.v) <= 0.011 for g in got):
                    tally["temperature_not_shown"] += 1
                continue
            tally["ventilator_rows"] += 1
            if (int(round(r.ch)), int(r.itemid), round(float(r.v), 2)) not in shown_vent:
                tally["ventilator_not_shown"] += 1
    # vasopressors
    pr = pressor_rows(con, stay_id, intime)
    if len(pr):
        therapy = fetch.fetch_current_therapy(stay, clock)
        listed = therapy.get("infusions") or []
        starts = {int(e["offset"]) for e in listed}
        seen = set()
        for back in CALLS:
            c = t - back
            for r in pr.itertuples():
                running = any(r.a <= s < r.b for s in (c, c - 30))
                in_6h = r.a <= c and r.b > c - 360
                if not (running or in_6h) or (r.a, r.itemid) in seen:
                    continue
                seen.add((r.a, r.itemid))
                tally["vasopressor_rows"] += 1
                if not any(abs(s - r.a) <= 1 for s in starts):
                    tally["vasopressor_not_shown"] += 1
    if clock.audit()["violations"]:
        tally["boundary_violations"] += len(clock.audit()["violations"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=60, help="validation patients, in draw order")
    args = ap.parse_args()
    man = json.loads((ROOT / "oracle/runs/official_v2_val/manifest.json").read_text())["patients"][:args.patients]
    src, con = MimicSource(), duckdb.connect()
    tally = {k: 0 for k in ("windows", "monitor_values", "monitor_missing", "ventilator_rows", "ventilator_not_shown",
                            "temperature_rows", "temperature_not_shown", "vasopressor_rows", "vasopressor_not_shown",
                            "boundary_violations")}
    t0 = time.time()
    for n, p in enumerate(man, 1):
        for t in p["window_ends_min"]:
            check_window(src, con, int(p["icustay_id"]), int(t), tally)
            tally["windows"] += 1
        if n % 10 == 0:
            print(f"{n}/{len(man)} patients, {time.time() - t0:.0f}s", flush=True)
    report = {"checked": datetime.now().isoformat(timespec="seconds"), "patients": len(man),
              "calls_per_window": len(CALLS), "minute_block": mv.RAW_MINUTES, **tally}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    lines = ["# LightGBM -> agent input parity", "",
             f"{report['checked']}: {len(man)} validation patients, {tally['windows']} windows, the model's call at t "
             "and its three calls before (t-30, t-60, t-90).", "",
             "| input | used by the model | not in the agent's text |", "|---|---|---|",
             f"| monitor minutes (Vitals, {mv.RAW_MINUTES}-minute block) | {tally['monitor_values']:,} | "
             f"{tally['monitor_missing']:,} |",
             f"| ventilator and oxygen rows (RespiratorySupport table, stay so far) | {tally['ventilator_rows']:,} | "
             f"{tally['ventilator_not_shown']:,} |",
             f"| temperature rows (Vitals flowsheet, 15 min) | {tally['temperature_rows']:,} | "
             f"{tally['temperature_not_shown']:,} |",
             f"| vasopressor administrations (CurrentTherapy, whole stay) | {tally['vasopressor_rows']:,} | "
             f"{tally['vasopressor_not_shown']:,} |", "",
             f"Boundary violations while checking: {tally['boundary_violations']}."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
