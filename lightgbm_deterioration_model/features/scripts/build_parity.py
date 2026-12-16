"""Parity block: the LightGBM model's monitor and ECG inputs, computed from the agent's own Vitals text.

    EWS_DIR=lightgbm_deterioration_model/features/work_official_v1 python lightgbm_deterioration_model/features/scripts/build_parity.py

Replaces the circEWS, raw-minute and ECG blocks of the EWS builders (build_circews.py, build_raw.py, build_ecg.py) for
the information-parity model (2026-11-27 / 2026-12-02; the planning note PLAN_PARITY.md step 7): for every grid row of
the work dir (icustay_id, t_h) the agent's monitor text at t is built, parsed back and condensed
(``oracle/src/icu_gold/monitor_features.py``). Every window is checked: the parsed numbers must equal the view they
were printed from; a single mismatch stops the build.

Reads the minute tables (``oracle/runs/monitor_minutes``, build them first with oracle/bin/build_monitor_minutes.py)
and CHARTEVENTS 220048 (the nurse-charted rhythm). Writes ``parity_X.npy`` (float32, rows = grid rows),
``parity_cols.parquet`` and ``parity_meta.json`` into the work dir. Patient-level output: never in git.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "oracle" / "src"))
from icu_gold import monitor_data as md  # noqa: E402
from icu_gold import monitor_features as mf  # noqa: E402

PQ = Path(os.environ.get("MIMIC3_PARQUET_DIR", Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"))
WORK = Path(os.environ["EWS_DIR"])
WORKERS = int(os.environ.get("PARITY_WORKERS", "6"))


def one_stay(args):
    stay, rows, ends, rhythm = args
    minutes = md.load_minutes(stay, build_if_missing=False)
    X = np.full((len(rows), len(mf.NAMES)), np.nan, dtype=np.float32)
    bad = []
    for i, t in enumerate(ends):
        x, mism = mf.features_at(minutes, rhythm, int(t), check=True)
        X[i] = x
        bad += [(stay, int(t), m) for m in mism]
    return rows, X, bad


def main():
    G = pd.read_parquet(WORK / "grid.parquet").reset_index(drop=True)
    G["end_min"] = (G.t_h * 60).round().astype(int)
    assert np.allclose(G.t_h * 60, G.end_min), "grid times must be whole minutes"
    stays = sorted(G.icustay_id.astype(int).unique().tolist())
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.register("s", pd.DataFrame({"icustay_id": stays}))
    chart = con.execute(f"""SELECT c.icustay_id, c.itemid, c.charttime, c.storetime, c.value, c.error
        FROM '{PQ / 'CHARTEVENTS.parquet'}' c JOIN s USING (icustay_id) WHERE c.itemid = {md.RHYTHM_ITEMID}""").df()
    intime = con.execute(f"SELECT icustay_id, intime FROM '{PQ / 'ICUSTAYS.parquet'}' JOIN s USING (icustay_id)"
                         ).df().set_index("icustay_id").intime
    by_stay = {s: g for s, g in chart.groupby("icustay_id")}
    jobs = []
    for stay, g in G.groupby("icustay_id"):
        rh = md.rhythm_rows(by_stay.get(stay, chart.iloc[0:0]), intime[stay])
        jobs.append((int(stay), g.index.to_numpy(), g.end_min.to_numpy(), rh))
    X = np.full((len(G), len(mf.NAMES)), np.nan, dtype=np.float32)
    bad, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for k, (rows, Xs, b) in enumerate(pool.map(one_stay, jobs, chunksize=4)):
            X[rows] = Xs
            bad += b
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(jobs)} stays, {time.time() - t0:.0f}s", flush=True)
    if bad:
        print(f"{len(bad)} round-trip mismatches, e.g. {bad[:5]}", file=sys.stderr)
        sys.exit(1)
    np.save(WORK / "parity_X.npy", X)
    pd.DataFrame({"feature": mf.NAMES}).to_parquet(WORK / "parity_cols.parquet")
    meta = {"version": mf.VERSION, "hours_back": mf.HOURS_BACK, "detail_half_hours": mf.DETAIL,
            "horizons_h": list(mf.HORIZONS), "features": len(mf.NAMES), "rows": int(len(G)), "stays": len(stays),
            "round_trip_checked": int(len(G)), "round_trip_mismatches": 0,
            "non_nan_share": float(np.isfinite(X).mean()), "built": datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0)}
    (WORK / "parity_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
