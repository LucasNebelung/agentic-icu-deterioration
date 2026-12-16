"""Monitor coverage per 30-minute window - what the oracle Oracle may label.

Usage: EWS_DIR=work_full build_monitor_coverage.py

For every panel stay and every contiguous 30-minute window [start, end) from ICU
admission (the Oracle's RealICU grid, stopping at the earlier of death and ICU
discharge), counts how many of its 30 minutes carry any of the 11 monitor channels,
and how many carry heart rate.

Why from raw_X and not from the record list
-------------------------------------------
A record's existence is not data: a header can span hours of disconnected channels,
which build_grid blanks. Record overlap therefore overstates coverage.

Reconstruction
--------------
Grid row t holds lags 0..1439 = minutes t-L0-1439..t-L0 (build_raw.py), where
L0 = raw_meta.json's lag0_minutes_before_t: 1 since 2026-09-29, 0 for older matrices. Lags 0..59 of the
hourly rows tile the stay; each stay's first row also supplies everything back to
minute 0. build_grid drops a row only when its whole 24 h lookback is empty, so a
minute no row reaches is genuinely empty - except past the last hour the grid loop
can reach, floor(min(los, death)). Windows ending after that minute are written with
measurable=False rather than as unmonitored.

Writes <EWS_DIR>/monitor_windows.parquet:
  icustay_id, end_min, monitored_min (0-30), hr_min (0-30), measurable
"""
import json, os, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
SCR = Path(os.environ.get("EWS_DIR") or HERE.parent / "work_full")
COHORT = HERE.parent / "cohort"
LB, N_VITALS, STEP, WIN = 1440, 11, 60, 30
CHUNK = 10000

t0 = time.time()
say = lambda *a: print(*a, f"({time.time() - t0:.0f}s)", flush=True)

G = pd.read_parquet(SCR / "grid.parquet", columns=["icustay_id", "t_h"]).reset_index(drop=True)
X = np.load(SCR / "raw_X.npy", mmap_mode="r")
# Which minute lag 0 is: build_raw.py writes it since 2026-09-29; older matrices read minute t.
META = SCR / "raw_meta.json"
L0 = json.loads(META.read_text())["lag0_minutes_before_t"] if META.exists() else 0
assert X.shape == (len(G), N_VITALS * LB)
same = G.icustay_id.values[1:] == G.icustay_id.values[:-1]
step = np.diff(G.t_h.values)[same]
assert (step >= 1).all() and np.allclose(step, np.round(step)), "whole hours, increasing within a stay"
assert G.icustay_id.nunique() == (~same).sum() + 1, "each stay's rows are contiguous in the file"

# Every stay of this work dir's cohort gets windows, including stays without a single grid
# row (all empty). The cohort is the work dir's, not all of panel_onsets: since 2026-09-25
# the new stays are built in their own dir (work_add), and a stay another dir holds would
# otherwise come out here as unmonitored.
P = pd.read_parquet(COHORT / "panel_onsets.parquet", columns=["icustay_id", "los_h", "death_h"])
P = P[P.icustay_id.isin(pd.read_parquet(SCR / "cohort_cont_selected.parquet").icustay_id)]
P["end_h"] = np.where(P.death_h.notna() & (P.death_h < P.los_h), P.death_h, P.los_h)
P["n_min"] = np.floor(P.end_h * 60).astype(int).clip(lower=0)
P["reach_min"] = np.where(P.end_h >= 4, np.floor(P.end_h).astype(int) * 60, -1)
P = P.reset_index(drop=True)
code = pd.Series(np.arange(len(P)), index=P.icustay_id)
offset = np.concatenate([[0], np.cumsum(P.n_min.values + 1)])
ANY = np.zeros(offset[-1], dtype=bool)
HR = np.zeros(offset[-1], dtype=bool)
say(f"{len(P):,} panel stays, {len(G):,} grid rows, {offset[-1]:,} stay-minutes")


def scatter(stay_codes, minutes, any_, hr):
    ok = (minutes >= 0) & (minutes <= P.n_min.values[stay_codes])
    flat = offset[stay_codes[ok]] + minutes[ok]
    ANY[flat[any_[ok]]] = True
    HR[flat[hr[ok]]] = True


g_code = code.reindex(G.icustay_id.values).values
assert not np.isnan(g_code).any(), "a grid stay missing from panel_onsets"
g_code = g_code.astype(int)
t_min = np.round(G.t_h.values * 60).astype(int)
lags = np.arange(STEP)
for s0 in range(0, len(G), CHUNK):
    s1 = min(len(G), s0 + CHUNK)
    S = np.stack([np.asarray(X[s0:s1, v * LB: v * LB + STEP]) for v in range(N_VITALS)], 1)
    fin = np.isfinite(S)                                    # (n, 11, 60)
    mins = t_min[s0:s1, None] - L0 - lags[None, :]
    codes = np.repeat(g_code[s0:s1, None], STEP, 1)
    scatter(codes.ravel(), mins.ravel(), fin.any(1).ravel(), fin[:, 0].ravel())
    if (s0 // CHUNK) % 10 == 0:
        say(f"  rows {s1:,}/{len(G):,}")

first = np.flatnonzero(np.r_[True, G.icustay_id.values[1:] != G.icustay_id.values[:-1]])
for r in first:                                            # back to minute 0 of the stay
    k = np.arange(STEP, min(LB, t_min[r] - L0 + 1))
    if not len(k):
        continue
    row = np.asarray(X[r]).reshape(N_VITALS, LB)[:, k]
    fin = np.isfinite(row)
    scatter(np.full(len(k), g_code[r]), t_min[r] - L0 - k, fin.any(0), fin[0])
say(f"filled; {ANY.mean() * 100:.1f}% of stay-minutes carry a monitor channel")

out = []
for i, (stay, n_min, reach) in enumerate(zip(P.icustay_id.values, P.n_min.values, P.reach_min.values)):
    ends = np.arange(WIN, n_min + 1, WIN)
    if not len(ends):
        continue
    a = np.add.reduceat(ANY[offset[i]: offset[i] + n_min + 1].astype(np.int16), ends - WIN)
    h = np.add.reduceat(HR[offset[i]: offset[i] + n_min + 1].astype(np.int16), ends - WIN)
    # reduceat sums to the next index; the last window runs to the array end, so recount it
    last = slice(offset[i] + ends[-1] - WIN, offset[i] + ends[-1])
    a[-1], h[-1] = ANY[last].sum(), HR[last].sum()
    out.append(pd.DataFrame({"icustay_id": stay, "end_min": ends, "monitored_min": a.astype(np.int16),
                             "hr_min": h.astype(np.int16), "measurable": ends <= reach}))
W = pd.concat(out, ignore_index=True)

# Self-check: brute-force recount of random windows straight from raw_X rows.
rng = np.random.default_rng(0)
by_stay = {s: idx for s, idx in G.groupby("icustay_id").indices.items()}
checked = 0
for j in rng.choice(np.flatnonzero(W.measurable.values), 300, replace=False):
    s, e = W.icustay_id.iat[j], W.end_min.iat[j]
    want = set(range(e - WIN, e))
    got = set()
    for r in by_stay.get(s, []):
        lo, hi = t_min[r] - LB + 1, t_min[r]
        if hi < e - WIN or lo > e - 1:
            continue
        row = np.asarray(X[r]).reshape(N_VITALS, LB)
        for m in want:
            if lo <= m <= hi and np.isfinite(row[:, t_min[r] - m]).any():
                got.add(m)
    assert len(got) == W.monitored_min.iat[j], (s, e, len(got), W.monitored_min.iat[j])
    checked += 1
say(f"self-check: {checked} random windows match a brute-force recount")

W.to_parquet(SCR / "monitor_windows.parquet")
m = W[W.measurable]
say(f"wrote monitor_windows.parquet: {len(W):,} windows over {W.icustay_id.nunique():,} stays; "
    f"{(~W.measurable).sum():,} unmeasurable tail windows")
print("monitored minutes per measurable window (share of windows):")
print((pd.cut(m.monitored_min, [-1, 0, 5, 14, 24, 29, 30]).value_counts(normalize=True).sort_index() * 100)
      .round(1).to_string())
