"""The LightGBM deterioration model's monitor and ECG inputs, computed from the agent's own text.

Information parity (2026-11-27 and 2026-12-02; the planning note PLAN_PARITY.md step 7): the model may read nothing the
agent could not read. Its monitor and ECG features are therefore not computed from the minute table directly but from
the text of the agent's ``Vitals`` tool at the window end t:

1. :func:`view_at` builds the view exactly as ``agent/src/mimic_tool_execs.monitor_text`` does (minutes m < t, the
   half hours of the last 24 h from the first monitored half hour on, the ECG lines, the raw minutes before t,
   the nurse-charted rhythm available before t);
2. :func:`monitor_view.render` writes the agent's words;
3. :func:`parse` reads the numbers back from those words;
4. :func:`condense` turns the parsed numbers into the fixed feature vector :data:`NAMES`.

:func:`check_round_trip` compares the parsed numbers with the view behind the text, so a feature can only hold what the
text shows (the arterial line's systolic and diastolic range, for example, is not shown and is not a feature).

Blocks (819 features):
* ``mon_raw_<ch>_lag<k>``: every minute of the last hour, lag 0 = minute t-1 (7 channels x 60), the last 60 of the
  150 minutes the text shows (the agent sees the minutes of the model's three earlier calls too, 2026-12-03);
* ``mon_hh<j>_<field>``: the window's half hour (j = 0) and the seven before it, field by field as the vital-sign line
  shows them (8 x 24);
* ``mon_<H>h_*``: the half-hour lines of the last 4, 12 and 24 h condensed: per channel the median of the medians, the
  lowest and highest value shown, the trend of the medians per hour and the number of half hours, plus the minutes
  outside the normal ranges and the monitored minutes (3 x 41);
* ``mon_cuff_*``: the cuff readings the text lists (8);
* ``ecg_hh<j>_*``, ``ecg_<H>h_*``, ``ecg_rhythm_*``: the ECG lines likewise (8 x 7 + 3 x 5 + 5).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import monitor_data as md
from . import monitor_view as mv

#: v2 (2026-12-03): built from the text with minute blocks of 150 minutes; the features are v1's, but cuff readings
#: listed in the longer block now count (mon_cuff_*).
VERSION = "monitor-features-v2"
#: The half hours the features read: the last 24 h of the agent's Vitals text at t (until status-v20 its default
#: view; since 2026-12-03 the agent sees the whole stay so far, so this block is a part of what it reads).
HOURS_BACK = 24
HALF = mv.HALF
#: Half hours read one by one: the window and the seven before it (4 h).
DETAIL = 8
HORIZONS = (4, 12, 24)
RAW = ("HR", "SBP", "DBP", "MAP", "CVP", "SPO2", "RESP")
#: Minutes the model reads one by one: the last hour before t (the text shows monitor_view.RAW_MINUTES = 150).
RAW_LAGS = 60
HH_FIELDS = ("monitored", "HR_med", "HR_min", "HR_max", "HR_below", "HR_above", "art",
             "SBP_med", "DBP_med", "MAP_med", "MAP_min", "MAP_max", "MAP_below",
             "CVP_med", "CVP_min", "CVP_max", "SPO2_med", "SPO2_min", "SPO2_max", "SPO2_below",
             "RESP_med", "RESP_min", "RESP_max", "RESP_above")
#: Channels whose line shows the half hour's lowest and highest minute; for SBP and DBP the line shows the median only.
RANGED = ("HR", "MAP", "CVP", "SPO2", "RESP")
OUTSIDE = ("HR_below", "HR_above", "MAP_below", "SPO2_below", "RESP_above")
H_STATS = ("med", "low", "high", "slope", "n")
CUFF = ("last_sys", "last_dia", "last_mean", "last_age", "n_4h", "mean_low_4h", "mean_low_24h", "sys_low_24h")
ECG_FIELDS = ("irregular", "pvc_mean", "pvc_max", "svpb_mean", "svpb_max", "st_mm", "st_paced")
ECG_H = ("irregular_mean", "pvc_max", "svpb_max", "st_absmax", "paced_share")
RHYTHM = ("sinus", "af_flutter", "paced", "other", "age")


def names() -> list[str]:
    out = [f"mon_raw_{ch}_lag{k}" for ch in RAW for k in range(RAW_LAGS)]
    out += [f"mon_hh{j}_{f}" for j in range(DETAIL) for f in HH_FIELDS]
    for h in HORIZONS:
        out += [f"mon_{h}h_{ch}_{s}" for ch in RAW for s in H_STATS]
        out += [f"mon_{h}h_{o}" for o in OUTSIDE] + [f"mon_{h}h_monitored"]
    out += [f"mon_cuff_{c}" for c in CUFF]
    out += [f"ecg_hh{j}_{f}" for j in range(DETAIL) for f in ECG_FIELDS]
    out += [f"ecg_{h}h_{s}" for h in HORIZONS for s in ECG_H]
    out += [f"ecg_rhythm_{r}" for r in RHYTHM]
    return out


NAMES = names()
INDEX = {n: i for i, n in enumerate(NAMES)}
NAN = float("nan")


# ------------------------------------------------------------------------------------------------------------------
# 1 · the view the agent reads at t
# ------------------------------------------------------------------------------------------------------------------

def view_at(minutes: Optional[pd.DataFrame], rhythm: Optional[pd.DataFrame], t: int,
            hours_back: int = HOURS_BACK) -> Optional[mv.MonitorView]:
    """The view of ``mimic_tool_execs.monitor_text`` at t, or None where the agent reads "no bedside monitor record"."""
    t = int(t)
    if minutes is None or minutes.empty or not (minutes.index < t).any():
        return None
    seen = minutes[minutes.index < t]
    vit = seen[[c for c in md.VITALS if c in seen]].notna().any(axis=1)
    first = int(vit[vit].index.min()) if vit.any() else t - 30
    start = max(t - int(hours_back) * 60, (first // 30) * 30)
    return mv.build(seen, start, t, rhythm=rhythm, raw_ends=[t], rhythm_cutoff=t)


# ------------------------------------------------------------------------------------------------------------------
# 2 · the agent's words back into numbers
# ------------------------------------------------------------------------------------------------------------------

_T = r"-?\d+:\d\d"
_N = r"-?\d+(?:\.\d+)?"
_SPAN = re.compile(rf"^({_T})-({_T}) \| (.*)$")
_RANGE = re.compile(rf"^(?P<ch>HR|CVP|SpO2|RR) (?P<med>{_N}) \((?P<lo>{_N})-(?P<hi>{_N})\)(?P<rest>.*)$")
_ART = re.compile(rf"^BP arterial (?P<s>{_N}|-)/(?P<d>{_N}|-) \((?P<m>{_N}|-)\), MAP (?P<lo>{_N}|-)-(?P<hi>{_N}|-)"
                  r"(?P<rest>.*)$")
_OUT = re.compile(r", (\d+) min (below|above) \d+")
_CUFF_ITEM = re.compile(rf"^({_T}) ({_N}|-)/({_N}|-) \(({_N}|-)\)( below 65)?$")
_RHYTHM = re.compile(rf"^rhythm (?P<v>.+) \(charted (?P<t>{_T})\)$")
_IRREG = re.compile(rf"^irregular (?P<v>{_N}) %$")
_ECT = re.compile(rf"^(?P<k>PVC|SVPB) (?P<m>{_N})/min \(max (?P<x>{_N})\)$")
_ST = re.compile(r"^largest ST (?P<v>[+-]\d+\.\d+) mm \(lead (?P<l>[^)]+)\)$")
_RAW_HEAD = re.compile(rf"^Every minute ({_T})-({_T}) \(oldest first, blocks of 10 minutes\)(: no monitor recording)?$")
_RAW_LINE = re.compile(r"^(HR|BP arterial systolic|BP arterial diastolic|MAP arterial|CVP|SpO2|RR): (.*)$")
_RAW_KEY = {"HR": "HR", "BP arterial systolic": "SBP", "BP arterial diastolic": "DBP", "MAP arterial": "MAP",
            "CVP": "CVP", "SpO2": "SPO2", "RR": "RESP"}
_RANGE_KEY = {"HR": "HR", "CVP": "CVP", "SpO2": "SPO2", "RR": "RESP"}
#: the side(s) each ranged channel's line reports (monitor_view.LIMITS): absent text = 0 minutes outside
_SIDES = {"HR": ("below", "above"), "SPO2": ("below",), "RESP": ("above",), "CVP": ()}


def minute_of(clock: str) -> int:
    sign = -1 if clock.startswith("-") else 1
    h, m = clock.lstrip("-").split(":")
    return sign * (int(h) * 60 + int(m))


def _f(x: str) -> float:
    return NAN if x == "-" else float(x)


@dataclass
class Parsed:
    """The numbers of one Vitals monitor text. Half hours and ECG rows are keyed by the half hour's start minute."""
    half_hours: dict = field(default_factory=dict)
    ecg: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)              # channel -> 60 floats, oldest first
    raw_end: Optional[int] = None
    cuff: dict = field(default_factory=dict)             # minute -> (sys, dia, mean)


def _vital(rest: str, cuff: dict) -> dict:
    row: dict = {}
    if rest == "no monitor recording":
        return {"monitored": 0}
    for part in rest.split(" | "):
        if part.startswith("monitored "):
            row["monitored"] = int(part.split()[1])
            continue
        m = _RANGE.match(part)
        if m:
            ch = _RANGE_KEY[m["ch"]]
            row[f"{ch}_med"], row[f"{ch}_min"], row[f"{ch}_max"] = float(m["med"]), float(m["lo"]), float(m["hi"])
            for side in _SIDES[ch]:
                row[f"{ch}_{side}"] = 0
            for n, side in _OUT.findall(m["rest"]):
                row[f"{ch}_{side}"] = int(n)
            if _OUT.sub("", m["rest"]):
                raise ValueError(f"unread text after {ch}: {m['rest']!r}")
            continue
        m = _ART.match(part)
        if m:
            row["art"] = 1
            row["SBP_med"], row["DBP_med"], row["MAP_med"] = _f(m["s"]), _f(m["d"]), _f(m["m"])
            row["MAP_min"], row["MAP_max"] = _f(m["lo"]), _f(m["hi"])
            row["MAP_below"] = 0
            for n, side in _OUT.findall(m["rest"]):
                row["MAP_below"] = int(n)
            if _OUT.sub("", m["rest"]):
                raise ValueError(f"unread text after the arterial pressure: {m['rest']!r}")
            continue
        if part == "BP cuff: no new reading":
            row["art"] = 0
            continue
        if part.startswith("BP cuff "):
            row["art"] = 0
            for item in part[len("BP cuff "):].split("; "):
                c = _CUFF_ITEM.match(item)
                if not c:
                    raise ValueError(f"unread cuff reading {item!r}")
                cuff[minute_of(c[1])] = (_f(c[2]), _f(c[3]), _f(c[4]))
            continue
        raise ValueError(f"unread part of a vital-sign line: {part!r}")
    return row


def _ecg(rest: str) -> dict:
    row: dict = {}
    for part in rest.split(" | "):
        m = _RHYTHM.match(part)
        if m:
            row["rhythm"], row["rhythm_minute"] = m["v"], minute_of(m["t"])
            continue
        m = _IRREG.match(part)
        if m:
            row["irregular"] = float(m["v"])
            continue
        m = _ECT.match(part)
        if m:
            k = m["k"].lower()
            row[f"{k}_mean"], row[f"{k}_max"] = float(m["m"]), float(m["x"])
            continue
        if part == "ST " + mv.PACED_MARK:
            row["st_paced"] = 1
            continue
        m = _ST.match(part)
        if m:
            row["st_mm"], row["st_lead"], row["st_paced"] = float(m["v"]), m["l"], 0
            continue
        raise ValueError(f"unread part of an ECG line: {part!r}")
    return row


def parse(text: str) -> Parsed:
    """The numbers of a :func:`monitor_view.render` text (the agent's Vitals monitor part)."""
    out = Parsed()
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _SPAN.match(line)
        if m:
            a, b, rest = minute_of(m[1]), minute_of(m[2]), m[3]
            if rest.startswith("ECG: "):
                out.ecg[a] = _ecg(rest[len("ECG: "):])
            elif rest == "no monitor recording":
                for s in range(a, b, HALF):                  # collapsed gaps span several half hours
                    out.half_hours[s] = {"monitored": 0}
            else:
                out.half_hours[a] = _vital(rest, out.cuff)
            i += 1
            continue
        m = _RAW_HEAD.match(line)
        if m:
            out.raw_end = minute_of(m[2])
            i += 1
            if m[3]:
                continue
            while i < len(lines):
                r = _RAW_LINE.match(lines[i])
                if r:
                    values = [_f(v) for block in r[2].split(" | ") for v in block.split(" ")]
                    if len(values) != mv.RAW_MINUTES:
                        raise ValueError(f"{len(values)} raw minutes for {r[1]}")
                    out.raw[_RAW_KEY[r[1]]] = values
                    i += 1
                    continue
                if lines[i].startswith("BP cuff: "):
                    for item in lines[i][len("BP cuff: "):].split("; "):
                        c = _CUFF_ITEM.match(item)
                        if not c:
                            raise ValueError(f"unread cuff reading {item!r}")
                        out.cuff[minute_of(c[1])] = (_f(c[2]), _f(c[3]), _f(c[4]))
                    i += 1
                    continue
                break
            continue
        i += 1                                                # header, admission clock, blank lines
    return out


# ------------------------------------------------------------------------------------------------------------------
# 3 · the parsed numbers condensed into the feature vector
# ------------------------------------------------------------------------------------------------------------------

def _rhythm_class(text: str) -> str:
    if re.search(r"pac(ed|ing)", text, re.I):
        return "paced"
    if re.match(r"^(AF|A Flut)\b", text) or re.search(r"atrial (fibrillation|flutter)", text, re.I):
        return "af_flutter"
    if re.match(r"^(SR|ST|SB|SA|1st AV|RBBB|LBBB)\b", text):
        return "sinus"
    return "other"


def _slope_per_hour(starts, values) -> float:
    ok = [(s, v) for s, v in zip(starts, values) if v == v]
    if len(ok) < 3:
        return NAN
    x = np.array([s for s, _ in ok], float) / 60.0
    y = np.array([v for _, v in ok], float)
    if np.ptp(x) == 0:
        return NAN
    return float(np.polyfit(x, y, 1)[0])


def _agg(values, how):
    v = [x for x in values if x == x]
    if not v:
        return NAN
    return float({"median": np.median, "min": np.min, "max": np.max, "mean": np.mean, "sum": np.sum}[how](v))


def condense(p: Parsed, t: int) -> np.ndarray:
    t = int(t)
    x = np.full(len(NAMES), np.nan, dtype=np.float64)

    def put(name, value):
        x[INDEX[name]] = NAN if value is None else value

    # raw minutes of the last hour
    if p.raw_end == t:
        for ch, values in p.raw.items():
            for k in range(RAW_LAGS):                         # values oldest first: lag 0 = minute t-1
                put(f"mon_raw_{ch}_lag{k}", values[len(values) - 1 - k])
    # the window and the seven half hours before it
    for j in range(DETAIL):
        row = p.half_hours.get(t - HALF * (j + 1))
        if row is None:
            continue
        for f in HH_FIELDS:
            if f in row:
                put(f"mon_hh{j}_{f}", float(row[f]))
    # horizons
    for h in HORIZONS:
        rows = [(a, r) for a, r in sorted(p.half_hours.items()) if a >= t - h * 60]
        for ch in RAW:
            meds = [r.get(f"{ch}_med", NAN) for _, r in rows]
            if ch in RANGED:
                low = [r.get(f"{ch}_min", NAN) for _, r in rows]
                high = [r.get(f"{ch}_max", NAN) for _, r in rows]
            else:
                low = high = meds
            n = sum(1 for v in meds if v == v)
            put(f"mon_{h}h_{ch}_med", _agg(meds, "median"))
            put(f"mon_{h}h_{ch}_low", _agg(low, "min"))
            put(f"mon_{h}h_{ch}_high", _agg(high, "max"))
            put(f"mon_{h}h_{ch}_slope", _slope_per_hour([a for a, _ in rows], meds))
            put(f"mon_{h}h_{ch}_n", float(n) if rows else NAN)
        for o in OUTSIDE:
            put(f"mon_{h}h_{o}", _agg([r.get(o, NAN) for _, r in rows], "sum"))
        put(f"mon_{h}h_monitored", _agg([r.get("monitored", NAN) for _, r in rows], "sum"))
    # cuff readings the text lists
    if p.cuff:
        cuff = sorted(p.cuff.items())
        last_m, (s, d, mean) = cuff[-1]
        put("mon_cuff_last_sys", s); put("mon_cuff_last_dia", d); put("mon_cuff_last_mean", mean)
        put("mon_cuff_last_age", float(t - last_m))
        put("mon_cuff_n_4h", float(sum(1 for m, _ in cuff if m >= t - 240)))
        put("mon_cuff_mean_low_4h", _agg([v[2] for m, v in cuff if m >= t - 240], "min"))
        put("mon_cuff_mean_low_24h", _agg([v[2] for m, v in cuff if m >= t - 1440], "min"))
        put("mon_cuff_sys_low_24h", _agg([v[0] for m, v in cuff if m >= t - 1440], "min"))
    # ECG lines
    for j in range(DETAIL):
        row = p.ecg.get(t - HALF * (j + 1))
        if row is None:
            continue
        for f in ECG_FIELDS:
            if f in row:
                put(f"ecg_hh{j}_{f}", float(row[f]))
    for h in HORIZONS:
        rows = [r for a, r in sorted(p.ecg.items()) if a >= t - h * 60]
        put(f"ecg_{h}h_irregular_mean", _agg([r.get("irregular", NAN) for r in rows], "mean"))
        put(f"ecg_{h}h_pvc_max", _agg([r.get("pvc_max", NAN) for r in rows], "max"))
        put(f"ecg_{h}h_svpb_max", _agg([r.get("svpb_max", NAN) for r in rows], "max"))
        st = [r["st_mm"] for r in rows if "st_mm" in r]
        put(f"ecg_{h}h_st_absmax", max(st, key=abs) if st else NAN)
        put(f"ecg_{h}h_paced_share", _agg([r.get("st_paced", NAN) for r in rows], "mean"))
    with_rhythm = [r for _, r in sorted(p.ecg.items()) if "rhythm" in r]
    if with_rhythm:
        r = with_rhythm[-1]
        cls = _rhythm_class(r["rhythm"])
        for c in ("sinus", "af_flutter", "paced", "other"):
            put(f"ecg_rhythm_{c}", 1.0 if c == cls else 0.0)
        put("ecg_rhythm_age", float(t - r["rhythm_minute"]))
    return x


def features_at(minutes: Optional[pd.DataFrame], rhythm: Optional[pd.DataFrame], t: int,
                check: bool = False) -> tuple[np.ndarray, list]:
    """(feature vector, round-trip mismatches) at window end t. All-NaN where the agent reads no monitor record."""
    view = view_at(minutes, rhythm, t)
    if view is None:
        return np.full(len(NAMES), np.nan), []
    text = mv.render(view, raw_end=int(t))
    p = parse(text)
    return condense(p, t), (check_round_trip(view, p, t) if check else [])


# ------------------------------------------------------------------------------------------------------------------
# 4 · round trip: the parsed numbers against the view behind the text
# ------------------------------------------------------------------------------------------------------------------

def _same(a, b) -> bool:
    a = NAN if a is None else float(a)
    b = NAN if b is None else float(b)
    return (a != a and b != b) or abs(a - b) < 1e-9


def check_round_trip(view: mv.MonitorView, p: Parsed, t: int) -> list:
    """Every number the features use, compared with the view it was printed from. Returns the mismatches."""
    bad = []
    for r in view.half_hours.to_dict("records"):
        a, got = int(r["start"]), p.half_hours.get(int(r["start"]))
        if got is None:
            bad.append((a, "half hour missing"))
            continue
        if not r["monitored"]:
            if got.get("monitored") != 0:
                bad.append((a, "monitored", 0, got.get("monitored")))
            continue
        want = {"monitored": r["monitored"]}
        for ch in ("HR", "CVP", "SPO2", "RESP"):
            if mv._has(r.get(f"{ch}_med")):
                want.update({f"{ch}_med": r[f"{ch}_med"], f"{ch}_min": r[f"{ch}_min"], f"{ch}_max": r[f"{ch}_max"]})
                for side in _SIDES[ch]:
                    v = r.get(f"{ch}_{side}")
                    want[f"{ch}_{side}"] = int(v) if mv._has(v) else 0
        if r.get("bp_source") == "arterial":
            want.update({"art": 1, "SBP_med": r.get("SBP_med"), "DBP_med": r.get("DBP_med"), "MAP_med": r["MAP_med"],
                         "MAP_min": r["MAP_min"], "MAP_max": r["MAP_max"],
                         "MAP_below": int(r["MAP_below"]) if mv._has(r.get("MAP_below")) else 0})
        elif r.get("bp_source") == "cuff":
            want["art"] = 0
        for k, v in want.items():
            if not _same(v, got.get(k)):
                bad.append((a, k, v, got.get(k)))
        extra = set(got) - set(want)
        if extra:
            bad.append((a, "fields the view does not hold", sorted(extra)))
    for e in view.ecg.to_dict("records"):
        a, got = int(e["start"]), p.ecg.get(int(e["start"]), {})
        want = {}
        if mv._has(e.get("rhythm")) and mv._has(e.get("rhythm_minute")):
            want.update({"rhythm": e["rhythm"], "rhythm_minute": int(e["rhythm_minute"])})
        if mv._has(e.get("irregular_pct_mean")):
            want["irregular"] = e["irregular_pct_mean"]
        for k in ("pvc", "svpb"):
            if mv._has(e.get(f"{k}_mean")):
                want.update({f"{k}_mean": e[f"{k}_mean"], f"{k}_max": e[f"{k}_max"]})
        if mv._has(e.get("paced")) and e.get("paced") and e.get("st_available"):
            want["st_paced"] = 1
        elif mv._has(e.get("st_mm")):
            want.update({"st_mm": round(float(e["st_mm"]), 2), "st_lead": e["st_lead"], "st_paced": 0})
        for k, v in want.items():
            ok = (v == got.get(k)) if isinstance(v, str) else _same(v, got.get(k))
            if not ok:
                bad.append((a, "ecg " + k, v, got.get(k)))
        extra = set(got) - set(want)
        if extra:
            bad.append((a, "ecg fields the view does not hold", sorted(extra)))
    blk = view.raw.get(int(t))
    if blk is not None and not blk.empty and blk.notna().sum().sum():
        for c in blk.columns:
            values = blk[c].to_numpy()
            got = p.raw.get(c)
            if got is None or not all(_same(v, g) for v, g in zip(values, got)):
                bad.append((t, f"raw {c}"))
    # cuff readings: listed in a half hour without an arterial line, and in the raw block of the last hour
    art = {int(r["start"]) for r in view.half_hours.to_dict("records") if r.get("bp_source") == "arterial"}
    for c in view.cuff.itertuples():
        a = (int(c.minute) // HALF) * HALF
        shown = (a in p.half_hours and a not in art and int(c.minute) >= int(view.half_hours["start"].min())) \
            or int(c.minute) >= t - mv.RAW_MINUTES
        if not shown or int(c.minute) >= t:
            continue
        got = p.cuff.get(int(c.minute))
        if got is None or not all(_same(v, g) for v, g in zip((round(c.sys) if c.sys == c.sys else NAN,
                                                                   round(c.dia) if c.dia == c.dia else NAN,
                                                                   round(c.mean) if c.mean == c.mean else NAN), got)):
            bad.append((int(c.minute), "cuff", (c.sys, c.dia, c.mean), got))
    return bad
