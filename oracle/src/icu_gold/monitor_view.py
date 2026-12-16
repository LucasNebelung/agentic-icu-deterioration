"""The bedside monitor as the agent and the Oracle read it, and as the LightGBM model is built from it.

Information parity (2026-11-27; the planning note PLAN_PARITY.md): one minute table per stay
(``oracle/bin/build_monitor_minutes.py``), one condensation of it (this module), one wording. The agent's ``Vitals``
tool prints :func:`render` for the stay up to t; the Oracle payload carries the same lines for the whole stay; the
LightGBM parity features are computed from the numbers of :class:`MonitorView` - the display-rounded values, so the
model reads nothing that is not in the text.

Per half hour [a, a+30) two lines:
* vital signs: heart rate, blood pressure (arterial line: systolic/diastolic (mean) and the MAP range; otherwise the
  cuff readings taken in that half hour - the monitor holds a cuff value until the next reading, so held minutes are
  not new measurements), CVP where recorded, SpO2, respiratory rate; median (lowest-highest) and the minutes outside
  the study's limits (heart rate 60-100/min, MAP at least 65 mmHg, SpO2 at least 94 %, respiratory rate up to 25/min);
* ECG: the rhythm last charted by the nurse (CHARTEVENTS 220048) with its time, the monitor's irregular-rhythm share,
  ventricular and supraventricular ectopic beats per minute, and the largest ST deviation (lead median over the half
  hour) with its lead - "not assessable (paced rhythm)" when the charted rhythm is paced or most beats are paced.
Plus the raw minutes of the last two and a half hours (for the agent before t, for the Oracle before each labelled
window end): the minutes the LightGBM model reads for its call at t (the last hour) and for its calls of the three
half hours before (2026-12-03; one hour until then).

Pure pandas; no file or database access here, so the three readers cannot drift apart.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

VERSION = "monitor-view-v1"
HALF = 30
#: Normal ranges (2026-11-27): minutes outside are counted per half hour.
LIMITS = {"HR": (60, 100), "MAP": (65, None), "SPO2": (94, None), "RESP": (None, 25)}
ST_LEADS = ("ST_I", "ST_II", "ST_III", "ST_V", "ST_aVR", "ST_aVL", "ST_aVF", "ST_MCL")
#: Minutes of a raw block: 150 since 2026-12-03 (was 60). LightGBM reads the last 60 before each of its four calls
#: (t, t-30, t-60, t-90), so the agent and the Oracle see every minute those calls read (monitor_features.RAW_LAGS).
RAW_MINUTES = 150
#: ST is not interpretable under ventricular pacing (clinical confirmation open since 2026-11-27).
PACED_MARK = "not assessable (paced rhythm)"
PACED_SHARE = 50.0


def clock(minute: float) -> str:
    """Minutes since ICU admission as [-]hh:mm (negative before the unit door)."""
    m = int(minute)
    sign = "-" if m < 0 else ""
    m = abs(m)
    return f"{sign}{m // 60:02d}:{m % 60:02d}"


def _num(x) -> Optional[int]:
    return None if x is None or not np.isfinite(x) else int(round(float(x)))


def _stats(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return None
    return _num(s.median()), _num(s.min()), _num(s.max())


def _outside(s: pd.Series, lo, hi) -> tuple[int, int]:
    s = s.dropna().round()
    below = int((s < lo).sum()) if lo is not None else 0
    above = int((s > hi).sum()) if hi is not None else 0
    return below, above


def cuff_readings(minutes: pd.DataFrame) -> pd.DataFrame:
    """The cuff measurements: minutes where the held NBP triple changes (the first value counts as a reading)."""
    cols = [c for c in ("NBPS", "NBPD", "NBPM") if c in minutes]
    if not cols:
        return pd.DataFrame(columns=["minute", "sys", "dia", "mean"])
    nbp = minutes[cols].dropna(how="all").round()
    if nbp.empty:
        return pd.DataFrame(columns=["minute", "sys", "dia", "mean"])
    changed = nbp.ne(nbp.shift()).any(axis=1)
    idx = nbp.index[changed].to_numpy()
    if len(idx) == 0:
        return pd.DataFrame(columns=["minute", "sys", "dia", "mean"])
    # The three values of one cuff measurement can arrive a minute or two apart (mean first, then systolic and
    # diastolic): changes within 2 minutes are one reading, read at its last minute, timed at its first.
    groups, current = [], [idx[0]]
    for m in idx[1:]:
        if m - current[-1] <= 2:
            current.append(m)
        else:
            groups.append(current); current = [m]
    groups.append(current)
    rows = [(int(g[0]), *nbp.loc[g[-1]].reindex(["NBPS", "NBPD", "NBPM"]).to_numpy()) for g in groups]
    return pd.DataFrame(rows, columns=["minute", "sys", "dia", "mean"])


def _is_paced(rhythm_text: Optional[str], paced_pct: Optional[float]) -> bool:
    if rhythm_text and re.search(r"pac(ed|ing)", rhythm_text, re.I):
        return True
    return paced_pct is not None and np.isfinite(paced_pct) and paced_pct >= PACED_SHARE


@dataclass
class MonitorView:
    """The numbers behind the text, display-rounded. ``half_hours`` and ``ecg`` have one row per half hour."""
    half_hours: pd.DataFrame
    ecg: pd.DataFrame
    cuff: pd.DataFrame
    raw: dict = field(default_factory=dict)          # raw block end minute -> DataFrame of minutes
    admission_clock: Optional[str] = None             # ICU admission, clock time of day (hh:mm)
    first_monitored: Optional[int] = None


def build(minutes: pd.DataFrame, start: int, end: int, rhythm: Optional[pd.DataFrame] = None,
          raw_ends=(), admission_clock: Optional[str] = None, rhythm_cutoff: Optional[int] = None) -> MonitorView:
    """Condense the minute table to half hours [a, a+30) for a from ``start`` (rounded down to a half hour) to ``end``.

    ``minutes``: index = minute since ICU admission, columns as build_monitor_minutes.COLUMNS. The caller cuts it to
    what the reader may see (the agent: minutes < t). ``rhythm``: CHARTEVENTS 220048 rows with columns ``minute``
    (charted), ``available`` (later of charted and stored) and ``value``; ``rhythm_cutoff`` keeps only rows available
    before it (the agent's t; None for the Oracle's hindsight). ``raw_ends``: end minutes of raw blocks
    (:data:`RAW_MINUTES` long).
    """
    m = minutes[(minutes.index >= start) & (minutes.index < end)] if len(minutes) else minutes
    vit = m.drop(columns=[c for c in m.columns if c.startswith("ST_") or c in
                          ("IRREG_PCT", "PVC_PM", "SVPB_PM", "PACED_PCT")], errors="ignore")
    monitored = vit.notna().any(axis=1) if len(vit.columns) else pd.Series(dtype=bool)
    first = int(monitored[monitored].index.min()) if monitored.any() else None
    # readings over everything the reader has up to ``end``, so a value held from before ``start`` is not a new one
    cuff = cuff_readings(minutes[minutes.index < end] if len(minutes) else minutes)
    rh = None
    if rhythm is not None and len(rhythm):
        rh = rhythm.sort_values("minute")
        if rhythm_cutoff is not None:
            rh = rh[rh.available < rhythm_cutoff]
    rows, erows = [], []
    a0 = (math.floor(start / HALF)) * HALF
    for a in range(a0, end, HALF):
        b = a + HALF
        w = m[(m.index >= a) & (m.index < b)]
        mon = int(monitored[(monitored.index >= a) & (monitored.index < b)].sum()) if len(monitored) else 0
        row = {"start": a, "end": b, "monitored": mon}
        for ch in ("HR", "SPO2", "RESP", "CVP"):
            st = _stats(w[ch]) if ch in w else None
            row.update({f"{ch}_med": st and st[0], f"{ch}_min": st and st[1], f"{ch}_max": st and st[2]})
            if ch in LIMITS and st:
                lo, hi = LIMITS[ch]
                row[f"{ch}_below"], row[f"{ch}_above"] = _outside(w[ch], lo, hi)
        art = "MAP" in w and w["MAP"].notna().any()
        row["bp_source"] = "arterial" if art else ("cuff" if any(c in w and w[c].notna().any()
                                                                 for c in ("NBPS", "NBPM")) else None)
        if art:
            for ch in ("SBP", "DBP", "MAP"):
                st = _stats(w[ch]) if ch in w else None
                row.update({f"{ch}_med": st and st[0], f"{ch}_min": st and st[1], f"{ch}_max": st and st[2]})
            row["MAP_below"], _ = _outside(w["MAP"], 65, None)
        rows.append(row)
        # ECG
        e = {"start": a, "end": b, "rhythm": None, "rhythm_minute": None}
        if rh is not None:
            last = rh[rh.minute < b]
            if len(last):
                e["rhythm"], e["rhythm_minute"] = str(last.value.iat[-1]), int(last.minute.iat[-1])
        for ch, key, digits in (("IRREG_PCT", "irregular_pct", 0), ("PVC_PM", "pvc", 1), ("SVPB_PM", "svpb", 1)):
            s = w[ch].dropna() if ch in w else pd.Series(dtype=float)
            if s.empty:
                e[f"{key}_mean"] = e[f"{key}_max"] = None
                continue
            e[f"{key}_mean"] = round(float(s.mean()), digits) if digits else _num(s.mean())
            e[f"{key}_max"] = _num(s.max())
        paced_pct = float(w["PACED_PCT"].median()) if "PACED_PCT" in w and w["PACED_PCT"].notna().any() else None
        e["paced"] = _is_paced(e["rhythm"], paced_pct)
        leads = {ld: float(w[ld].median()) for ld in ST_LEADS if ld in w and w[ld].notna().any()}
        if leads and not e["paced"]:
            ld = max(leads, key=lambda k: abs(leads[k]))
            e["st_lead"], e["st_mm"] = ld[3:], round(leads[ld], 2)
        else:
            e["st_lead"], e["st_mm"] = None, None
        e["st_available"] = bool(leads)
        erows.append(e)
    raw = {}
    for t in raw_ends:
        blk = minutes[(minutes.index >= t - RAW_MINUTES) & (minutes.index < t)]
        cols = [c for c in ("HR", "SBP", "DBP", "MAP", "CVP", "SPO2", "RESP") if c in blk and blk[c].notna().any()]
        raw[int(t)] = blk[cols].reindex(range(t - RAW_MINUTES, t)).round().astype("float32")
    return MonitorView(pd.DataFrame(rows), pd.DataFrame(erows), cuff, raw, admission_clock, first)


# ------------------------------------------------------------------------------------------------------------------
# Text
# ------------------------------------------------------------------------------------------------------------------

def _rng(r, ch):
    med = r.get(f"{ch}_med")
    if not _has(med):
        return None
    return f"{_int_or_num(med)} ({_int_or_num(r[f'{ch}_min'])}-{_int_or_num(r[f'{ch}_max'])})"


def _mins(n, word, limit):
    if n is None or (isinstance(n, float) and not np.isfinite(n)) or int(n) <= 0:
        return ""
    return f", {int(n)} min {word} {limit}"


def vital_line(r: dict, cuff: pd.DataFrame) -> str:
    span = f"{clock(r['start'])}-{clock(r['end'])}"
    if not r["monitored"]:
        return f"{span} | no monitor recording"
    parts = [span, f"monitored {r['monitored']} min"]
    hr = _rng(r, "HR")
    if hr:
        parts.append("HR " + hr + _mins(r.get("HR_below"), "below", 60) + _mins(r.get("HR_above"), "above", 100))
    if r.get("bp_source") == "arterial":
        bp = (f"BP arterial {_txt(r['SBP_med'])}/{_txt(r['DBP_med'])} ({_txt(r['MAP_med'])}), "
              f"MAP {_txt(r['MAP_min'])}-{_txt(r['MAP_max'])}")
        parts.append(bp + _mins(r.get("MAP_below"), "below", 65))
    else:
        rd = cuff[(cuff.minute >= r["start"]) & (cuff.minute < r["end"])]
        if len(rd):
            parts.append("BP cuff " + "; ".join(
                f"{clock(x.minute)} {_txt(x.sys)}/{_txt(x.dia)} ({_txt(x.mean)})"
                + (" below 65" if x.mean is not None and np.isfinite(x.mean) and x.mean < 65 else "")
                for x in rd.itertuples()))
        elif r.get("bp_source") == "cuff":
            parts.append("BP cuff: no new reading")
    cvp = _rng(r, "CVP")
    if cvp:
        parts.append("CVP " + cvp)
    sp = _rng(r, "SPO2")
    if sp:
        parts.append("SpO2 " + sp + _mins(r.get("SPO2_below"), "below", 94))
    rr = _rng(r, "RESP")
    if rr:
        parts.append("RR " + rr + _mins(r.get("RESP_above"), "above", 25))
    return " | ".join(parts)


def _txt(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else str(int(round(float(x))))


def _has(x) -> bool:
    """A value that is there: not None, not NaN (a DataFrame round trip turns None into NaN)."""
    return x is not None and not (isinstance(x, float) and not np.isfinite(x))


def _int_or_num(x):
    return int(x) if isinstance(x, float) and float(x).is_integer() else x


def ecg_line(e: dict) -> str:
    span = f"{clock(e['start'])}-{clock(e['end'])}"
    parts = []
    if _has(e.get("rhythm")) and _has(e.get("rhythm_minute")):
        parts.append(f"rhythm {e['rhythm']} (charted {clock(e['rhythm_minute'])})")
    if _has(e.get("irregular_pct_mean")):
        parts.append(f"irregular {_int_or_num(e['irregular_pct_mean'])} %")
    if _has(e.get("pvc_mean")):
        parts.append(f"PVC {e['pvc_mean']}/min (max {_int_or_num(e['pvc_max'])})")
    if _has(e.get("svpb_mean")):
        parts.append(f"SVPB {e['svpb_mean']}/min (max {_int_or_num(e['svpb_max'])})")
    if _has(e.get("paced")) and e.get("paced") and e.get("st_available"):
        parts.append("ST " + PACED_MARK)
    elif _has(e.get("st_mm")):
        parts.append(f"largest ST {e['st_mm']:+.2f} mm (lead {e['st_lead']})")
    if not parts:
        return f"{span} | ECG: -"
    return f"{span} | ECG: " + " | ".join(parts)


def raw_block(view: MonitorView, end: int) -> str:
    blk = view.raw.get(int(end))
    head = f"Every minute {clock(end - RAW_MINUTES)}-{clock(end)} (oldest first, blocks of 10 minutes)"
    if blk is None or blk.empty or blk.notna().sum().sum() == 0:
        return head + ": no monitor recording"
    names = {"HR": "HR", "SBP": "BP arterial systolic", "DBP": "BP arterial diastolic", "MAP": "MAP arterial",
             "CVP": "CVP", "SPO2": "SpO2", "RESP": "RR"}
    lines = [head]
    for c in blk.columns:
        v = blk[c].to_numpy()
        lines.append(f"{names[c]}: " + " | ".join(" ".join("-" if not np.isfinite(x) else str(int(x))
                                                             for x in v[i:i + 10]) for i in range(0, len(v), 10)))
    rd = view.cuff[(view.cuff.minute >= end - RAW_MINUTES) & (view.cuff.minute < end)]
    if len(rd):
        lines.append("BP cuff: " + "; ".join(f"{clock(x.minute)} {_txt(x.sys)}/{_txt(x.dia)} ({_txt(x.mean)})"
                                             for x in rd.itertuples()))
    return "\n".join(lines)


HEADER = ("Bedside monitor, per half hour since ICU admission (times = hours:minutes after ICU admission). "
          "Values: median (lowest-highest); minutes outside the normal range are counted (heart rate 60-100/min, "
          "MAP at least 65 mmHg, SpO2 at least 94 %, respiratory rate up to 25/min). Blood pressure from an arterial "
          "line as systolic/diastolic (mean) with the MAP range; without one, each cuff reading is listed (the monitor "
          "holds a cuff value until the next reading). ECG: rhythm as last charted by the nurse; the monitor's "
          "irregular-rhythm share, ventricular (PVC) and supraventricular (SVPB) ectopic beats per minute, mean (max), "
          "and the largest ST deviation of the half hour with its lead (+ = elevation).")


def collapse_gaps(lines: list[str]) -> list[str]:
    """Merge consecutive 'no monitor recording' half hours into one line."""
    out, gap = [], None
    for ln in lines:
        mt = re.match(r"(-?\d\d:\d\d)-(-?\d\d:\d\d) \| no monitor recording$", ln)
        if mt:
            gap = (gap[0] if gap else mt.group(1), mt.group(2))
            continue
        if gap:
            out.append(f"{gap[0]}-{gap[1]} | no monitor recording")
            gap = None
        out.append(ln)
    if gap:
        out.append(f"{gap[0]}-{gap[1]} | no monitor recording")
    return out


def half_hour_lines(view: MonitorView) -> list[tuple[int, int, str]]:
    """(start, end, text) per half hour: the vital line and, if any, the ECG line below it."""
    out = []
    ecg = {e["start"]: e for e in view.ecg.to_dict("records")} if len(view.ecg) else {}
    for r in view.half_hours.to_dict("records"):
        txt = vital_line(r, view.cuff)
        e = ecg.get(r["start"])
        if e is not None:
            el = ecg_line(e)
            if not el.endswith("ECG: -"):
                txt += "\n" + el
        out.append((int(r["start"]), int(r["end"]), txt))
    return out


def render(view: MonitorView, raw_end: Optional[int] = None) -> str:
    lines = [HEADER]
    if view.admission_clock:
        lines.append(f"ICU admission at {view.admission_clock} (clock time).")
    body = [t for _, _, t in half_hour_lines(view)]
    lines += collapse_gaps(body)
    if raw_end is not None:
        lines += ["", raw_block(view, raw_end)]
    return "\n".join(lines)
