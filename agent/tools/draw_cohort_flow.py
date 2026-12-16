"""Write Cohort_And_Split_Flow.drawio - the cohort funnel, in patients and half hours.

    python3 agent/tools/draw_cohort_flow.py [out.drawio]

Every count in the funnel is computed from the data at run time. Numbers that depend on the
oracle screen of the patients added on 2026-09-25 (FIDDLE dropped) read "pending" until
oracle/runs/pool_eligible_v7.parquet exists; rerun this script then (run_add_stays.sh
does). The "labelled so far" lines are typed in below - update them as labelling proceeds.
No PNG: there is no draw.io CLI here; export from draw.io.
"""
import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "oracle/src"))
from icu_gold import extract as ex  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "agent/Cohort_And_Split_Flow.drawio"
EWS = ROOT / "lightgbm_deterioration_model/features"
GOLD = ROOT / "oracle"

# ---------------------------------------------------------------- counts
con = ex.connect()
ex._note_counts(con)
q = lambda s: con.execute(s).fetchone()                                   # noqa: E731
N = {}
N["all"] = q("SELECT count(*), count(DISTINCT subject_id) FROM ICUSTAYS")
N["dbs"] = dict(con.execute("SELECT dbsource, count(*) FROM ICUSTAYS GROUP BY 1").fetchall())
N["mv"] = q("SELECT count(*), count(DISTINCT subject_id) FROM ICUSTAYS WHERE dbsource='metavision'")
m = pd.read_parquet(EWS / "cohort/matched_records.parquet")
st = m.groupby(["icustay_id", "subject_id"]).agg(first_h=("start_vs_intime_h", "min"),
                                                  los_h=("los_h", "max")).reset_index()
N["matched"] = (len(st), st.subject_id.nunique())
late, short = st.first_h > 4, st.los_h < 8
N["late"], N["short"] = int(late.sum()), int((~late & short).sum())
panel = pd.read_parquet(EWS / "cohort/panel_onsets.parquet")
N["panel"] = (len(panel), panel.subject_id.nunique())
assert N["panel"] == (int((~late & ~short).sum()), st[~late & ~short].subject_id.nunique())
df = con.execute("""SELECT o.*, s.intime, p.dob, nc.discharge_summaries FROM onsets o
    JOIN ICUSTAYS s USING (icustay_id) JOIN PATIENTS p ON p.subject_id = o.subject_id
    JOIN nc ON nc.icustay_id = o.icustay_id""").df()
con.register("df", df)
rules = [("ICU stay over 120 h", "los_h BETWEEN 4 AND 120"),
         ("not the only ICU stay of its admission",
          "hadm_id IN (SELECT hadm_id FROM ICUSTAYS GROUP BY 1 HAVING count(*) = 1)"),
         ("age outside 18–89", "datediff('day', dob, intime) / 365.2425 BETWEEN 18 AND 89"),
         ("no discharge summary", "discharge_summaries >= 1")]
cond, prev, steps = [], len(df), []
for label, c in rules:
    cond.append(c)
    n = q(f"SELECT count(*), count(DISTINCT subject_id) FROM df WHERE {' AND '.join(cond)}")
    steps.append((label, prev - n[0]))
    prev = n[0]
N["rules_out"] = sum(k for _, k in steps)
cond, prev_p, steps_p = [], df.subject_id.nunique(), []
for label, c in rules:
    cond.append(c)
    n_p = q(f"SELECT count(DISTINCT subject_id) FROM df WHERE {' AND '.join(cond)}")[0]
    steps_p.append((label, prev_p - n_p))
    prev_p = n_p
N["frame_stays"], N["frame_pts"] = n
import os
TAG = os.environ.get("POOL_TAG", "_v7")          # POOL_TAG="" previews layout on the old pool
PENDING = not (GOLD / f"runs/pool_eligible{TAG}.parquet").exists()
if PENDING:      # the screen of the new patients has not run yet: every number below it is left open
    pool = None
    for k in ("fail", "unverifiable", "few", "pool"):
        N[k] = None
else:
    screen = pd.read_parquet(GOLD / f"runs/pool_clock_screen{TAG}.parquet")
    pool = pd.read_parquet(GOLD / f"runs/pool_eligible{TAG}.parquet")
    if TAG:
        assert len(screen) == N["frame_pts"], (len(screen), N["frame_pts"])
    N["fail"] = int(screen.verdict.eq("fail").sum())
    N["unverifiable"] = int(screen.verdict.eq("unverifiable").sum())
    N["few"] = len(screen) - len(pool) - N["fail"] - N["unverifiable"]
    N["pool"] = len(pool)
labelled = {"train": "54 patients · 1,147 half hours (11 labelled at every half hour)",
            "val": "none",
            "test": "72 patients · 708 half hours"}
oracle_check = "8 patients · 40 half hours"
print(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in N.items()}, indent=1))

f = lambda n: "pending" if n is None else f"{n:,}"                        # noqa: E731
BIG = 'font-size:15px'
GREY = 'font-size:11px;color:#555555'

# ---------------------------------------------------------------- styles
MAIN = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fontSize=13;fillColor=#f5f5f5;strokeColor=#999999;verticalAlign=middle;"
KEY = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fontSize=13;fillColor=#d5e8d4;strokeColor=#82b366;verticalAlign=middle;strokeWidth=2;"
EXC = "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fontSize=11;fillColor=#ffffff;strokeColor=#b0b0b0;dashed=1;align=left;spacingLeft=12;spacingRight=8;verticalAlign=middle;"
ARROW = "endArrow=block;html=1;strokeColor=#666666;strokeWidth=2;endFill=1;rounded=0;"
DASH = "endArrow=block;html=1;strokeColor=#999999;strokeWidth=1;endFill=1;rounded=0;dashed=1;"
TEXT_H = "text;html=1;whiteSpace=wrap;fontSize=13;align=left;verticalAlign=middle;fontStyle=1;"
TEXT_S = "text;html=1;whiteSpace=wrap;fontSize=12;align=left;verticalAlign=top;fontColor=#555555;"
SPLIT = {"train": "fillColor=#dae8fc;strokeColor=#6c8ebf;", "val": "fillColor=#fff2cc;strokeColor=#d6b656;",
         "test": "fillColor=#f8cecc;strokeColor=#b85450;"}
BOX = "rounded=0;whiteSpace=wrap;html=1;fontSize=12;verticalAlign=middle;"

cells = []


def vertex(cid, value, style, x, y, w, h):
    cells.append(f'<mxCell id="{cid}" value="{html.escape(value, quote=True)}" style="{style}" '
                 f'parent="1" vertex="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
                 f'as="geometry" /></mxCell>')


def edge(cid, style, p0, p1):
    cells.append(f'<mxCell id="{cid}" value="" style="{style}" parent="1" edge="1">'
                 f'<mxGeometry relative="1" as="geometry"><mxPoint x="{p0[0]}" y="{p0[1]}" '
                 f'as="sourcePoint" /><mxPoint x="{p1[0]}" y="{p1[1]}" as="targetPoint" />'
                 f'</mxGeometry></mxCell>')


def two(label, a, b, sub=None):
    s = f"<b>{label}</b><br><b style=\"{BIG}\">{a}</b> · <b style=\"{BIG}\">{b}</b>"
    return s + (f"<br><span style=\"{GREY}\">{sub}</span>" if sub else "")


def exc(title, body):
    return f"<b>{title}</b><br><span style=\"{GREY}\">{body}</span>"


vertex("title", "Cohort and split<div>&nbsp;MIMIC-III · MetaVision · bedside monitor · oracle Oracle</div>",
       "text;html=1;whiteSpace=wrap;fontSize=22;align=left;verticalAlign=middle;fontStyle=1;", 40, 20, 900, 60)


cnt = lambda n, noun: f"{noun}: pending" if n is None else f"{n:,} {noun}"   # noqa: E731
P = lambda n: cnt(n, "patients")                                            # noqa: E731
lost = lambda a, b: None if a is None or b is None else a - b               # noqa: E731
died_n = lambda g: None if g is None else int(g.cell.str.startswith("D").sum())   # noqa: E731
cands = lambda g, cap=None: None if g is None else int(g.monitored_candidates.clip(upper=cap).sum())  # noqa: E731


def box(label, main, sub=None):
    s = f"<b>{label}</b><br><b style=\"{BIG}\">{main}</b>"
    return s + (f"<br><span style=\"{GREY}\">{sub}</span>" if sub else "")


cand_all, sel_all = cands(pool), cands(pool, 10)
funnel = [
    ("src", box("MIMIC-III v1.4 — every ICU admission", P(N["all"][1])), 62, MAIN,
     ("exc1", exc(f"Excluded — CareVue era only · {P(lost(N['all'][1], N['mv'][1]))}",
                  "Only MetaVision (2008–2012) records infusions with start times and rates, and bedside "
                  "procedures."), 62)),
    ("mv", box("MetaVision era", P(N["mv"][1])), 62, MAIN,
     ("exc2", exc(f"Excluded — no bedside monitor record · {P(lost(N['mv'][1], N['matched'][1]))}",
                  "No numerics record of the MIMIC-III Waveform Database Matched Subset starts between "
                  "6 h before ICU admission and ICU discharge."), 76)),
    ("wf", box("+ BEDSIDE MONITOR RECORD", P(N["matched"][1])), 62, MAIN,
     ("exc3", exc(f"Excluded — monitor starts late or stay too short · "
                  f"{P(lost(N['matched'][1], N['panel'][1]))}",
                  "first record more than 4 h after ICU admission, or ICU stay under 8 h"), 62)),
    ("usable", box("MONITOR COHORT", P(N["panel"][1]),
                   "one-minute vital signs from the first 4 h of the ICU stay onwards"), 76, MAIN,
     ("exc4", exc(f"Excluded — outside the Oracle's stay rules · {P(lost(N['panel'][1], N['frame_pts']))}",
                  " · ".join(f"{label}: {f(k)}" for label, k in steps_p)
                  + " (applied in this order). RealICU's stay rules; the 120 h cap keeps the whole stay "
                    "within one prompt."), 96)),
    ("frame", box("ORACLE FRAME", P(N["frame_pts"]), "one ICU stay per patient"), 76, MAIN,
     ("exc5", exc(f"Excluded — screens · {P(lost(N['frame_pts'], N['pool']))}",
                  f"monitor clock disagrees with the chart: {f(N['fail'])} · agreement not checkable: "
                  f"{f(N['unverifiable'])} · fewer than 5 monitored candidate half hours: {f(N['few'])}"), 76)),
    ("oracle", box("ELIGIBLE FOR ORACLE LABELS", P(N["pool"]),
                   f"{cnt(died_n(pool), 'died in the ICU')} · labelling order balanced by outcome × "
                   f"ICU stay under / over 96 h"), 84, KEY, None),
    ("win", box("WINDOW DISCRETIZATION — 30-min windows, 2-h stride",
                cnt(cand_all, "candidate half hours"),
                "monitored only: ≥ 15 of the 30 minutes carry a bedside-monitor channel"), 76, MAIN, None),
    ("sel", box("WINDOW SELECTION — action density", cnt(sel_all, "half hours"),
                "~10 per patient: 8 with the most drug or procedure events, 2 without any"), 76, MAIN, None),
]

X, W, CX, EX, EW = 500, 470, 735, 1010, 410
y = 100
prev_bottom = None
for i, (cid, value, h, style, exclusion) in enumerate(funnel):
    if prev_bottom is not None:
        edge(f"a{i}", ARROW, (CX, prev_bottom), (CX, y))
    vertex(cid, value, style, X, y, W, h)
    prev_bottom = y + h
    if exclusion:
        eid, evalue, eh = exclusion
        ey = prev_bottom + 14
        vertex(eid, evalue, EXC, EX, ey, EW, eh)
        edge(f"b{i}", DASH, (CX, ey + eh / 2), (EX, ey + eh / 2))
        y = prev_bottom + eh + 28
    else:
        y = prev_bottom + 40
last_bottom = prev_bottom

# key, beside the eligible box
kx, ky = 1054, 0
for cid, value, h, style, exclusion in funnel:
    pass
oracle_y = [c for c in cells if 'id="oracle"' in c][0]
import re
ky = float(re.search(r'y="([\d.]+)"', oracle_y.split("mxGeometry")[1]).group(1)) + 20
vertex("lg_t", "<b>Key</b>", "text;html=1;fontSize=11;align=left;verticalAlign=middle;", kx, ky, 60, 20)
for j, (name, style) in enumerate([("train", SPLIT["train"]), ("validate", SPLIT["val"]), ("test", SPLIT["test"])]):
    vertex(f"lg{j + 1}", name, BOX + style, kx + 98 * j, ky + 22, 90, 24)
vertex("lg4", "excluded", "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fontSize=11;fillColor=#ffffff;"
       "strokeColor=#b0b0b0;dashed=1;", kx + 294, ky + 22, 90, 24)

# partition
py = last_bottom + 48
edge("a_part", ARROW, (CX, last_bottom), (CX, py))
vertex("phead", "The partition is drawn once, on <span style=\"font-family:monospace\">subject_id</span>, "
       "and shared by every task", TEXT_H, 300, py, 1060, 22)
vertex("psub", "mimic3-benchmarks' published split where it covers a patient (test set, and its validation "
       "fold where published); otherwise a seeded hash at the same 15% test rate, with validation carved from "
       "train. A patient is on the same side for the Oracle, the LightGBM student, the agent and the reader study.",
       TEXT_S, 300, py + 22, 1060, 36)
widths = {"train": 500, "val": 270, "test": 290}
xs = {"train": 300, "val": 800, "test": 1070}
names = {"train": "TRAIN", "val": "VALIDATE", "test": "TEST · held out"}
by = py + 64
for s in ("train", "val", "test"):
    g = None if pool is None else pool[pool.split == s]
    n, sel = (None if g is None else len(g)), cands(g, 10)
    sep = "<br>"
    value = (f"<b>{names[s]}</b><br><b style=\"{BIG}\">{P(n)}</b>{sep}{cnt(sel, 'half hours selected')}"
             f"<br><span style=\"{GREY}\">{cnt(died_n(g), 'died in the ICU')}{sep}"
             f"Oracle-labelled so far: {labelled[s]}</span>")
    vertex(f"p_{s}", value, BOX + SPLIT[s], xs[s], by, widths[s], 112)

# use
uy = by + 112 + 40
vertex("thead", "What each part is for", TEXT_H, 300, uy, 1060, 22)
uses = {
    "train": "The Oracle's labels train the LightGBM student on the patient's overall status (improving / "
             "stable / deteriorating) from one-minute vital signs: the vitals model the agent may consult "
             "in arm B.",
    "val": "Model selection for the student.",
    "test": f"Agent arms A and B · reader study: two case sets · physicians' check of the Oracle: "
            f"{oracle_check} · disjoint patients",
}
for s in ("train", "val", "test"):
    vertex(f"u_{s}", f"<span style=\"font-size:11px\">{uses[s]}</span>",
           BOX + SPLIT[s] + "align=left;spacingLeft=8;spacingRight=6;", xs[s], uy + 28, widths[s], 84)
page_h = uy + 28 + 84 + 40

xml = (f'<mxfile host="65bd71144e"><diagram id="mimic3-cohort" name="Cohort and split">'
       f'<mxGraphModel dx="917" dy="845" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
       f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="1460" pageHeight="{int(page_h)}" '
       f'background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0" /><mxCell id="1" parent="0" />'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>\n")
OUT.write_text(xml)
print("wrote", OUT, "page height", int(page_h))
