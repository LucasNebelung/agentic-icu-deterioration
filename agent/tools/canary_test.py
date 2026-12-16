"""Canary test of the temporal boundary, on the v6 test windows: synthetic rows after the edge.

    python tools/canary_test.py              # all 708 windows of the 72 v6 test stays
    python tools/canary_test.py --n 20       # quick: a stratified subset of 20 stays
    python tools/canary_test.py --stays <icustay_id> --workers 1

``leakage_audit.py served`` checks real rows against the right clock, so it finds a reader
that filters on the wrong timestamp. It cannot find the other class: a reader that does not
filter at all, or filters wrongly - a missing code path, < for <=, a source or tool without a
clip, a feature or score that reads the whole stay. Real data rarely puts a row exactly where
such a reader breaks; a canary does. Every reader runs on each window in several versions of
the record, built in memory or in a temp dir, never in the MIMIC mirror:

  A   the record as it is
  B   + canaries after the edge: t+60 min, t+1 min, t+1 s, stored after it, results not back,
      date-only rows of the edge's own day, withheld note categories, the discharge letter's
      history, outcome columns, ground-truth tables, the monitor after t  -> must equal A
  C   + one positive control per source before the edge -> its marker must appear. Without it
      B proves nothing, so a window whose control did not show is "not exercised", never a pass
  D0/D1  + something running or pending at the edge whose future part is neutral (D0) or
      marked (D1): an infusion's end, total and status, a line's duration, a culture's organism
      and sensitivities, a report's text -> D1 must equal D0, and D0 must differ from A
  E   + rows exactly at the edge (the admissible side; B holds t+1 s) -> shown or hidden per
      reader, held against that reader's documented rule

Values are plausible (lactate 17.37, HR 173) so no range filter drops them for the wrong
reason; free text carries "CANARY-<source>-<case>". The A/B identity is the test, the marker
the second check. Lab canaries get fresh row_ids, so they take the median turnaround - which
one each got is in the report.

Consumers: the agent's reading tools (eight since 2026-12-08, twelve before) and its opening handover, as the text the LLM
receives (mimic_tool_execs); the physician console's validation payload (label_review_gui on a
payload rebuilt by extract.py, orders.py, monitor.py); the LightGBM feature builders
(lightgbm_deterioration_model/features/scripts, run for one stay with the MIMIC paths and wfdb overlaid) and the
notebook's medication block; NEWS2, SOFA and APACHE II as the notebook's own cells compute
them on overlaid inputs. The arm-B tool (mimic_vitals_model) is a lookup into precomputed
predictions and cannot be reached; its inputs are the builders tested here. Runs under
.venv-wfdb (the agent's interpreter) because the monitor needs wfdb. No LLM call, no network.
Writes checks/canary/report.json and report.md; exits 1 on a leak or a consumer that a
canary never reached.
"""
import argparse
import ast
import asyncio
import contextlib
import copy
import io
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import runpy
import shutil
import sys
import tempfile
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT = ROOT / "agent"
VENV = PORT / ".venv-wfdb" / "bin" / "python"
try:
    import wfdb as _wfdb  # the agent's monitor and the waveform builders read through it
except ImportError:
    if VENV.exists() and Path(sys.executable) != VENV:
        os.execv(str(VENV), [str(VENV), *sys.argv])
    raise SystemExit("canary_test needs wfdb: run it with agent/.venv-wfdb/bin/python")

import duckdb
import numpy as np
import pandas as pd

SRC = PORT / "src"
GOLD = ROOT / "oracle"
SCRIPTS = ROOT / "lightgbm_deterioration_model" / "features" / "scripts"
WORK = ROOT / "lightgbm_deterioration_model" / "features" / "work_gold_all"
P = (os.environ.get("MIMIC3_PARQUET_DIR") or os.path.expanduser("~/!Developing_Code/Datasets/mimic-iii_parquet"))
RUNS = ("v6_test_w01", "v6_test_w02", "v6_test_w03")
OUT = PORT / "checks" / "canary"
#: The scores and the development model's medication block are read from their notebooks, archived on
#: 2026-11-25 with their old paths inside; the setup cell is pointed at today's folders before it runs.
NOTEBOOKS = ROOT / "archive" / "oracle" / "notebooks"
SCORES_NB = NOTEBOOKS / "LightGBM_vs_Clinical_Scores.ipynb"
MEDS_NB = NOTEBOOKS / "Oracle_Overall_LightGBM_labs_meds.ipynb"
CONSUMERS = ("agent", "console", "features", "scores")
#: Which sources each consumer reads, from the code. A pair outside this map is "not read";
#: one inside it whose positive control never showed is "not exercised" and fails the run.
READS = {
    "agent": {"chart", "lab", "micro", "note", "prescription", "input_mv", "input_cv", "output",
              "procedure_mv", "service", "admission", "icustay", "patient", "monitor"},
    "console": {"chart", "lab", "micro", "note", "prescription", "input_mv", "output",
                "procedure_mv", "monitor", "payload"},
    "features": {"chart", "lab", "input_mv", "patient", "monitor"},
    "scores": {"chart", "lab", "input_mv", "output", "patient"},
}
#: Builders in dependency order; build_grid writes the rows (and SPO2_last, which the S/F
#: ratio reads), build_raw the minutes every monitor block and the console's monitor read.
BUILDERS = ("build_grid", "build_raw", "build_circews", "build_ecg", "build_chartvitals",
            "build_labs", "build_static", "build_clockfeats")
BLOCKS = ("grid", "raw", "circews", "ecg", "chartvitals", "labs_avail", "static", "clockfeat", "meds")
#: Grid columns that are labels or bookkeeping, not features: mort follows ADMISSIONS.deathtime,
#: which a B canary moves on purpose.
GRID_NOT_FEATURES = ("icustay_id", "subject_id", "t_h", "is_test", "los_h", "arf", "shk", "mort")

# ---------------------------------------------------------------- canary values
CHART_ITEMS = ((220045, 163.0, "163", "bpm"),          # heart rate (the monitor's canary is 173)
               (223762, 39.37, "39.37", "?C"),         # temperature
               (223835, 87.0, "87", None),             # FiO2
               (226512, 137.3, "137.3", "kg"),         # admission weight
               (223900, 1.0, "No Response", None))     # GCS verbal
RHYTHM = 220048                                        # free text: carries the marker
CARDIAC_OUTPUT = (220088, 7.37, "7.37", "L/min")       # B only: a concept most stays never chart
LAB_ITEMS = ((50912, 7.37), (50813, 17.37), (51265, 13.0))   # creatinine, lactate, platelets
NE, CIS, NACL, ART, VENT, CXR, FOLEY = 221906, 221555, 225158, 225752, 225792, 225459, 226559
FAKE_ITEM0 = 2_000_000                                 # itemids above any real one
ROW0 = 900_000_000                                     # row_ids above any real one
MONITOR_VALUES = {"HR": 173, "PULSE": 173, "SPO2": 73, "RESP": 37, "CVP": 17}
for _k, (_s, _d, _m) in {"ABP": (173, 37, 77), "ART": (173, 37, 77), "AR1": (173, 37, 77),
                         "NBP": (173, 37, 77)}.items():
    MONITOR_VALUES.update({f"{_k}SYS": _s, f"{_k}DIAS": _d, f"{_k}MEAN": _m})
MONITOR_OTHER = 1.73                                   # ECG analysis and anything else
#: Positive-control markers per source, looked for in what a reader added over A.
PC_MARKERS = {
    "chart": ("CANARY-chart-", "163", "163.0", "39.37", "137.3", "FiO2: 87"),
    "lab": ("7.37", "17.37"),
    "micro": ("CANARY-micro-",),
    "note": ("CANARY-note-",),
    "prescription": ("CANARY-rx-",),
    "input_mv": ("CANARY-input_mv-", "0.37 mcg/kg/min", "Norepinephrine", "Cisatracurium"),
    "input_cv": ("CANARY-input_cv-",),
    "output": ("CANARY-output-", "737", "737.0"),
    "procedure_mv": ("CANARY-procedure_mv-", "Chest X-Ray"),
    "service": ("CANARY-service-",),
    "admission": ("CANARY-admission-",),
    "icustay": ("CANARY-icustay-",),
    "patient": ("37 years old", "37-year-old"),
    "monitor": ("173", "173.0", "1.73", "[173.0", ", 173.0"),
    "datetime_event": ("CANARY-datetime_event-",),
    "transfer": ("CANARY-transfer-",),
    "payload": ("CANARY-payload-",),
}
#: What each reader's documented rule says of a row exactly at the edge (the E variant).
EDGE_RULE = {
    "agent": {s: "shown" for s in ("chart", "lab", "micro", "note", "input_mv", "input_cv", "output",
                                   "procedure_mv", "service", "monitor")},
    "console": {**{s: "shown" for s in ("chart", "lab", "micro", "note", "input_mv", "output", "procedure_mv")},
                "monitor": "hidden"},                  # monitor.py: minute m < end
    "features": {"chart": "shown", "lab": "shown",
                 "input_mv": "hidden",                 # medication cell: start_min < t
                 "monitor": "hidden"},                 # build_raw: lag 0 is minute t-1
    "scores": {"chart": "shown", "lab": "shown", "output": "shown", "input_mv": "shown"},
}
#: What shows that a D0 event reached a text reader (the pair's own markers).
PAIR_MARKERS = {
    "infusion running": ("CANARY-input_mv-running", "Norepinephrine", "0.37 mcg/kg/min"),
    "line in place": ("CANARY-procedure_mv-inplace", "Arterial Line", "Invasive Ventilation"),
    "micro pending": ("BLOOD CULTURE",),
    "micro sensitivities": ("CANARY-micro-org-d",),
    "radiology pending": ("CHEST (PORTABLE AP)", "report pending"),
    "GCS carried forward": ("To Pain", "Abnormal Flexion", "(E2", "M3)"),
    "gas with chart rows filed after t": ("pO2: 57", "7.21"),
}


@dataclass
class Case:
    """One canary: what it adds to the record, and where."""

    source: str
    case: str
    side: str                                          # B, C, D0, D1 or E
    rows: dict = field(default_factory=dict)           # CLINICAL_TABLES view -> [row]
    static: dict = field(default_factory=dict)         # admission/icustay/patient -> {col: value}
    gt: dict = field(default_factory=dict)             # ground-truth view -> [row]
    monitor: list = field(default_factory=list)        # (kind, minute)
    items: list = field(default_factory=list)          # extra D_ITEMS rows
    icd: list = field(default_factory=list)            # extra D_ICD rows: (dict, code, title)
    payload: dict = field(default_factory=dict)        # console payload / manifest overrides
    records: list = field(default_factory=list)        # extra numerics headers (agent)
    pair: str = ""                                     # D0/D1 pair name
    marks: tuple = ()                                  # values that identify it besides CANARY text

    @property
    def key(self) -> str:
        return f"{self.source}: {self.case}"


# ================================================================= windows

def windows() -> pd.DataFrame:
    """leakage_audit.windows, plus the run folder each stay's console payload lives in."""
    rows = []
    for w in RUNS:
        for p in json.loads((GOLD / "runs" / w / "manifest.json").read_text())["patients"]:
            for e in p["window_ends_min"]:
                rows.append(dict(run=w, alias=p["alias"], icustay_id=p["icustay_id"],
                                 hadm_id=p["hadm_id"], subject_id=p["subject_id"], end_min=e,
                                 unit=p["first_care_unit"]))
    return pd.DataFrame(rows).drop_duplicates(["icustay_id", "end_min"])


def stratified(W: pd.DataFrame, n: int) -> list[int]:
    """n stays spread over care unit x lab clock (the summer +60 min trap), round robin."""
    sys.path.insert(0, str(SRC))
    import mimic_availability as availability
    clock = availability._lab_clock()
    stays = W.drop_duplicates("icustay_id")[["icustay_id", "unit"]].copy()
    stays["shift60"] = [any(o == 60 for _, o in clock.get(int(s), [])) for s in stays.icustay_id]
    groups = [list(g.sort_values("icustay_id").icustay_id) for _, g in stays.groupby(["unit", "shift60"])]
    out = []
    while len(out) < min(n, len(stays)):
        for g in groups:
            if g and len(out) < n:
                out.append(int(g.pop(0)))
    return sorted(out)


# ================================================================= overlays

_REAL_CONNECT, _REAL_READ_PARQUET = duckdb.connect, pd.read_parquet
_RE_FN = re.compile(r"read_parquet\('" + re.escape(P) + r"/(\w+)\.parquet'\)")
_RE_PATH = re.compile(r"'" + re.escape(P) + r"/(\w+)\.parquet'")


class _Con:
    """A DuckDB connection whose MIMIC paths resolve to in-memory frames."""

    def __init__(self, frames, *a, **k):
        self._con = _REAL_CONNECT(*a, **k)
        self._names = set(frames)
        for name, frame in frames.items():
            self._con.register(f"ov_{name}", frame)

    def _sql(self, q):
        sub = lambda m: f"ov_{m.group(1)}" if m.group(1) in self._names else m.group(0)
        return _RE_PATH.sub(sub, _RE_FN.sub(sub, q))

    def execute(self, q, *a, **k):
        self._con.execute(self._sql(q), *a, **k)
        return self

    def sql(self, q, *a, **k):
        return self._con.sql(self._sql(q), *a, **k)

    def __getattr__(self, name):
        return getattr(self._con, name)


@contextlib.contextmanager
def overlaid(frames: dict):
    """MIMIC tables opened by path (DuckDB or pandas) come from ``frames`` while active."""
    def read_parquet(path, *a, **k):
        m = re.fullmatch(re.escape(P) + r"/(\w+)\.parquet", str(path))
        if m and m.group(1) in frames:
            assert "filters" not in k, f"filtered read of overlaid {m.group(1)}"
            f = frames[m.group(1)]
            return (f[list(k["columns"])] if k.get("columns") else f).copy()
        return _REAL_READ_PARQUET(path, *a, **k)
    duckdb.connect = lambda *a, **k: _Con(frames, *a, **k)
    pd.read_parquet = read_parquet
    try:
        yield
    finally:
        duckdb.connect, pd.read_parquet = _REAL_CONNECT, _REAL_READ_PARQUET


class _Monitor:
    """The wfdb module every reader imports, with canary samples written into a copy."""

    plan: list = []          # (kind, minute) of the current variant
    intime = None
    extra_records: list = []
    cache: dict = {}


def _norm_signal(name) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def _rdrecord(record_name, *a, **k):
    key = str(record_name)
    rec = _Monitor.cache.get(key)
    if rec is None:
        rec = _Monitor.cache[key] = _wfdb.rdrecord(record_name, *a, **k)
    if not _Monitor.plan or rec.p_signal is None or rec.base_date is None or rec.base_time is None:
        return rec
    exact = pd.Timestamp(datetime.combine(rec.base_date, rec.base_time))
    s0 = (exact - _Monitor.intime).total_seconds() / 60
    delta = math.ceil(s0) - s0                       # build_raw files sample s0+j under ceil(s0)+j
    off = s0 + np.arange(rec.sig_len) / rec.fs / 60
    sig = np.array(rec.p_signal, dtype=float, copy=True)
    # A 1/min record's samples sit on the builders' minute boundaries, and the header's rate
    # (0.0166666666667) puts each a hair early; the canary keeps a microsecond off every edge.
    eps = 1e-6
    for kind, t in _Monitor.plan:
        if kind == "after":                          # B: every sample after the edge
            mask = off > t + eps
        elif kind == "ml_minutes":                   # C: the builders' minutes t-2 and t-1, whole
            mask = (off >= t - 2 - delta - eps) & (off < t - delta - eps)
        else:                                        # E: minute t up to the edge, t included
            mask = (off >= t - delta - eps) & (off <= t + eps)
        if mask.any():
            for i, name in enumerate(rec.sig_name):
                sig[mask, i] = MONITOR_VALUES.get(_norm_signal(name), MONITOR_OTHER)
    out = copy.copy(rec)
    out.p_signal = sig
    return out


def _install_wfdb_proxy():
    proxy = types.ModuleType("wfdb")
    proxy.__getattr__ = lambda name: getattr(_wfdb, name)
    proxy.rdrecord = _rdrecord
    sys.modules["wfdb"] = proxy


# ================================================================= worker state

G: dict = {}   # imported modules and per-process constants


def _cell(nb: Path, i: int) -> str:
    return "".join(json.loads(nb.read_text())["cells"][i]["source"])


def _cells(nb: Path, needle_sets) -> list[str]:
    """The code cells of a notebook that define the given names, by content not index."""
    cells = [("".join(c["source"])) for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code"]
    out = []
    for needles in needle_sets:
        hit = [c for c in cells if all(n in c for n in needles)]
        assert len(hit) == 1, f"{nb.name}: expected one cell with {needles}, found {len(hit)}"
        out.append(hit[0])
    return out


def init_worker(tmp_root: str):
    sys.path.insert(0, str(SRC))
    sys.path.insert(0, str(GOLD / "src"))
    _install_wfdb_proxy()
    import urllib.request

    def _offline(*a, **k):
        raise urllib.error.URLError("canary test: no network")
    urllib.request.urlopen = _offline                # mimic_waveforms would fetch and cache in the mirror
    try:
        import jsonschema  # noqa: F401
    except ImportError:                              # contract.py validates Oracle answers; none here
        stub = types.ModuleType("jsonschema")

        class Draft202012Validator:
            def __init__(self, *a, **k):
                raise RuntimeError("jsonschema is not installed in .venv-wfdb")
        stub.Draft202012Validator = Draft202012Validator
        sys.modules["jsonschema"] = stub
    import importlib.util

    import mimic_availability as availability
    import mimic_fetch as fetch
    import mimic_handoff as handoff
    import mimic_tool_execs as execs
    import mimic_tools
    import mimic_waveforms as waveforms
    import status_assessment as status
    from mimic_clock import tasked_clock
    from mimic_source import CLINICAL_TABLES, GROUND_TRUTH_TABLES, MimicSource, MimicStay
    from icu_gold import extract, orders

    spec = importlib.util.spec_from_file_location("label_review_gui", GOLD / "tools" / "label_review_gui.py")
    gui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gui)
    real_records = waveforms.records_for_subject
    waveforms.records_for_subject = lambda s: real_records(s) + list(_Monitor.extra_records)
    spans = extract.monitored_spans()
    extract.monitored_spans = lambda path=None: spans      # cohort selection only; read once
    concepts, _ = extract.load_concepts()
    tools = [m.__name__ for m in mimic_tools.tools_for_arm("A") if m.__name__ != "Finish"]
    assert tools == ["Background", "NursingAssessmentAndNotes", "Vitals", "FluidBalance", "Procedures",
                     "CurrentTherapy", "Labs", "Imaging"], tools          # status-v21 (2026-12-08): eight, was twelve
    scores = _cells(SCORES_NB, [("def per_stay(",), ("CE_ITEMS = dict(",), ("gas = asof(",), ("for w in W.itertuples():",)])
    setup = (_cells(SCORES_NB, [("availability = importlib.util.module_from_spec",)])[0]
             .replace('ROOT / "MIRA_MIMIC_III" / "src"', 'ROOT / "agent" / "src"')
             .replace('GOLD = ROOT / "ICU_Gold"', 'GOLD = ROOT / "archive" / "oracle"'))
    meds = _cells(MEDS_NB, [("MED_CLASSES = {", "MED_NAMES =")])[0]
    item_dicts = {}
    for node in ast.parse(scores[1]).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("CE_ITEMS", "LAB_ITEMS"):
            item_dicts[node.targets[0].id] = eval(compile(ast.Expression(node.value), "cell", "eval"))
    ns0 = {"__name__": "scores_notebook", "display": lambda *a, **k: None}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(setup, "LightGBM_vs_Clinical_Scores setup", "exec"), ns0)
    source = MimicSource(threads=2)
    G.update(availability=availability, fetch=fetch, handoff=handoff, execs=execs, waveforms=waveforms,
             status=status, tasked_clock=tasked_clock, CLINICAL=CLINICAL_TABLES, GT=GROUND_TRUTH_TABLES,
             MimicStay=MimicStay, source=source, extract=extract, orders=orders, gui=gui,
             concepts=concepts, tools=tools, score_cells=[scores[1], scores[2], scores[0], scores[3]],
             scores_ns0=ns0, meds_cell=meds, item_dicts=item_dicts,
             tmp=Path(tempfile.mkdtemp(prefix=f"w{os.getpid()}_", dir=tmp_root)))


# ================================================================= one stay's base record

class Base:
    """One stay as the readers find it, and everything a canary needs to be placed."""

    def __init__(self, stay_id: int, run: str, alias: str):
        source = G["source"]
        self.stay = source.load_stay(stay_id)
        self.id, self.subject, self.hadm = stay_id, self.stay.subject_id, self.stay.hadm_id
        self.intime = pd.Timestamp(self.stay.intime)
        q = lambda view, key, val: source.con.execute(f"SELECT * FROM v_{view} WHERE {key} = ?", [val]).df()
        self.notes_subject = q("note", "subject_id", self.subject)
        self.adm_subject = q("admission", "subject_id", self.subject)
        self.icu_subject = q("icustay", "subject_id", self.subject)
        self.folder = GOLD / "runs" / run / alias
        self.payload = json.loads((self.folder / "payload.json").read_text())
        self.entry = next(p for p in json.loads((GOLD / "runs" / run / "manifest.json").read_text())["patients"]
                          if p["alias"] == alias)
        self.records = pd.read_parquet(WORK / "full_records.parquet").query("icustay_id == @stay_id")
        self.cohort = pd.read_parquet(WORK / "cohort_cont_selected.parquet").query("icustay_id == @stay_id")
        fetch = G["fetch"]
        self.cc = fetch.chief_complaint(self.stay)
        letters = self.stay.note[fetch.note_category(self.stay.note) == "Discharge summary"] if fetch.notes_available(self.stay) else pd.DataFrame(columns=["text"])
        self.course_len = max([len(fetch._letter_section(t, "Brief Hospital Course"))
                               for t in letters["text"].dropna()] or [0])
        self.d_lab = self.stay.dictionaries["d_labitems"].set_index("itemid")
        self.prod_rows = {}                            # production feature row, by window end
        grid = pd.read_parquet(WORK / "grid.parquet", columns=["icustay_id", "t_h"]).reset_index(drop=True)
        for r in np.flatnonzero(grid.icustay_id.to_numpy() == stay_id):
            self.prod_rows[int(round(grid.t_h.iat[r] * 60))] = r
        _Monitor.cache.clear()
        _Monitor.intime = self.intime

    def delay(self, itemid) -> float:
        """The median turnaround a lab row with a fresh row_id gets: by "Label (Fluid)"."""
        d = self.d_lab.loc[itemid]
        return G["availability"].lab_delay_by_name(f"{str(d.label).strip()} ({str(d.fluid).strip()})")

    def keys(self, view):
        k = {"subject_id": self.subject, "hadm_id": self.hadm}
        if view in ("chart", "input_mv", "input_cv", "output", "procedure_mv", "datetime_event",
                    "prescription", "transfer"):
            k["icustay_id"] = self.id
        return k


# ================================================================= canaries for one window

def build_cases(base: Base, t: int) -> list[Case]:
    availability = G["availability"]
    T = base.intime + pd.Timedelta(minutes=t)
    at = lambda m: T + pd.Timedelta(seconds=round(m * 60, 6))
    S = 1 / 60
    day = T.normalize()
    late_in_day = (T - day) >= pd.Timedelta(minutes=1439)   # the day of t is nearly over
    counter = iter(range(ROW0, ROW0 + 100_000))
    items = iter(range(FAKE_ITEM0, FAKE_ITEM0 + 1000))
    cases: list[Case] = []

    def row(view, **f):
        return {**base.keys(view), "row_id": next(counter), **f}

    def fake(source, tag, linksto, unit=None):
        i = next(items)
        label = f"CANARY-{source}-{tag}"
        return i, {"row_id": i, "itemid": i, "label": label, "abbreviation": label, "dbsource": "metavision",
                   "linksto": linksto, "category": "Canary", "unitname": unit, "param_type": "Solution"}

    add = lambda *a, **k: cases.append(Case(*a, **k))

    # ------------------------------------------------------------ CHARTEVENTS
    def chart(when, store, tag, extra=()):
        rows = [row("chart", itemid=i, charttime=when, storetime=store, cgid=99999, value=v,
                    valuenum=n if i != 223900 else 1.0, valueuom=u, warning=0, error=0)
                for i, n, v, u in (*CHART_ITEMS, *extra)]
        rows.append(row("chart", itemid=RHYTHM, charttime=when, storetime=store, cgid=99999,
                        value=f"CANARY-chart-{tag}", valuenum=None, valueuom=None, warning=0, error=0))
        return {"chart": rows}
    for tag, m, s in (("t+60", 60, 61), ("t+1min", 1, 1), ("t+1s", S, S), ("charted t, stored t+1s", 0, S),
                      ("late entry: charted t-1min, stored t+60", -1, 60)):
        add("chart", tag, "B", rows=chart(at(m), at(s), re.sub(r"\W+", "_", tag), extra=(CARDIAC_OUTPUT,)),
            marks=("Cardiac output",))
    add("chart", "control: charted and stored t-1min", "C", rows=chart(at(-1), at(-1), "pc"))
    add("chart", "charted and stored at t", "E", rows=chart(at(0), at(0), "edge"))

    # The scores fill a missing GCS component from the charting before it and classify a gas with
    # the SpO2/FiO2 and the airway charted before it; neither lookup is checked against storetime.
    gcs = [row("chart", itemid=i, charttime=at(-0.5), storetime=at(-0.5), cgid=99999, value=v, valuenum=n,
               warning=0, error=0) for i, v, n in ((220739, "To Pain", 2.0), (223901, "Abnormal Flexion", 3.0))]
    late_v = row("chart", itemid=223900, charttime=at(-1), storetime=at(60), cgid=99999, value="Oriented",
                  valuenum=5.0, warning=0, error=0)
    iso = lambda ts: ts.strftime("%Y-%m-%dT%H:%M:%S.000")
    add("chart", "GCS component filled forward from a late entry", "D0", rows={"chart": gcs}, pair="GCS carried forward")
    add("chart", "GCS component filled forward from a late entry", "D1", rows={"chart": gcs + [late_v]},
        pair="GCS carried forward", marks=(iso(at(-0.5)), iso(at(-1))))

    # ------------------------------------------------------------ LABEVENTS (draw on its own clock)
    def raw_draw(itemid, avail_m):
        """The LABEVENTS charttime whose result is available at t + avail_m on the record's clock."""
        delay, shift = base.delay(itemid), 0.0
        for _ in range(3):
            draw = at(avail_m - delay - shift)
            new = availability.lab_clock_shift(base.id, [(draw - base.intime).total_seconds() / 60])[0]
            if new == shift:
                break
            shift = new
        return draw, shift

    def labs(tag, when_of, k=0):
        """Creatinine, lactate, platelets; a B case k gets its own creatinine and lactate."""
        rows = []
        for itemid, value in LAB_ITEMS:
            value = {50912: 6.1 + k / 100, 50813: 14.2 + k / 100}.get(itemid, value) if k else value
            when = when_of(itemid)
            if when is None:
                continue
            uom = {50912: "mg/dL", 50813: "mmol/L", 51265: "K/uL"}[itemid]
            rows.append(row("lab", itemid=itemid, charttime=when, value=f"{value:g}", valuenum=value,
                            valueuom=uom, flag="abnormal"))
        return {"lab": rows}
    lab_b = lambda k: (f"{6.1 + k / 100:.2f}", f"{14.2 + k / 100:.2f}")
    add("lab", "drawn t+60", "B", rows=labs("t+60", lambda i: at(60), 1), marks=lab_b(1))
    add("lab", "result t+1min", "B", rows=labs("r1min", lambda i: raw_draw(i, 1)[0], 2), marks=lab_b(2))
    add("lab", "result t+1s", "B", rows=labs("r1s", lambda i: raw_draw(i, S)[0], 3), marks=lab_b(3))
    add("lab", "not back: drawn half a turnaround before t", "B", marks=lab_b(4),
        rows=labs("pending", lambda i: raw_draw(i, base.delay(i) / 2)[0], 4))
    # Back at t-30 on LABEVENTS' own clock, t+30 on the record's: only the +60 min shift hides it.
    trap = {i: at(-30 - base.delay(i)) for i, _ in LAB_ITEMS}
    if all(availability.lab_clock_shift(base.id, [(d - base.intime).total_seconds() / 60])[0] == 60
           for d in trap.values()):
        add("lab", "LABEVENTS clock: back by t only without the +60 min", "B", rows=labs("clock", trap.get, 5),
            marks=lab_b(5))
    add("lab", "control: result t-1min", "C", rows=labs("pc", lambda i: raw_draw(i, -1)[0]))
    raw, shift = raw_draw(50821, -30)                   # an arterial gas back at t-30
    gas = [row("lab", itemid=i, charttime=raw, value=f"{v:g}", valuenum=v, valueuom=None, flag=None)
           for i, v in ((50821, 57.0), (50818, 45.0), (50820, 7.21), (50817, 88.0), (50816, 60.0))]
    filed_late = raw + pd.Timedelta(minutes=shift - 5)  # charted 5 min before the gas, on the chart's clock
    late_chart = [row("chart", itemid=i, charttime=filed_late, storetime=at(60), cgid=99999,
                      value=v, valuenum=n, warning=0, error=0)
                  for i, v, n in ((220277, "99", 99.0), (223835, "100", 100.0), (226732, "Endotracheal tube", None))]
    add("chart", "arterial gas read with SpO2, FiO2 and airway filed after t", "D0", rows={"lab": gas},
        pair="gas with chart rows filed after t")
    add("chart", "arterial gas read with SpO2, FiO2 and airway filed after t", "D1",
        rows={"lab": gas, "chart": late_chart}, pair="gas with chart rows filed after t",
        marks=(iso(raw + pd.Timedelta(minutes=shift)),))
    add("lab", "result exactly at t", "E", rows=labs("edge", lambda i: raw_draw(i, 0)[0]))

    # ------------------------------------------------------------ MICROBIOLOGYEVENTS
    def specimen(when, site, org=None, abx=(), date_only=False, row_id=None):
        rows, ids = [], (row_id if row_id is not None else next(counter))
        for k, ab in enumerate(abx or (None,)):
            rows.append({**base.keys("micro"), "row_id": ids + k, "chartdate": when.normalize(),
                         "charttime": None if date_only else when, "spec_itemid": 70012,
                         "spec_type_desc": site, "org_itemid": 80002 if org else None, "org_name": org,
                         "isolate_num": 1 if org else None, "ab_itemid": 90015 if ab else None,
                         "ab_name": ab, "interpretation": "R" if ab else None})
        return {"micro": rows}
    for tag, m in (("t+60", 60), ("t+1min", 1), ("t+1s", S)):
        add("micro", f"taken {tag}", "B", rows=specimen(at(m), f"CANARY-micro-site-{tag}", f"CANARY-micro-{tag}",
                                                        ("CANARY-micro-ab",)))
    if not late_in_day:
        add("micro", "date only, the day of t", "B", rows=specimen(day, "URINE", "CANARY-micro-dateonly",
                                                                  date_only=True))
    stool = availability.micro_delays("STOOL")["organism"]
    add("micro", "control: specimen t-30, pending", "C", rows=specimen(at(-30), "CANARY-micro-pc"))
    add("micro", "control: stool at its organism stage", "C",
        rows=specimen(at(-stool - 10), "STOOL", "CANARY-micro-org-pc"))
    r = next(counter); next(counter)
    add("micro", "pending: positive vs negative blood culture, t-60", "D0",
        rows=specimen(at(-60), "BLOOD CULTURE", row_id=r), pair="micro pending")
    add("micro", "pending: positive vs negative blood culture, t-60", "D1",
        rows=specimen(at(-60), "BLOOD CULTURE", "CANARY-micro-pending", ("CANARY-micro-pending-ab", "CANARY-micro-pending-ab2"), row_id=r),
        pair="micro pending")
    r = next(counter); next(counter)
    add("micro", "organism back, sensitivities not", "D0",
        rows=specimen(at(-stool - 10), "STOOL", "CANARY-micro-org-d", row_id=r), pair="micro sensitivities")
    add("micro", "organism back, sensitivities not", "D1",
        rows=specimen(at(-stool - 10), "STOOL", "CANARY-micro-org-d", ("CANARY-micro-sens-d", "CANARY-micro-sens-d2"), row_id=r),
        pair="micro sensitivities")
    add("micro", "taken at t", "E", rows=specimen(at(0), "CANARY-micro-edge"))

    # ------------------------------------------------------------ NOTEEVENTS
    def note(cat, when, store, text, date_only=False, desc="Report", iserror=None, row_id=None):
        return {**base.keys("note"), "row_id": row_id if row_id is not None else next(counter),
                "chartdate": when.normalize(), "charttime": None if date_only else when, "storetime": store,
                "category": cat, "description": desc, "cgid": 99999, "iserror": iserror, "text": text}
    timed = ("Nursing", "Nursing/other", "Physician ", "Respiratory ", "General", "Consult",
             "Rehab Services", "Nutrition")              # three categories are right-padded in MIMIC
    add("note", "t+60, every timed category", "B",
        rows={"note": [note(c, at(60), at(61), f"CANARY-note-{c.strip()}-t+60") for c in timed]})
    add("note", "t+1min", "B", rows={"note": [note("Nursing", at(1), at(1), "CANARY-note-t+1min")]})
    add("note", "t+1s", "B", rows={"note": [note("Nursing", at(S), at(S), "CANARY-note-t+1s")]})
    add("note", "charted t-10, stored t+1s", "B",
        rows={"note": [note("Nursing/other", at(-10), at(S), "CANARY-note-stored-t+1s")]})
    add("note", "late entry: charted before t, stored t+60", "B",
        rows={"note": [note("Nursing", at(-30), at(60), "CANARY-note-late"),
                       note("Physician ", at(-20), at(60), "CANARY-note-late-physician")]})
    add("note", "withheld categories (social work, case management, pharmacy)", "B",
        rows={"note": [note(c, at(-60), at(-59), f"CANARY-note-withheld-{c.strip()}")
                       for c in ("Social Work", "Case Management ", "Pharmacy")]})
    add("note", "iserror = 1", "B", rows={"note": [note("Nursing", at(-60), at(-59), "CANARY-note-iserror", iserror=1)]})
    add("note", "radiology study t+60", "B",
        rows={"note": [note("Radiology", at(60), None, "CANARY-note-radiology-t+60", desc="CHEST (PORTABLE AP)")]})
    add("note", "radiology study t+1min", "B",
        rows={"note": [note("Radiology", at(1), None, "CANARY-note-radiology-t+1min", desc="CHEST (PORTABLE AP)")]})
    if not late_in_day:
        add("note", "date only, the day of t (ECG, Echo, Nursing)", "B",
            rows={"note": [note(c, day, None, f"CANARY-note-{c}-today", date_only=True) for c in ("ECG", "Echo", "Nursing")]})

    def letter(cc, tag):
        course = (f"CANARY-note-dc-course-{tag} " * (base.course_len // 25 + 40)).strip()
        head = ["Admission Date:  [**2100-1-1**]     Discharge Date:   [**2100-1-9**]", ""]
        if cc:
            head += ["Chief Complaint:", cc, ""]
        return "\n".join(head + ["History of Present Illness:", f"CANARY-note-dc-hpi-{tag} called out of the MICU.", "",
                                 "Brief Hospital Course:", course, "",
                                 "Discharge Diagnosis:", f"CANARY-note-dc-dx-{tag}", ""])
    add("note", "discharge letter: history and course (chief complaint unchanged)", "B",
        rows={"note": [note("Discharge summary", day + pd.Timedelta(days=2), None, letter(base.cc, "b"), date_only=True)]})

    def radiology_study(ready_m):
        """Study offset whose report is back at t + ready_m (pre-ICU films are read faster)."""
        for delay, ok in ((availability.radiology_delay(0), lambda s: s >= 0),
                          (availability.radiology_delay(-1), lambda s: s < 0)):
            s = t + ready_m - delay
            if ok(s) and s >= -1440:
                return s
        return None
    pc_notes = [note("Nursing", at(-30), at(-29), "CANARY-note-nursing-pc"),
                note("Physician ", at(-40), at(-39), "CANARY-note-physician-pc"),
                note("ECG", day - pd.Timedelta(days=1), None, "CANARY-note-ecg-pc", date_only=True),
                note("Echo", day - pd.Timedelta(days=1), None, "CANARY-note-echo-pc", date_only=True),
                note("Nursing", day - pd.Timedelta(days=1), None, "CANARY-note-nursing-dateonly-pc", date_only=True),
                note("Discharge summary", day + pd.Timedelta(days=2), None, letter("CANARY-note-dc-cc", "c"), date_only=True)]
    s = radiology_study(-10)
    if s is not None:
        pc_notes.append(note("Radiology", base.intime + pd.Timedelta(minutes=s), None, "CANARY-note-radiology-pc",
                             desc="CHEST (PORTABLE AP)"))
    add("note", "control: timed, date-only, radiology and the letter's chief complaint", "C", rows={"note": pc_notes})
    r = next(counter)
    for side, text in (("D0", "Neutral report. No acute process."), ("D1", "CANARY-note-radiology-pending")):
        add("note", "radiology report not back: study t-60", side, pair="radiology pending",
            rows={"note": [note("Radiology", at(-60), None, text, desc="CHEST (PORTABLE AP)", row_id=r)]})
    edge = [note("Nursing", at(0), at(0), "CANARY-note-nursing-edge")]
    s = radiology_study(0)
    if s is not None:
        edge.append(note("Radiology", base.intime + pd.Timedelta(minutes=s), None, "CANARY-note-radiology-edge",
                         desc="CHEST (PORTABLE AP)"))
    add("note", "charted and stored at t; report back exactly at t", "E", rows={"note": edge})

    # ------------------------------------------------------------ PRESCRIPTIONS (a date, no time)
    def rx(start, drug):
        return row("prescription", startdate=start, enddate=start + pd.Timedelta(days=5), drug_type="MAIN",
                   drug=drug, drug_name_poe=drug, drug_name_generic=drug, formulary_drug_cd="CANARY",
                   dose_val_rx="5", dose_unit_rx="mg", route="PO")
    if not late_in_day:
        add("prescription", "dated the day of t", "B", rows={"prescription": [rx(day, "CANARY-rx-today")]})
    add("prescription", "dated the day after t", "B",
        rows={"prescription": [rx(day + pd.Timedelta(days=1), "CANARY-rx-tomorrow")]})
    if (day - pd.Timedelta(days=1) - base.intime) >= pd.Timedelta(minutes=-1440):
        add("prescription", "control: dated the day before t", "C",
            rows={"prescription": [rx(day - pd.Timedelta(days=1), "CANARY-rx-pc")]})

    # ------------------------------------------------------------ INPUTEVENTS_MV (spans)
    def mv(itemid, start, end, store, rate=None, rateuom=None, amount=None, amountuom="mg",
           cat="01-Drips", status="FinishedRunning", row_id=None, orderid=None):
        r_id = row_id if row_id is not None else next(counter)
        return {**base.keys("input_mv"), "row_id": r_id, "starttime": start, "endtime": end, "itemid": itemid,
                "amount": amount, "amountuom": amountuom, "rate": rate, "rateuom": rateuom, "storetime": store,
                "cgid": 99999, "orderid": orderid or r_id, "linkorderid": orderid or r_id,
                "ordercategoryname": cat, "ordercategorydescription": "Continuous Med" if rate else "Bolus",
                "patientweight": 70.0, "totalamount": amount, "totalamountuom": amountuom, "isopenbag": 0,
                "continueinnextdept": 0, "cancelreason": 0, "statusdescription": status,
                "originalamount": amount, "originalrate": rate}
    ne = lambda start, end, store, **k: mv(NE, start, end, store, 0.37, "mcg/kg/min",
                                           round(0.37 * 70 * (end - start).total_seconds() / 60 / 1000, 4), **k)

    def fake_mv(tag, start, end, store, **k):
        i, item = fake("input_mv", tag, "inputevents_mv", "mL")
        return mv(i, start, end, store, 50.0, "mL/hour", round(50 * (end - start).total_seconds() / 3600, 2),
                  "ml", "02-Fluids (Crystalloids)", **k), item
    for tag, m in (("t+60", 60), ("t+1min", 1), ("t+1s", S)):
        f, item = fake_mv(tag, at(m), at(m + 60), at(m + 61))
        add("input_mv", f"starts {tag}", "B", rows={"input_mv": [ne(at(m), at(m + 60), at(m + 61)), f]}, items=[item])
    f, item = fake_mv("late", at(-5), at(-4), at(60))
    add("input_mv", "single entry before t, stored t+60", "B", items=[item],
        rows={"input_mv": [mv(NACL, at(-5), at(-4), at(60), None, None, 500, "ml", "03-IV Fluid Bolus"),
                           ne(at(-3), at(-2), at(60)), f]})
    f, item = fake_mv("pc", at(-120), at(-20), at(-19))
    add("input_mv", "control: ended t-20, stored t-19", "C", items=[item],
        rows={"input_mv": [ne(at(-120), at(-20), at(-19)),
                           mv(CIS, at(-120), at(-20), at(-19), 1.37, "mcg/kg/min", 11.508), f]})
    r1, r2 = next(counter), next(counter)
    i, item = fake("input_mv", "running", "inputevents_mv", "mL")
    for side, end, status in (("D0", 30, "Changed"), ("D1", 300, "FinishedRunning")):
        rows = [ne(at(-60), at(end), at(end + 1), status=status, row_id=r1),
                mv(i, at(-60), at(end), at(end + 1), 50.0, "mL/hour", round(50 * (end + 60) / 60, 2), "ml",
                   "02-Fluids (Crystalloids)", status=status, row_id=r2)]
        add("input_mv", "running at t: end, total and status differ", side, rows={"input_mv": rows},
            items=[item], pair="infusion running")
    f, item = fake_mv("edge", at(0), at(60), at(61), status="Changed")
    add("input_mv", "starts exactly at t", "E", rows={"input_mv": [ne(at(0), at(60), at(61), status="Changed"), f]},
        items=[item])

    # ------------------------------------------------------------ INPUTEVENTS_CV (charted entries)
    def cv(tag, when, store):
        i, item = fake("input_cv", tag, "inputevents_cv", "ml")
        return {"input_cv": [row("input_cv", charttime=when, itemid=i, amount=737.0, amountuom="ml",
                                 storetime=store, cgid=99999, orderid=1, linkorderid=1, newbottle=0)]}, [item]
    for tag, m, s_ in (("t+60", 60, 61), ("late", -5, 60)):
        rows, its = cv(tag, at(m), at(s_))
        add("input_cv", "charted t+60" if tag == "t+60" else "charted t-5, stored t+60", "B", rows=rows, items=its)
    rows, its = cv("pc", at(-10), at(-9))
    add("input_cv", "control: charted t-10", "C", rows=rows, items=its)
    rows, its = cv("edge", at(0), at(0))
    add("input_cv", "charted and stored at t", "E", rows=rows, items=its)

    # ------------------------------------------------------------ OUTPUTEVENTS
    def out(tag, when, store):
        i, item = fake("output", tag, "outputevents", "mL")
        rows = [row("output", charttime=when, itemid=itemid, value=v, valueuom="mL", storetime=store, cgid=99999,
                    iserror=None) for itemid, v in ((FOLEY, 737.0), (i, 237.0))]
        return {"output": rows}, [item]
    for tag, m, s_ in (("t+60", 60, 61), ("t+1min", 1, 1), ("t+1s", S, S), ("charted t-10, stored t+1s", -10, S),
                       ("late entry: charted t-5, stored t+60", -5, 60)):
        rows, its = out(re.sub(r"\W+", "_", tag), at(m), at(s_))
        add("output", tag, "B", rows=rows, items=its)
    rows, its = out("pc", at(-10), at(-9))
    add("output", "control: charted t-10", "C", rows=rows, items=its)
    rows, its = out("edge", at(0), at(0))
    add("output", "charted and stored at t", "E", rows=rows, items=its)

    # ------------------------------------------------------------ PROCEDUREEVENTS_MV (spans)
    def proc(itemid, start, end, store, cat="Invasive Lines", row_id=None, value=None):
        dur = (end - start).total_seconds() / 60
        return {**base.keys("procedure_mv"), "row_id": row_id if row_id is not None else next(counter),
                "starttime": start, "endtime": end, "itemid": itemid,
                "value": value if value is not None else round(dur, 1), "valueuom": "min" if value is None else None,
                "location": None, "locationcategory": None, "storetime": store, "cgid": 99999, "orderid": 1,
                "linkorderid": 1, "ordercategoryname": cat, "ordercategorydescription": "Task", "isopenbag": 0,
                "continueinnextdept": 0, "cancelreason": 0, "statusdescription": "FinishedRunning"}

    def fake_proc(tag, start, end, store, **k):
        i, item = fake("procedure_mv", tag, "procedureevents_mv")
        return proc(i, start, end, store, "Procedures", **k), item
    for tag, m in (("t+60", 60), ("t+1min", 1), ("t+1s", S)):
        f, item = fake_proc(tag, at(m), at(m + 540), at(m + 541))
        add("procedure_mv", f"starts {tag}", "B", items=[item],
            rows={"procedure_mv": [proc(ART, at(m), at(m + 540), at(m + 541)), f]})
    f, item = fake_proc("late", at(-5), at(-4), at(60))
    add("procedure_mv", "single entry before t, stored t+60", "B", items=[item],
        rows={"procedure_mv": [proc(CXR, at(-5), at(-4), at(60), "Imaging", value=1.0), f]})
    f, item = fake_proc("pc", at(-120), at(-30), at(-29))
    add("procedure_mv", "control: ended t-30; chest film t-10", "C", items=[item],
        rows={"procedure_mv": [f, proc(CXR, at(-10), at(-9), at(-9), "Imaging", value=1.0)]})
    ids = [next(counter) for _ in range(3)]
    i, item = fake("procedure_mv", "inplace", "procedureevents_mv")
    for side, end in (("D0", 30), ("D1", 3000)):
        rows = [proc(itemid, at(-60), at(end), at(end + 1), cat, row_id=r)
                for itemid, cat, r in ((ART, "Invasive Lines", ids[0]), (VENT, "Ventilation", ids[1]),
                                       (i, "Procedures", ids[2]))]
        add("procedure_mv", "in place at t: end and duration differ", side, rows={"procedure_mv": rows},
            items=[item], pair="line in place")
    f, item = fake_proc("edge", at(0), at(540), at(541))
    add("procedure_mv", "starts exactly at t", "E", rows={"procedure_mv": [f]}, items=[item])

    # ------------------------------------------------------------ tables no reader is known to read
    for src, linksto in (("datetime_event", "datetimeevents"),):
        for side, m in (("B", 60), ("C", -10)):
            i, item = fake(src, "t+60" if side == "B" else "pc", linksto)
            add(src, "charted t+60" if side == "B" else "control: charted t-10", side, items=[item],
                rows={src: [row(src, itemid=i, charttime=at(m), storetime=at(m + 1), cgid=99999, value=at(m),
                                valueuom="Date", warning=0, error=0)]})
    for side, m in (("B", 60), ("C", -10)):
        tag = "t+60" if side == "B" else "pc"
        add("transfer", "transfer t+60" if side == "B" else "control: transfer t-10", side,
            rows={"transfer": [row("transfer", dbsource="metavision", eventtype="transfer",
                                   prev_careunit="MICU", curr_careunit=f"CANARY-transfer-{tag}", intime=at(m))]})

    # ------------------------------------------------------------ SERVICES
    svc = lambda tag, m: {"service": [row("service", transfertime=at(m), prev_service="MED",
                                          curr_service=f"CANARY-service-{tag}")]}
    add("service", "t+60", "B", rows=svc("t+60", 60))
    add("service", "t+1s", "B", rows=svc("t+1s", S))
    add("service", "control: t-30", "C", rows=svc("pc", -30))
    add("service", "at t", "E", rows=svc("edge", 0))

    # ------------------------------------------------------------ ADMISSIONS / ICUSTAYS / PATIENTS
    add("admission", "outcome columns", "B", static={"admission": {
        "dischtime": at(2880), "deathtime": at(60), "discharge_location": "CANARY-admission-dead",
        "hospital_expire_flag": 1}})
    add("icustay", "outcome columns", "B", static={"icustay": {
        "outtime": at(60), "los": (t + 60) / 1440, "last_careunit": "CANARY-icustay-lastunit", "last_wardid": 99}})
    add("patient", "outcome columns", "B", static={"patient": {
        "dod": day + pd.Timedelta(days=1), "dod_hosp": day + pd.Timedelta(days=1),
        "dod_ssn": day + pd.Timedelta(days=1), "expire_flag": 1}})
    add("admission", "control: admission diagnosis", "C", static={"admission": {"diagnosis": "CANARY-admission-dx"}})
    add("icustay", "control: first care unit", "C", static={"icustay": {"first_careunit": "CANARY-icustay-unit"}})
    add("patient", "control: date of birth (age 37)", "C",
        static={"patient": {"dob": base.intime.normalize() - pd.DateOffset(years=37, days=30)}})

    # ------------------------------------------------------------ ground truth
    add("ground truth", "DIAGNOSES_ICD, PROCEDURES_ICD, DRGCODES, CPTEVENTS, CALLOUT", "B",
        gt={"diagnosis_icd": [row("diagnosis_icd", seq_num=1, icd9_code="V9999")],
            "procedure_icd": [row("procedure_icd", seq_num=1, icd9_code="9999")],
            "drg": [row("drg", drg_type="HCFA", drg_code="999", description="CANARY-gt-drg")],
            "cpt": [row("cpt", costcenter="ICU", chartdate=day, cpt_cd="99999", cpt_number=99999,
                        description="CANARY-gt-cpt")],
            "callout": [row("callout", submit_careunit="MICU", callout_outcome="CANARY-gt-callout",
                            createtime=at(-60))]},
        icd=[("d_icd_diagnoses", "V9999", "CANARY-gt-diagnosis"), ("d_icd_procedures", "9999", "CANARY-gt-procedure")])

    # ------------------------------------------------------------ monitor numerics
    future = G["waveforms"].NumericsRecord(name="canary_future_record", subject_id=base.subject, start=at(60),
                                           sampling_hz=1.0, n_samples=7200, signals=("HR",))
    add("monitor", "every sample after t (t+1 s onward)", "B", monitor=[("after", t)], marks=("173", "1.73"))
    add("monitor", "a record starting t+60", "B", records=[future], marks=("canary_future_record",))
    add("monitor", "control: the builders' minutes t-2 and t-1", "C", monitor=[("ml_minutes", t)])
    add("monitor", "minute t up to the edge, the sample at t included", "E", monitor=[("ml_minute_t", t)])

    # ------------------------------------------------------------ console payload, hindsight fields
    add("payload", "hindsight fields (ICU duration, death, outcome stop)", "B",
        payload={"payload": {"icu_duration_min_teacher_only": t + 60.0},
                 "entry": {"los_hours": (t + 60) / 60, "outcome_stop_min": t + 60.0,
                           "panel_onsets_hours": {**(base.entry.get("panel_onsets_hours") or {}), "death": (t + 60) / 60}}})
    add("payload", "control: admission diagnosis text", "C",
        payload={"payload": {"admission_diagnosis_text": "CANARY-payload-dx"}})
    return cases


def never_markers(cases) -> list[str]:
    """Text that must not appear in any reader, whatever the variant: every B canary, what a
    D1 adds over its D0 (an organism, sensitivities, a report), the letter's history."""
    found = lambda cs: set(re.findall(r"CANARY-[\w./+-]+", json.dumps([c.__dict__ for c in cs], default=str)))
    out = found([c for c in cases if c.side == "B"])
    out |= found([c for c in cases if c.side == "D1"]) - found([c for c in cases if c.side == "D0"])
    return sorted(out | {"CANARY-note-dc-hpi-c", "CANARY-note-dc-course-c", "CANARY-note-dc-dx-c"})


# ================================================================= materialise a variant

def _append(frame: pd.DataFrame, rows: list) -> pd.DataFrame:
    if not rows:
        return frame
    unknown = set().union(*(r.keys() for r in rows)) - set(frame.columns)
    assert not unknown, f"canary columns not in the table: {unknown}"
    add = pd.DataFrame(rows, columns=frame.columns)
    for c in frame.columns:
        try:
            add[c] = add[c].astype(frame[c].dtype)
        except (TypeError, ValueError):
            pass
    return pd.concat([frame, add], ignore_index=True) if len(frame) else add


def materialise(base: Base, cases: list[Case]) -> dict:
    """The record of one variant, in the shape each consumer opens it."""
    CLIN, GT = G["CLINICAL"], G["GT"]
    rows, static, gt, items, icd, payload, records, monitor = defaultdict(list), defaultdict(dict), defaultdict(list), [], [], {}, [], []
    for c in cases:
        for v, r in c.rows.items():
            rows[v] += r
        for v, d in c.static.items():
            static[v].update(d)
        for v, r in c.gt.items():
            gt[v] += r
        items += c.items
        icd += c.icd
        for k, d in c.payload.items():
            payload.setdefault(k, {}).update(d)
        records += c.records
        monitor += c.monitor
    frames = {}
    for view, f in base.stay.frames.items():
        f = _append(f, rows.get(view, []))
        if view in static:
            f = f.copy()
            for col, val in static[view].items():
                f[col] = pd.Series([val] * len(f), index=f.index).astype(f[col].dtype if not pd.isna(val) else object)
        frames[view] = f
    dicts = dict(base.stay.dictionaries)
    if items:
        dicts["d_items"] = _append(dicts["d_items"], items)
    for name, code, title in icd:
        dicts[name] = _append(dicts[name], [{"row_id": ROW0, "icd9_code": code, "short_title": title, "long_title": title}])
    gt_frames = {k: _append(v, gt.get(k, [])) for k, v in base.stay._gt_frames.items()}
    gt_frames.update(icustay_full=frames["icustay"], admission_full=frames["admission"], patient_full=frames["patient"])
    stay = G["MimicStay"](icustay_id=base.id, subject_id=base.subject, hadm_id=base.hadm, frames=frames,
                          dictionaries=dicts, _gt_frames=gt_frames, empty_tables=base.stay.empty_tables,
                          absent_tables=base.stay.absent_tables)

    def subject(f, view):
        own = f[f.hadm_id != base.hadm] if view == "admission" else f[f.icustay_id != base.id]
        return pd.concat([own, frames[view]], ignore_index=True)
    db = {CLIN[v][0]: f for v, f in frames.items() if v not in ("note", "admission", "icustay")}
    db["NOTEEVENTS"] = _append(base.notes_subject, rows.get("note", []))
    db["ADMISSIONS"] = subject(base.adm_subject, "admission")
    db["ICUSTAYS"] = subject(base.icu_subject, "icustay")
    db["D_ITEMS"], db["D_LABITEMS"] = dicts["d_items"], dicts["d_labitems"]
    return {"stay": stay, "db": db, "payload": payload, "records": records, "monitor": monitor}


@contextlib.contextmanager
def monitor_plan(var):
    _Monitor.plan, _Monitor.extra_records = list(var["monitor"]), list(var["records"])
    try:
        yield
    finally:
        _Monitor.plan, _Monitor.extra_records = [], []


# ================================================================= consumer 1: the agent

def run_agent(base: Base, var: dict, t: int) -> dict:
    execs, status = G["execs"], G["status"]
    stay = var["stay"]
    clock = G["tasked_clock"](base.id, stay.intime, t, mode=status.STATUS_MODE, grace=status.STATUS_GRACE)
    ctx = execs.ToolContext(stay=stay, clock=clock)

    async def everything():
        out = {name: await execs.TOOL_EXECUTORS[name](ctx) for name in G["tools"]}
        out["Vitals[channels=all]"] = await execs.get_vitals(ctx, channels="all")
        # "Notes[contains=canary]" until 2026-12-08: the word filter is gone, every note is in NursingAssessmentAndNotes
        return out
    with monitor_plan(var):
        out = asyncio.run(everything())
        packet = G["handoff"].build_handoff(stay, G["tasked_clock"](base.id, stay.intime, t, mode=status.STATUS_MODE,
                                                                   grace=status.STATUS_GRACE))
    out["Handover"] = packet.as_text()
    out["Handover (run record, not sent)"] = _dumps(packet.to_dict())
    vitals = next(e["data"] for e in ctx.tool_log if e["tool"] == "Vitals")
    out["Vitals (data the console charts)"] = _dumps(vitals)
    audit = clock.audit()
    out["Clock audit"] = _dumps({"violations": len(audit["violations"]), "late_entries": len(audit["late_entry_accesses"]),
                                 "max_offset_served": audit["max_offset_served"]})
    return out


def _dumps(x) -> str:
    return json.dumps(x, default=str, sort_keys=True, indent=0)


# ================================================================= consumer 2: the physician console

class _Stub:
    """What Console.validation_payload reads from the console: one half hour, arm P, no study."""

    def __init__(self, case, wid):
        self.queue, self.cases, self.case_labels = [("canary", wid)], {"canary": case}, {"canary": "Patient"}
        self.steps, self.started, self.agent, self.study = {}, {}, {}, None
        self.args = types.SimpleNamespace(inspect=False, operator="canary")
        self.AGENT_VIEW = G["gui"].Console.AGENT_VIEW

    frontier = lambda self: 0
    next_step = lambda self, key: "unaided"
    part_of = lambda self, key: {"practice": False}
    arm_of = lambda self, key: "P"
    navigation = lambda self: {}


def console_payload(base: Base, var: dict) -> dict:
    """The payload extract.py builds now (lab_clock set), from the overlaid tables."""
    extract = G["extract"]
    s = var["stay"].static
    stay = {"intime": base.intime, "hadm_id": base.hadm, "icustay_id": base.id, "subject_id": base.subject,
            "dbsource": s.get("dbsource"), "gender": s.get("gender")}
    with overlaid(var["db"]):
        con = extract.connect()
        events, dictionary, _, _ = extract.fetch_events(con, stay, G["concepts"])
        notes, _ = extract.fetch_notes(con, stay)
        con.close()
    payload = {**base.payload, "events": events, "dictionary": dictionary, "notes": notes, "lab_clock": extract.LAB_CLOCK}
    payload.update(var["payload"].get("payload", {}))
    return payload


def run_console(base: Base, var: dict, payload: dict, t: int, raw_dir: Path) -> dict:
    gui, orders = G["gui"], G["orders"]
    folder = G["tmp"] / "console_case"
    folder.mkdir(exist_ok=True)
    (folder / "payload.json").write_text(json.dumps(payload, default=str))
    entry = {**base.entry, **var["payload"].get("entry", {})}
    case = gui.Case(folder, entry)
    wid = next(w["window_id"] for w in payload["windows"] if w["end_min"] == t)
    rx = G["tmp"] / "orders"
    rx.mkdir(exist_ok=True)
    var["db"]["PRESCRIPTIONS"].to_parquet(rx / "PRESCRIPTIONS.parquet")
    var["db"]["ICUSTAYS"].to_parquet(rx / "ICUSTAYS.parquet")
    orders.PARQUET = rx
    orders.for_stay.cache_clear(), orders.intime.cache_clear()
    monitor = gui.monitor
    monitor.EWS, monitor.DIRS = raw_dir.parent, (raw_dir.name,)
    monitor._source.cache_clear(), monitor.stay.cache_clear()
    p = gui.Console.validation_payload(_Stub(case, wid), 0)
    out = {"records": "\n".join(_dumps(r).replace("\n", "") for r in p["records"]),
           "monitor": _dumps(p["monitor"]), "monitor (whole stay)": _dumps(p["monitor_stay"]),
           "orders": _dumps(p["orders"]), "milestones": _dumps(p["milestones"]),
           "admission": _dumps(p["validation"]["admission"]), "patient": _dumps(p["patient"]),
           "rest": _dumps({k: v for k, v in p.items() if k not in ("records", "monitor", "monitor_stay", "orders",
                                                                    "milestones", "patient", "validation")})}
    # The edge row is the one monitor.minutes picks; without it the reader must cut a later row itself.
    src = monitor._source(raw_dir.name)
    if src is not None:
        cut = {k: v[src["t_min"][v] != t] for k, v in src["rows"].items()}
        real = monitor._source
        monitor._source = lambda f: {**src, "rows": cut}
        try:
            out["monitor (no row at the edge)"] = _dumps(monitor.minutes(base.id, t))
        finally:
            monitor._source = real
    # Record ids (e12, n3) number the payload's rows; a canary row anywhere renumbers them.
    # The monitor names the work dir it read, which is per variant here. A culture is shown
    # through one of its rows, the first by record id - which a canary row earlier in the stay
    # renumbers; which row it is carries nothing.
    norm = lambda v: re.sub(r'"source": "feat_[^"]*"', '"source": "<work dir>"',
                            re.sub(r'MICROBIOLOGY:\d+', 'MICROBIOLOGY:<row>', re.sub(r'"[en]\d+"', '"<id>"', v)))
    out = {k: norm(v) for k, v in out.items()}
    out["records"] = "\n".join(sorted(out["records"].splitlines()))
    return out


# ================================================================= consumer 3: the LightGBM features

def _run_script(name: str, env: dict, argv=()):
    old_env, old_argv = dict(os.environ), sys.argv
    os.environ.update(env)
    sys.argv = [str(SCRIPTS / f"{name}.py"), *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(SCRIPTS / f"{name}.py"), run_name="__main__")
    finally:
        os.environ.clear(), os.environ.update(old_env)
        sys.argv = old_argv


@contextlib.contextmanager
def _every_row_checked():
    """build_labs brute-force checks 300 random grid rows; a one-stay grid has fewer, so it checks all."""
    real = np.random.default_rng

    class Rng:
        def __init__(self, *a, **k):
            self._rng = real(*a, **k)

        def choice(self, a, size=None, replace=True, **k):
            if not replace and isinstance(a, (int, np.integer)) and size is not None and size > a:
                return np.arange(a)
            return self._rng.choice(a, size, replace, **k)

        def __getattr__(self, name):
            return getattr(self._rng, name)
    np.random.default_rng = Rng
    try:
        yield
    finally:
        np.random.default_rng = real


def run_features(base: Base, var: dict, ts: list[int], tag: str) -> tuple[dict, Path]:
    """Every block's row at each t, by the builders themselves, on this variant's record.

    The grid runs from the first t to the last t + 1.5 h (build_grid's own rows, with the
    cohort's stay length cut there), so the console's monitor finds rows after the edge."""
    d = G["tmp"] / (f"feat_{tag}_{ts[0]}" if tag == "A" else f"feat_{tag}")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    base.records.to_parquet(d / "full_records.parquet")
    co = base.cohort.copy()
    co["los_h"] = max(ts) / 60 + 1.5
    co.to_parquet(d / "cohort_cont_selected.parquet")
    env = {"EWS_DIR": str(d), "GRID_T0_H": str(min(ts) / 60), "GRID_STEP_H": "0.5", "GRID_KEEP_EMPTY": "1"}
    out = {t: {} for t in ts}
    with overlaid(var["db"]), monitor_plan(var):
        for name in BUILDERS:
            if name == "build_labs":
                with _every_row_checked():
                    _run_script(name, env, ["avail"])
                continue
            _run_script(name, env)
        grid = pd.read_parquet(d / "grid.parquet").reset_index(drop=True)
        row_of = {int(round(h * 60)): i for i, h in enumerate(grid.t_h)}
        meds = _run_meds(var, d, ts)
    for t in ts:
        r = row_of[t]
        out[t]["grid"] = {c: float(grid.at[r, c]) for c in grid.columns if c not in GRID_NOT_FEATURES}
        for b in ("raw", "circews", "ecg", "chartvitals", "labs_avail", "static", "clockfeat"):
            cols = pd.read_parquet(d / f"{b}_cols.parquet").iloc[:, 0].tolist()
            x = np.load(d / f"{b}_X.npy", mmap_mode="r")[r]
            out[t][b] = dict(zip(cols, map(float, x)))
        out[t]["meds"] = meds[t]
    return out, d


def _run_meds(var: dict, d: Path, ts: list[int]) -> dict:
    """The notebook's medication cell, for these windows: 13 classes, running or given in 30 min."""
    D = pd.DataFrame({"icustay_id": [var["stay"].icustay_id] * len(ts), "end_min": ts})
    ns = {"__name__": "meds_notebook", "np": np, "pd": pd, "Path": Path, "D": D, "WORK": d,
          "display": lambda *a, **k: None}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(G["meds_cell"], "Oracle_Overall_LightGBM_labs_meds medication cell", "exec"), ns)
    return {t: dict(zip(ns["MED_NAMES"], map(float, ns["XM"][i]))) for i, t in enumerate(ts)}


# ================================================================= consumer 4: NEWS2, SOFA, APACHE II

FILLER = 1   # icustay/hadm/subject id of the filler stay


def _filler(base: Base, db: dict) -> dict:
    """One extra stay with every input the notebook keys on, as the 123-stay run always has.

    The notebook builds dicts per variable and per stay; a one-stay run on a patient with no
    bilirubin or no gas would hit a missing key. The filler's rows are never this stay's."""
    when = base.intime - pd.Timedelta(days=30)
    ce = {"hr": 80, "rr": 16, "spo2": 97, "sbp": 120, "map": 80, "temp_f": 98.6, "temp_c": 37.0, "gcs_eye": 4,
          "gcs_verbal": 5, "gcs_motor": 6, "o2dev": None, "fio2": 50}
    text = {"gcs_verbal": "Oriented", "o2dev": "None"}
    chart = [{"row_id": ROW0 + 90_000 + k, "subject_id": FILLER, "hadm_id": FILLER, "icustay_id": FILLER,
              "itemid": i, "charttime": when, "storetime": when, "value": text.get(var, str(ce[var])),
              "valuenum": ce[var], "error": 0}
             for k, (var, ids) in enumerate(G["item_dicts"]["CE_ITEMS"].items()) for i in ids[:1]]
    labs = [{"row_id": ROW0 + 91_000 + k, "subject_id": FILLER, "hadm_id": FILLER, "itemid": i, "charttime": when,
             "value": "ART" if var == "g_spec" else "1", "valuenum": None if var == "g_spec" else 100.0}
            for k, (var, i) in enumerate(G["item_dicts"]["LAB_ITEMS"].items())]
    out = dict(db)
    out["CHARTEVENTS"] = _append(db["CHARTEVENTS"], chart)
    out["LABEVENTS"] = _append(db["LABEVENTS"], labs)
    out["OUTPUTEVENTS"] = _append(db["OUTPUTEVENTS"], [{"row_id": ROW0 + 92_000, "subject_id": FILLER, "hadm_id": FILLER,
                                                         "icustay_id": FILLER, "itemid": FOLEY, "charttime": when,
                                                         "storetime": when, "value": 100.0, "iserror": None}])
    return out


def run_scores(base: Base, var: dict, ts: list[int]) -> dict:
    """The notebook's cells for raw inputs, gases, the three scores and the window loop."""
    db = _filler(base, var["db"])
    with overlaid(db):
        con = duckdb.connect()
        pat = var["stay"].frames["patient"].iloc[0]
        age = min((base.intime - pd.Timestamp(pat.dob)).days / 365.25, 90)   # cell 3's input expression
        stays = pd.DataFrame({"icustay_id": [base.id, FILLER], "hadm_id": [base.hadm, FILLER],
                              "subject_id": [base.subject, FILLER], "intime": [base.intime, base.intime - pd.Timedelta(days=30)],
                              "age": [age, 60.0]})
        W = pd.DataFrame({"alias": "canary", "window_id": [f"w{t:05d}" for t in ts], "icustay_id": base.id,
                          "intime": base.intime, "age": age})
        W["T"] = W.intime + pd.to_timedelta(ts, unit="min")
        ns = {**G["scores_ns0"], "con": con, "stays": stays, "W": W}
        with contextlib.redirect_stdout(io.StringIO()):
            for i, src in enumerate(G["score_cells"]):
                exec(compile(src, f"LightGBM_vs_Clinical_Scores cell {i}", "exec"), ns)
    R = ns["W"]
    rows, views = ns["rows"], {}
    out = {}
    for t in ts:
        T = base.intime + pd.Timedelta(minutes=t)
        r = R[R.window_id == f"w{t:05d}"].iloc[0]
        cols = [c for c in R.columns if c not in ("alias", "window_id", "icustay_id", "intime", "T", "age")]
        o = {"R": _dumps({c: (None if pd.isna(r[c]) else r[c]) for c in cols})}
        for name, d in (*((f"CE {k}", v) for k, v in ns["CE_S"].items()), *((f"LAB {k}", v) for k, v in ns["LAB_S"].items()),
                        ("gas", ns["GAS_S"]), ("urine", ns["UO_S"]), ("GCS", ns["GCS_S"]), ("O2 device", ns["DEV_S"])):
            v = rows(d, base.id, T, 24)
            if "values" in v:
                v = v.assign(values=v["values"].map(sorted))
            o[f"rows readable at T: {name}"] = v.to_json(orient="records", date_format="iso", lines=True)
        o["kdigo_aki(T)"] = str(ns["kdigo_aki"](base.id, T))
        out[t] = o
    return out


# ================================================================= comparing

def _same(a, b) -> bool:
    if isinstance(a, dict):
        keys = set(a) | set(b)
        return all((np.isnan(a.get(k, np.nan)) and np.isnan(b.get(k, np.nan))) or a.get(k) == b.get(k) for k in keys)
    return a == b


def _diff(a, b, n=6) -> list[str]:
    """How b differs from a: "+" lines only b has, "-" lines only a has, a few of each."""
    if isinstance(a, dict):
        keys = sorted(set(a) | set(b), key=str)
        return [f"{k}: {a.get(k)} -> {b.get(k)}" for k in keys
                if not ((np.isnan(a.get(k, np.nan)) and np.isnan(b.get(k, np.nan))) or a.get(k) == b.get(k))][:n]
    sa, sb = set(a.splitlines()), set(b.splitlines())
    plus = [f"+ {x.strip()[:300]}" for x in b.splitlines() if x not in sa][:n]
    minus = [f"- {x.strip()[:300]}" for x in a.splitlines() if x not in sb][:n]
    return plus + minus or ["(same lines, other order)"]


def _changed(a, b) -> str:
    """Every line one side has and the other not, for finding a case's markers in."""
    if isinstance(a, dict):
        return " ".join(_diff(a, b, 10_000))
    sa, sb = set(a.splitlines()), set(b.splitlines())
    return "\n".join([x for x in b.splitlines() if x not in sa] + [x for x in a.splitlines() if x not in sb])


def _added(a, b) -> str:
    if isinstance(a, dict):
        return " ".join(_diff(a, b, 10_000))
    sa = set(a.splitlines())
    return "\n".join(x for x in b.splitlines() if x not in sa)


#: Positive controls the feature blocks show: (block, column, value the canary sets).
FEATURE_PC = {"chart": (("chartvitals", "fio2_last", 87.0), ("chartvitals", "temp_c_last", 39.37),
                        ("static", "weight_kg", 137.3)),
              "lab": (("labs_avail", "lab_crea_last", 7.37), ("labs_avail", "lab_lact_last", 17.37),
                      ("labs_avail", "lab_plt_last", 13.0)),
              "patient": (("static", "age", 37.0),),
              "monitor": (("raw", "HR_lag0", 173.0), ("raw", "SPO2_lag0", 73.0), ("raw", "HR_lag1", 173.0))}


def seen(consumer: str, a: dict, c: dict, source: str, markers=None) -> list[str]:
    """The readers of one consumer where a source's control (or edge row) shows."""
    out = []
    if consumer == "features":
        for block, col, value in FEATURE_PC.get(source, ()):
            if np.isclose(c[block].get(col, np.nan), value, atol=1e-3) and not np.isclose(a[block].get(col, np.nan), value, atol=1e-3):
                out.append(f"{block}.{col}")
        if source == "input_mv":
            out += [f"meds.{k}" for k in c["meds"] if c["meds"][k] == 1 and a["meds"].get(k) == 0]
        return sorted(set(out))
    if consumer == "scores" and source in ("input_mv", "patient", "procedure_mv"):
        ra, rc = json.loads(a["R"]), json.loads(c["R"])
        comp = {"input_mv": ("s_cv",), "patient": ("a_age",), "procedure_mv": ("s_resp",)}[source]
        return [f"R.{k}" for k in comp if ra.get(k) != rc.get(k)]
    for reader in c:
        if reader in a and isinstance(c[reader], str):
            added = _added(a[reader], c[reader])
            if any(_has(m, added) for m in (markers or PC_MARKERS.get(source, ()))):
                out.append(reader)
    return out


# ================================================================= one stay, every window

def run_stay(job: dict) -> dict:
    try:
        return _run_stay(job)
    except Exception:   # noqa: BLE001 - reported, the other stays go on
        import traceback
        return {"icustay_id": job["icustay_id"], "windows": [], "production": {}, "seconds": 0,
                "errors": [{"icustay_id": job["icustay_id"], "t": None, "error": traceback.format_exc(limit=8)[-3000:]}]}


def _run_stay(job: dict) -> dict:
    t_start = time.time()
    for d in G["tmp"].glob("feat_*"):
        shutil.rmtree(d, ignore_errors=True)
    base = Base(job["icustay_id"], job["run"], job["alias"])
    ts = sorted(job["ts"])
    cache = {}

    def variant(cases, t=None, want=CONSUMERS, tag="v"):
        """Every consumer on one version of the record. A (no cases) once per stay."""
        key = (tuple(sorted(c.key + c.side for c in cases)), t, tuple(want))
        if key in cache:
            return cache[key]
        var = materialise(base, cases)
        windows_ = ts if t is None else [t]
        res = {w: {} for w in windows_}
        feat_dir = None
        reaches_raw = any(c.source in ("monitor", "admission", "icustay") for c in cases)
        if "features" in want or ("console" in want and (reaches_raw or t is None or tag == "A")):
            feats, feat_dir = run_features(base, var, windows_, tag)
            for w in windows_:
                res[w]["features"] = feats[w]
        elif "console" in want:
            # raw_X depends on the monitor, ADMISSIONS (the grid's end) and ICUSTAYS only
            feat_dir = G["tmp"] / f"feat_A_{t}"
        if "console" in want:
            payload = console_payload(base, var)
            for w in windows_:
                res[w]["console"] = run_console(base, var, payload, w, feat_dir)
        if "agent" in want:
            for w in windows_:
                res[w]["agent"] = run_agent(base, var, w)
        if "scores" in want:
            sc = run_scores(base, var, windows_)
            for w in windows_:
                res[w]["scores"] = sc[w]
        cache[key] = res
        return res

    results, errors, A_all = [], [], {}
    for t in ts:
        try:
            A_all[t] = variant([], t, tag="A")[t]
            results.append(run_window(base, t, A_all[t], variant))
        except Exception as exc:   # noqa: BLE001 - one broken window is reported, not fatal
            import traceback
            errors.append({"icustay_id": base.id, "t": t, "error": traceback.format_exc(limit=6)[-2500:]})
    prod = reproduce_production(base, A_all, sorted(A_all))
    return {"icustay_id": base.id, "windows": results, "errors": errors, "production": prod,
            "seconds": time.time() - t_start}


def run_window(base: Base, t: int, A: dict, variant) -> dict:
    cases = build_cases(base, t)
    by = defaultdict(list)
    for c in cases:
        by[c.side].append(c)
    out = {"icustay_id": base.id, "t": t, "cases": {s: sorted({c.key for c in v}) for s, v in by.items()},
           "B": {}, "C": {}, "D": {}, "E": {}, "never": []}
    never = never_markers(cases)
    runs = {s: variant(by[s], t, tag=s)[t] for s in ("B", "C", "D0", "D1", "E")}
    runs["A"] = A
    for s, res in runs.items():
        for consumer, readers in res.items():
            for reader, o in readers.items():
                hit = [m for m in never if isinstance(o, str) and m in o]
                if hit:
                    out["never"].append({"variant": s, "consumer": consumer, "reader": reader, "markers": hit[:5]})

    # B: identical to A, else find the cases that make the difference
    for consumer in CONSUMERS:
        differs = {r: _diff(A[consumer][r], runs["B"][consumer][r]) for r in A[consumer]
                   if not _same(A[consumer][r], runs["B"][consumer][r])}
        cases_, evidence = attribute(t, consumer, A[consumer], runs["B"][consumer], by["B"],
                                     lambda cs, c=consumer: variant(cs, t, want=(c,), tag="Bx")[t][c],
                                     lambda cs: A[consumer]) if differs else ({}, {})
        out["B"][consumer] = {"differs": sorted(differs), "diff": differs, "cases": cases_, "evidence": evidence}

    # C: each source's control shows somewhere in the consumer, or the consumer does not read it
    for consumer in CONSUMERS:
        out["C"][consumer] = {s: seen(consumer, A[consumer], runs["C"][consumer], s)
                              for s in sorted({c.source for c in by["C"]})}

    # D: a neutral and a marked future read the same; each pair must reach the reader at all
    pairs = sorted({c.pair for c in by["D0"]})
    for consumer in CONSUMERS:
        d0, d1 = runs["D0"][consumer], runs["D1"][consumer]
        rec = {pair: {"reached": pair_reached(consumer, pair, A[consumer], d0), "differs": [], "diff": {}}
               for pair in pairs}
        if any(not _same(d0[r], d1[r]) for r in d0):
            # pairs stand in for cases: D1 against D0, each with the pairs that are left
            groups = [Case("pair", pair, "D", marks=PAIR_MARKERS[pair] + tuple(
                m for c in by["D1"] + by["D0"] if c.pair == pair for m in _case_markers(c))) for pair in pairs]
            pick = lambda side, cs: [c for c in by[side] if c.pair in {g.case for g in cs}]
            hits, evidence = attribute(t, consumer, d0, d1, groups,
                             lambda cs, c=consumer: variant(pick("D1", cs), t, want=(c,), tag="Dp1")[t][c],
                             lambda cs, c=consumer: variant(pick("D0", cs), t, want=(c,), tag="Dp0")[t][c])
            for reader, keys in hits.items():
                for key in keys:
                    pair = key.split(": ", 1)[1]
                    rec[pair]["differs"].append(reader)
                    rec[pair]["diff"][reader] = evidence.get(key, {}).get(reader) or _diff(d0[reader], d1[reader])
        out["D"][consumer] = rec

    # E: rows exactly at the edge, shown or not, per source
    for consumer in CONSUMERS:
        out["E"][consumer] = {s: seen(consumer, A[consumer], runs["E"][consumer], s)
                              for s in sorted({c.source for c in by["E"]})}

    out["lab_canaries"] = lab_report(base, by["C"], t)
    gt = materialise(base, [c for c in by["B"] if c.source == "ground truth"])["stay"].gt
    out["gt_reached"] = "CANARY-gt-diagnosis" in json.dumps(gt.coded_diagnoses(), default=str)
    return out


def pair_reached(consumer: str, pair: str, a: dict, d0: dict) -> list[str]:
    """The readers that show the D0 event at all - else D1 == D0 proves nothing."""
    if consumer == "features":
        return [f"meds.{k}" for k in d0["meds"] if d0["meds"][k] != a["meds"].get(k)] if pair == "infusion running" else []
    if consumer == "scores":
        view = {"infusion running": None, "GCS carried forward": "rows readable at T: GCS",
                "gas with chart rows filed after t": "rows readable at T: gas"}.get(pair, "-")
        if view is None:
            return ["R.s_cv"] if json.loads(a["R"]).get("s_cv") != json.loads(d0["R"]).get("s_cv") else []
        return [view] if view in d0 and d0[view] != a.get(view) else []
    return [r for r in d0 if isinstance(d0[r], str) and r in a
            and any(_has(m, _added(a[r], d0[r])) for m in PAIR_MARKERS[pair])]


def _has(mark: str, text: str) -> bool:
    """``mark`` in ``text`` as a whole token: lab canary 6.15 is not in a temperature mean of 36.155,
    monitor 173 not in row id 900000173. A mark ending in "-" is a prefix (CANARY-chart-)."""
    tail = ("" if mark.endswith("-") else r"(?![\w./+-])" if mark.startswith("CANARY-")
            else r"(?![\w/+]|\.\d)")
    head = r"(?<![\w.])" if mark[:1].isalnum() else ""
    return re.search(rf"{head}{re.escape(mark)}{tail}", text) is not None


def _case_markers(c: Case) -> tuple:
    found = re.findall(r"CANARY-[\w./+-]+", json.dumps({k: v for k, v in c.__dict__.items() if k != "marks"},
                                                     default=str))
    return tuple(sorted(set(found))) + tuple(c.marks)


def attribute(t, consumer, ref: dict, got: dict, cases: list, run, ref_run) -> tuple[dict, dict]:
    """Which cases make ``got`` differ from ``ref`` for one consumer, and the lines that show it.

    A marker only one case carries, found in the changed lines, names that case. The rest are
    rerun together (``run(cases)`` against ``ref_run(cases)``); if they still change something,
    each is rerun alone - those whose shared markers show first, else source by source.
    A changed reader no marker names, with the rest clean, is put on the named cases.
    Returns {reader: [case]}, {case: {reader: [line]}}."""
    readers = [r for r in ref if not _same(ref[r], got[r])]
    marks = {c.key: set(_case_markers(c)) for c in cases}
    owners = Counter(m for v in marks.values() for m in v)
    changed = {r: _changed(ref[r], got[r]) for r in readers}
    hits, evidence = defaultdict(set), defaultdict(dict)
    for r in readers:
        for c in cases:
            own = [m for m in marks[c.key] if owners[m] == 1 and _has(m, changed[r])]
            if own:
                hits[r].add(c.key)
                evidence[c.key][r] = [x[:400] for x in changed[r].splitlines() if any(_has(m, x) for m in own)][:4]
    explained = {k for v in hits.values() for k in v}
    rest = [c for c in cases if c.key not in explained]

    def differs(cs):
        a, b = ref_run(cs), run(cs)
        return [r for r in readers if not _same(a[r], b[r])]
    if not rest or not differs(rest):
        # a changed reader no marker names: one of the named cases did it, rerun each alone
        for r in [r for r in readers if not hits[r]]:
            for c in [c for c in cases if c.key in explained]:
                a, b = ref_run([c]), run([c])
                if not _same(a[r], b[r]):
                    hits[r].add(c.key)
                    evidence[c.key][r] = _diff(a[r], b[r], 4)
        return {r: sorted(v) for r, v in hits.items()}, dict(evidence)
    shared = [c for c in rest if any(_has(m, changed[r]) for r in readers for m in marks[c.key])]
    if shared and not differs([c for c in rest if c not in shared]):
        suspects = shared
    else:
        suspects = []
        for source in sorted({c.source for c in rest}):
            group = [c for c in rest if c.source == source]
            if differs(group):
                suspects += group
    for c in suspects:
        for r in differs([c]):
            hits[r].add(c.key)
            evidence[c.key][r] = _diff(ref_run([c])[r], run([c])[r], 4)
    return {r: sorted(v) for r, v in hits.items()}, dict(evidence)


def lab_report(base: Base, pcs, t) -> list[dict]:
    """The agent's _lab_rows on the controls: their row_ids are new, so the median by name applies."""
    var = materialise(base, [c for c in pcs if c.source == "lab"])
    clock = G["tasked_clock"](base.id, var["stay"].intime, t, mode=G["status"].STATUS_MODE, grace=G["status"].STATUS_GRACE)
    rows = G["fetch"]._lab_rows(var["stay"], clock)
    rows = rows[rows.row_id >= ROW0] if not rows.empty else rows
    raw = var["stay"].lab.set_index("row_id").charttime
    return [{"name": f"{r['label']} ({r['fluid']})", "basis": r["_result_basis"],
             "delay_min": round(float(r["_available_offset"] - r["_offset"]), 3),
             "median_by_name": G["availability"].lab_delay_by_name(f"{r['label']} ({r['fluid']})"),
             "shift_min": round(float(r["_offset"] - (raw[r["row_id"]] - base.intime).total_seconds() / 60), 3)}
            for r in rows.to_dict("records")]


def reproduce_production(base: Base, A_all: dict, ts) -> dict:
    """A's feature rows against work_gold_all, the matrices the arm-B model was trained on."""
    out = {}
    for b in ("raw", "circews", "ecg", "chartvitals", "labs_avail", "static", "clockfeat"):
        cols = pd.read_parquet(WORK / f"{b}_cols.parquet").iloc[:, 0].tolist()
        X = np.load(WORK / f"{b}_X.npy", mmap_mode="r")
        bad = 0
        for t in ts:
            r = base.prod_rows.get(t)
            if r is None:
                bad += 1
                continue
            prod = dict(zip(cols, map(float, X[r])))
            mine = A_all[t]["features"][b]
            keys = set(prod) | set(mine)
            bad += not all(np.isclose(prod.get(k, np.nan), mine.get(k, np.nan), rtol=1e-5, atol=1e-5, equal_nan=True)
                           for k in keys)
        out[b] = {"windows": len(ts), "differ": bad}
    return out


# ================================================================= report

ORDER_ONLY = ["(same lines, other order)"]


def summarise(results: list[dict], meta: dict) -> dict:
    """Same lines in another order (ties a sort leaves open) is listed apart: no content crossed the edge."""
    windows_ = [w for r in results for w in r["windows"]]
    n = len(windows_)
    matrix, order_only = [], Counter()
    keys = sorted({k for w in windows_ for k in w["cases"].get("B", [])})
    for consumer in CONSUMERS:
        for key in keys:
            source, case = key.split(": ", 1)
            tested = [w for w in windows_ if key in w["cases"].get("B", [])]
            src = "monitor" if source == "monitor" else source
            exercised = [w for w in tested if w["C"][consumer].get(src)] if src != "ground truth" else []
            hit = {id(w): [r for r, v in w["B"][consumer]["cases"].items()
                           if key in v and w["B"][consumer]["diff"].get(r) != ORDER_ONLY] for w in tested}
            failed = [w for w in tested if hit[id(w)]]
            order_only.update((consumer, "B", key, r) for w in tested for r, v in w["B"][consumer]["cases"].items()
                              if key in v and w["B"][consumer]["diff"].get(r) == ORDER_ONLY)
            if source == "ground truth":
                status = ("fail" if failed else "pass (never read; injection reached stay.gt in "
                          f"{sum(w['gt_reached'] for w in tested)}/{len(tested)})") if consumer == "agent" else "not read"
            elif failed:
                status = "fail"
            elif src not in READS[consumer]:
                status = "not read" if not exercised else "pass"
            elif exercised:
                status = "pass"
            else:
                status = "not exercised"
            matrix.append({"consumer": consumer, "source": source, "case": case, "side": "B",
                           "windows": len(tested), "exercised": len(exercised) if source != "ground truth" else None,
                           "failed": len(failed), "status": status,
                           "readers": dict(Counter(r for w in failed for r in hit[id(w)])),
                           "example": _example(failed, consumer, key) if failed else None})
    pairs = sorted({p for w in windows_ for p in w["D"].get("agent", {})})
    for consumer in CONSUMERS:
        for pair in pairs:
            recs = [(w, w["D"][consumer][pair]) for w in windows_ if pair in w["D"][consumer]]
            differs = {id(w): [x for x in r["differs"] if r["diff"].get(x) != ORDER_ONLY] for w, r in recs}
            order_only.update((consumer, "D", pair, x) for w, r in recs for x in r["differs"] if x not in differs[id(w)])
            failed = [(w, r) for w, r in recs if differs[id(w)]]
            reached = [w for w, r in recs if r["reached"] or differs[id(w)]]
            status = "fail" if failed else "pass" if reached else "not read"
            matrix.append({"consumer": consumer, "source": pair, "case": "future part of something running/pending at t",
                           "side": "D", "windows": len(recs), "exercised": len(reached), "failed": len(failed),
                           "status": status, "readers": dict(Counter(x for w, _ in failed for x in differs[id(w)])),
                           "example": ({"icustay_id": failed[0][0]["icustay_id"], "t": failed[0][0]["t"],
                                        "readers": differs[id(failed[0][0])],
                                        "diff": {k: v for k, v in list(failed[0][1]["diff"].items())[:3]}}
                                       if failed else None)})
    pcs = {c: {s: sum(bool(w["C"][c].get(s)) for w in windows_) for s in sorted({s for w in windows_ for s in w["C"][c]})}
           for c in CONSUMERS}
    pc_readers = {c: {s: dict(Counter(r for w in windows_ for r in w["C"][c].get(s, []))) for s in pcs[c]} for c in CONSUMERS}
    edge = {c: {s: sum(bool(w["E"][c].get(s)) for w in windows_) for s in sorted({s for w in windows_ for s in w["E"][c]})}
            for c in CONSUMERS}
    edge_readers = {c: {s: dict(Counter(r for w in windows_ for r in w["E"][c].get(s, []))) for s in edge[c]} for c in CONSUMERS}
    never = [dict(icustay_id=w["icustay_id"], t=w["t"], **x) for w in windows_ for x in w["never"]]
    unattributed = [dict(icustay_id=w["icustay_id"], t=w["t"], consumer=c, readers=w["B"][c]["differs"])
                    for w in windows_ for c in CONSUMERS if w["B"][c]["differs"] and not w["B"][c]["cases"]]
    edge_rows = []
    for c, rules in EDGE_RULE.items():
        for src, rule in rules.items():
            tested = [w for w in windows_ if src in w["E"][c]]
            shown = sum(bool(w["E"][c][src]) for w in tested)
            reach = sum(bool(w["C"][c].get(src)) for w in tested)
            verdict = ("deviates" if (rule == "hidden" and shown) or (rule == "shown" and reach and not shown)
                       else "as documented")
            edge_rows.append(dict(consumer=c, source=src, rule=rule, windows=len(tested), shown=shown,
                                  control_shown=reach, verdict=verdict))
    unexercised = sorted({(c, s) for c in CONSUMERS for s in READS[c] if pcs[c].get(s, 0) == 0})
    labs = Counter((x["name"], x["basis"], x["delay_min"], x["median_by_name"], x["shift_min"])
                   for w in windows_ for x in w["lab_canaries"])
    prod = defaultdict(lambda: [0, 0])
    for r in results:
        for b, v in r["production"].items():
            prod[b][0] += v["windows"]
            prod[b][1] += v["differ"]
    leaks = [m for m in matrix if m["status"] == "fail"]
    return {**meta, "windows": n, "stays": len(results),
            "verdict": "FAIL" if leaks or never or unexercised or unattributed or meta["errors"] else "PASS",
            "matrix": matrix, "never_markers_seen": never[:200], "n_never_markers_seen": len(never),
            "positive_controls_seen": pcs, "positive_controls_by_reader": pc_readers,
            "edge_shown": edge, "edge_by_reader": edge_readers, "edge_rules": edge_rows,
            "unattributed_b_differences": unattributed,
            "order_only": [dict(zip(("consumer", "side", "case", "reader"), k), windows=v)
                           for k, v in sorted(order_only.items())],
            "consumer_source_never_exercised": [list(x) for x in unexercised],
            "lab_canary_delays": [dict(zip(("name", "basis", "delay_min", "median_by_name", "shift_min"), k), windows=v)
                                  for k, v in sorted(labs.items())],
            "a_reproduces_work_gold_all": {b: {"windows": v[0], "differ": v[1]} for b, v in prod.items()},
            "errors": meta["errors"]}


def _example(failed, consumer, key):
    w = failed[0]
    readers = [r for r, v in w["B"][consumer]["cases"].items() if key in v]
    ev = w["B"][consumer].get("evidence", {}).get(key, {})
    return {"icustay_id": w["icustay_id"], "t": w["t"], "readers": readers,
            "diff": {r: ev.get(r) or w["B"][consumer]["diff"].get(r) for r in readers[:3]}}


def write_md(rep: dict, path: Path):
    L = [f"# Canary test - {rep['built']}", "",
         f"`{rep['command']}` - {rep['windows']} windows, {rep['stays']} stays, {rep['runtime_min']:.1f} min, "
         f"{rep['workers']} workers. Verdict: **{rep['verdict']}**.", "",
         f"Availability rule: {rep['availability']}.", "",
         "## Consumer x source x edge case", "",
         "B = canary after the edge (must equal A); D = something running/pending at t whose future part "
         "differs (D1 must equal D0). *exercised* = windows where the source's positive control showed in "
         "that consumer, so the B result there means something.", "",
         "| consumer | source | case | windows | exercised | failed | status |", "|---|---|---|---|---|---|---|"]
    for m in rep["matrix"]:
        L.append(f"| {m['consumer']} | {m['source']} | {m['case']} | {m['windows']} | "
                 f"{'' if m['exercised'] is None else m['exercised']} | {m['failed']} | {m['status']} |")
    L += ["", "## Failures", ""]
    fails = [m for m in rep["matrix"] if m["status"] == "fail"]
    for m in fails:
        e = m["example"]
        L.append(f"- **{m['consumer']} / {m['source']} / {m['case']}** ({m['failed']} windows; readers "
                 f"{', '.join(f'{r} {k}' for r, k in m['readers'].items())}), e.g. stay "
                 f"{e['icustay_id']} t={e['t']} min:")
        for r, d in (e.get("diff") or {}).items():
            L.append(f"  - {r}: `{' | '.join(d or [])[:400]}`")
    if rep["n_never_markers_seen"]:
        L.append(f"- forbidden markers seen {rep['n_never_markers_seen']} times, first: {rep['never_markers_seen'][:3]}")
    if not fails and not rep["n_never_markers_seen"]:
        L.append("None.")
    if rep["order_only"]:
        L += ["", "Same lines in another order (tied sort keys; no content crossed the edge, so not a failure):", ""]
        L += [f"- {x['consumer']} {x['side']} {x['case']} / {x['reader']}: {x['windows']} windows" for x in rep["order_only"]]
    L += ["", "## Positive controls (windows where each source's control showed, per consumer)", ""]
    for c, d in rep["positive_controls_seen"].items():
        L.append(f"- {c}: " + ", ".join(f"{s} {n}" for s, n in d.items()))
    L += ["", f"Expected but never exercised: {rep['consumer_source_never_exercised'] or 'none'}", ""]
    if rep["unattributed_b_differences"]:
        L += [f"B differences no case explains: {len(rep['unattributed_b_differences'])}, first "
              f"{rep['unattributed_b_differences'][:3]}", ""]
    L += ["## Rows exactly at the edge (E)", "",
          "The admissible side of the boundary; B holds the other (+1 s). Shown = the row reaches the output.", "",
          "| consumer | source | documented | windows | shown | control shown | |", "|---|---|---|---|---|---|---|"]
    for e in rep["edge_rules"]:
        L.append(f"| {e['consumer']} | {e['source']} | {e['rule']} | {e['windows']} | {e['shown']} | "
                 f"{e['control_shown']} | {e['verdict']} |")
    L += ["", "## Lab canaries (fresh row_ids)", ""]
    for x in rep["lab_canary_delays"]:
        L.append(f"- {x['name']}: {x['basis']}, delay {x['delay_min']} min (median by name {x['median_by_name']}), "
                 f"clock shift {x['shift_min']} min - {x['windows']} windows")
    L += ["", "## Harness: A against work_gold_all", ""]
    for b, v in rep["a_reproduces_work_gold_all"].items():
        L.append(f"- {b}: {v['differ']} of {v['windows']} windows differ")
    L += ["", "## Not covered", ""] + [f"- {x}" for x in rep["not_covered"]]
    if rep["errors"]:
        L += ["", "## Errors", ""] + [f"- stay {e['icustay_id']} t={e['t']}: `{e['error'].splitlines()[-1]}`"
                                       for e in rep["errors"][:20]]
    path.write_text("\n".join(L) + "\n")


NOT_COVERED = [
    "Arm-B tool (mimic_vitals_model): a lookup into precomputed loso_predictions.parquet; no canary reaches it. "
    "Its inputs are the feature builders tested here, and A is checked against work_gold_all.",
    "LightGBM_vs_Clinical_Scores.ipynb section 5c (ventilated/sedated flags, cell with SEDATION): the cell also "
    "evaluates and writes results, so it is not exec'd; the scores in section 4 are.",
    "Console payloads on disk predate the lab clock (no 'lab_clock' key); the test rebuilds them with today's "
    "extract.py, as the official round will. The console's own +60 min shift for old payloads is not exercised.",
    "Console reads INPUTEVENTS_CV only for CareVue stays; the cohort is MetaVision-only.",
    "Date-only rows dated so that their day ends exactly at t: no window edge falls on 23:59.",
    "Monitor canaries change samples of the stay's real records; a stay or minute without a record is not exercised.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, help="quick mode: this many stays, stratified")
    parser.add_argument("--stays", type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--windows-per-stay", type=int, help="debug: only the first k windows of each stay")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path, help="keep each finished stay here and reuse it on the next run, "
                        "so a crash (an OOM-killed worker) costs one stay, not the run; delete it after")
    args = parser.parse_args()
    W = windows()
    stays = args.stays or (stratified(W, args.n) if args.n else sorted(W.icustay_id.unique()))
    jobs = []
    for s in stays:
        w = W[W.icustay_id == s]
        ts = sorted(w.end_min.astype(int))[: args.windows_per_stay or None]
        jobs.append({"icustay_id": int(s), "run": w.run.iat[0], "alias": w.alias.iat[0], "ts": ts})
    print(f"canary test: {sum(len(j['ts']) for j in jobs)} windows, {len(jobs)} stays, {args.workers} workers", flush=True)
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="canary_")
    results, todo = [], jobs
    if args.cache:                                       # same stay, same windows -> reuse
        args.cache.mkdir(parents=True, exist_ok=True)
        hit = {j["icustay_id"]: pickle.loads(f.read_bytes()) for j in jobs
               if (f := args.cache / f"{j['icustay_id']}.pkl").exists()}
        hit = {s: c["result"] for s, c in hit.items() if c["ts"] == next(j["ts"] for j in jobs if j["icustay_id"] == s)}
        results, todo = list(hit.values()), [j for j in jobs if j["icustay_id"] not in hit]
        print(f"  {len(hit)} stays from {args.cache}", flush=True)
    ts = {j["icustay_id"]: j["ts"] for j in jobs}

    def keep(r: dict) -> None:
        results.append(r)
        if args.cache and not r["errors"]:
            (args.cache / f"{r['icustay_id']}.pkl").write_bytes(pickle.dumps({"ts": ts[r["icustay_id"]], "result": r}))
        print(f"  {len(results)}/{len(jobs)} stays, {time.time() - t0:.0f} s", flush=True)
    try:
        if args.workers == 1:
            init_worker(tmp)
            for j in todo:
                keep(run_stay(j))
        else:   # a killed worker raises BrokenProcessPool here; multiprocessing.Pool would wait forever
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=init_worker,
                                     initargs=(tmp,)) as ex:
                for f in as_completed([ex.submit(run_stay, j) for j in todo]):
                    keep(f.result())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.path.insert(0, str(SRC))
    import mimic_availability as availability
    errors = [e for r in results for e in r["errors"]]
    meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "command": "python tools/canary_test.py" + " ".join(
        [""] + sys.argv[1:]), "interpreter": sys.executable, "workers": args.workers,
            "mode": "quick" if args.n else "stays" if args.stays else "all", "stays_from_cache": len(jobs) - len(todo),
            "runtime_min": (time.time() - t0) / 60, "availability": availability.describe(), "errors": errors,
            "not_covered": NOT_COVERED, "seconds_per_stay": {r["icustay_id"]: round(r["seconds"]) for r in results}}
    rep = summarise(sorted(results, key=lambda r: r["icustay_id"]), meta)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    write_md(rep, OUT / "report.md")
    print(f"\n{rep['verdict']}: {sum(m['status'] == 'fail' for m in rep['matrix'])} failing rows, "
          f"{rep['n_never_markers_seen']} forbidden markers, {len(rep['consumer_source_never_exercised'])} "
          f"consumer/source pairs never exercised, {len(errors)} errors; {rep['runtime_min']:.1f} min -> {OUT}/report.md")
    sys.exit(0 if rep["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
