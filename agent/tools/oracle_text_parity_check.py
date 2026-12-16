#!/usr/bin/env python
"""Information parity, Oracle -> agent, on the PRINTED text: is every record the Oracle reads up to a window end also in
the text the agent's reading tools print at that end?

    .venv-wfdb/bin/python tools/oracle_text_parity_check.py                        # parity_pilot_v9 (payload icu-gold-v4)
    .venv-wfdb/bin/python tools/oracle_text_parity_check.py --run parity_pilot_v8   # the 03.12. check (payload v3)

oracle_parity_check.py compares the rows the tools admit; this one compares the text they print. First version
(2026-12-03): nursing findings and administrations only. Since 2026-12-04
every record of the payload: chart items, labs, outputs, procedures, cultures, orders, service, notes, the monitor's
half-hour lines and minute blocks.

Oracle side: the parity payloads of the 8 physician-check patients, every labelled window end, records the shared
availability rule admits (oracle/tools/label_review_gui.agent_can_read). Agent side: the reading tools of arm A
and the handover at that end, as printed. Tables are read cell by cell (time, column, value) and multi-finding lines
finding by finding. A record counts as

  printed      one printed line names its item (label or table column) with its value and its time;
  undated      item and value are printed, but not at this record's time: a nursing finding is shown when first
               charted and whenever it changed (an unchanged repeat is not), a lab value sits in the 'earlier' list
               without its time, a setting is shown as the latest only;
  not printed  the value is nowhere next to its item (or the item is nowhere).

Since 2026-12-06 the agent prints every chart item of the Oracle's chart rule, every earlier lab result with its draw
time and every change of a setting, so 'undated' is left with the unchanged repeats of a finding (by design) and the
latest urine results, whose one time stands in the specimen's header. The same day the check learnt two things it read
wrongly: a value as charted ('.5' is the record's 0.5) and a finding whose value holds a semicolon ('Vascular wound;
venous'; a line of findings is split only before a 'Label:'). Since the evening of 2026-12-06 the tools print a
checkbox's 1 / 0 as yes / no and a label without MetaVision's build marker ('Safety Measures_U_1' as 'Safety
Measures'); the check reads both through the agent's own display_value and display_label.

Since 2026-12-07 the shared rule reaches back 48 h before ICU admission, as the agent's tools have since 2026-11-27
(it stayed at 24 h, so the Oracle's records of 48-24 h before the unit door went unchecked), and admits the
discharge summaries of earlier admissions, which Notes prints since that day.

Administrations count as printed when the drug and the time stand on one CurrentTherapy line (2026-12-03 rule); bags,
vials and zero amounts are not printed by design, as are order lines of a vehicle. Notes count by their 6-word
shingles (the agent's notes drop headers and re-wrap the text). Labels are never read. Writes counts and item names
only (no stay ids) to checks/oracle_text_parity/report.md and report.json.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import re
import sys
import types
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
sys.path.insert(0, str(PORT / "src"))
sys.path.insert(0, str(ROOT / "oracle" / "src"))
try:
    import jsonschema  # noqa: F401
except ImportError:                       # label_review_gui imports contract; nothing is validated here
    _stub = types.ModuleType("jsonschema"); _stub.Draft202012Validator = object; sys.modules["jsonschema"] = _stub

import mimic_fetch as fetch  # noqa: E402
import mimic_handoff as handoff  # noqa: E402
import mimic_render as render  # noqa: E402
import mimic_tool_execs as execs  # noqa: E402
import mimic_tools  # noqa: E402
import status_assessment as status  # noqa: E402
from mimic_clock import format_offset, tasked_clock  # noqa: E402
from mimic_source import MimicSource  # noqa: E402

OUT = PORT / "checks" / "oracle_text_parity"
_spec = importlib.util.spec_from_file_location("label_review_gui", ROOT / "oracle/tools/label_review_gui.py")
gui = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(gui)
TOOLS = [m.__name__ for m in mimic_tools.tools_for_arm("A") if m.__name__ != "Finish"]
VENT_COLUMN = dict(fetch.VENT_TABLE_ITEMS)                       # itemid -> RespiratorySupport table column
FLOW_COLUMN = {**render._MONITOR_SHORT, **render._CHART_SHORT}   # concept -> Vitals flowsheet column
FRAME = {"CHARTEVENTS": "chart", "LABEVENTS": "lab", "OUTPUTEVENTS": "output", "PROCEDUREEVENTS": "procedure_mv",
         "INPUTEVENTS": "input_mv"}
OFFSET = re.compile(r"(-?)(\d+) h(?: (\d+) min)?|(-?)(\d+) min")
HMM = re.compile(r"(?<![\d:.])([+-]?)(\d{1,3}):(\d{2})(?!\d)")
LEVELS = ("printed", "undated", "not_printed")


# ------------------------------------------------------------------ the agent's text
def times_in(line: str) -> set[int]:
    """Every time a printed line states, in minutes after ICU admission ('3 h 5 min after ICU admission', '+3:05')."""
    out = set()
    if "ICU admission" in line:
        before = "before ICU admission" in line
        for m in OFFSET.finditer(line):
            if m.group(2) is not None:
                v, neg = int(m.group(2)) * 60 + int(m.group(3) or 0), m.group(1) == "-"
            else:
                v, neg = int(m.group(5)), m.group(4) == "-"
            out.add(-v if (neg or before) else v)
        if "at ICU admission" in line:
            out.add(0)
    for m in HMM.finditer(line):
        v = int(m.group(2)) * 60 + int(m.group(3))
        out.add(-v if m.group(1) == "-" else v)
    return out


def record_times(t: float) -> set[int]:
    """The times a record at ``t`` may be printed under: its minute, and the 15-/5-minute point of a flowsheet."""
    t = float(t)
    keys = {math.floor(t), int(round(t)), int(t)}
    keys |= {int(math.floor(t / every) * every) for every in (15, 5)}
    return keys


def printed_lines(tool: str, text: str) -> list[tuple[str, str]]:
    """The tool's text line by line; a table row becomes one 'time column: cell' line per filled cell, and a line of
    findings ('- 3:05  A: x; B: y') one line per finding."""
    out, block, widths, names = [], False, None, None
    for ln in text.splitlines():
        if ln.startswith("```"):
            block, widths = not block, None
            continue
        if block:
            if widths is None:
                starts = [m.start() for m in re.finditer(r"(?:^|(?<=  ))\S", ln)]
                names = [ln[a:b].strip() for a, b in zip(starts, starts[1:] + [len(ln) + 1])]
                widths = [b - a - 2 for a, b in zip(starts, starts[1:])] + [10 ** 6]
                continue
            if set(ln.strip()) <= {"-", " "}:
                continue
            cells = _cells(ln, widths)
            if not cells or not re.match(r"^[+-]?\d+:\d{2}$", cells[0]):
                out.append((tool, ln))
                continue
            out += [(tool, f"{cells[0]} {name}: {cell}") for name, cell in zip(names[1:], cells[1:])
                    if cell and cell != "-"]
            continue
        m = re.match(r"^- ([+-]?\d+:\d{2})  (.*)$", ln)
        if m and ";" in m.group(2):
            # split before each 'Label: ' only, so a value with a semicolon ('Vascular wound; venous') stays whole
            out += [(tool, f"- {m.group(1)}  {seg}") for seg in re.split(r"; (?=[^;]*?: )", m.group(2))]
            continue
        out.append((tool, ln))
    return out


def _cells(row: str, widths: list[int]) -> list[str]:
    """A fixed-width row whose cells may overflow their column (a/b/c readings): ljust pads a short cell to the
    width and never cuts a long one, and two spaces separate the cells, so the row is read cell by cell."""
    cells, pos = [], 0
    for w in widths:
        if pos >= len(row):
            break
        stop = pos + w
        while stop < len(row) and row[stop] != " ":
            stop += 1
        cells.append(row[pos:stop].strip())
        pos = stop + 2
    return cells


def _no_rhythm(line: str) -> str:
    """An ECG line without the nurse-charted rhythm (the Oracle reads a rhythm stored after the end in hindsight)."""
    return re.sub(r"rhythm .*?\(charted [^)]*\)( \| )?", "", line).replace("ECG:  | ", "ECG: ").strip()


def agent_text(stay, icu: int, end: int) -> dict[str, str]:
    clock = tasked_clock(icu, stay.intime, end, mode=status.STATUS_MODE, grace=status.STATUS_GRACE)
    ctx = execs.ToolContext(stay=stay, clock=clock)
    texts = {}

    async def everything():
        for name in TOOLS:
            texts[name] = str(await execs.TOOL_EXECUTORS[name](ctx))
    asyncio.run(everything())
    texts["handover"] = handoff.build_handoff(stay, tasked_clock(icu, stay.intime, end, mode=status.STATUS_MODE,
                                                                grace=status.STATUS_GRACE)).as_text()
    return texts


# ------------------------------------------------------------------ the Oracle's records
def _variants(v) -> list[str]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return [str(v).strip()] if v is not None and str(v).strip() and str(v).lower() != "nan" else []
    if math.isnan(x):
        return []
    out = {f"{x:g}", f"{round(x, 2):g}", f"{round(x, 1):g}", f"{round(x):g}", f"{round(x, 3):g}", f"{round(x, 4):g}"}
    if isinstance(v, str) and v.strip():           # the chart's own string, e.g. '.5' (printed as charted; 2026-12-06)
        out.add(v.strip())
    if 0 < x <= 1:                                     # FiO2 as a fraction, printed as a percentage
        out |= {f"{x * 100:g}", f"{round(x * 100):g}"}
    return sorted(out)


def value_patterns(values) -> list[re.Pattern]:
    pats = []
    for v in values:
        for s in _variants(v):
            numeric = re.fullmatch(r"-?(\d+(\.\d+)?|\.\d+)(e[+-]?\d+)?", s) is not None
            word = s.lower() in ("yes", "no")          # a checkbox as printed: a word of its own, not 'no' in 'normal'
            pats.append(re.compile((r"(?<![\d.])" + re.escape(s) + r"(?!\.?\d)") if numeric
                                   else (r"\b" + s + r"\b") if word else re.escape(s), re.I))
    return pats


def item_name(name: str) -> str:
    name = str(name or "")
    for prefix in ("IN ", "OUT ", "PROC ", "CULTURE "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return re.sub(r"\s*\((Blood|Urine|Other Body Fluid|Ascites|Pleural|Joint Fluid|Cerebrospinal Fluid \(CSF\))\)$",
                  "", name).strip()


# ------------------------------------------------------------------ the check
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="parity_pilot_v9", help="oracle/runs/<name> with parity payloads")
    args = parser.parse_args()
    run = ROOT / "oracle" / "runs" / args.run
    man = json.loads((run / "manifest.json").read_text())["patients"]
    src = MimicSource()
    per_item = defaultdict(Counter)        # (table, item) -> level counts
    where = defaultdict(Counter)           # (table, item) -> tool that printed it
    category = defaultdict(set)            # (table, item) -> D_ITEMS category
    t = Counter()
    for entry in man:
        case = gui.Case(run / entry["alias"], entry)
        icu = int(entry["icustay_id"])
        stay = src.load_stay(icu)
        frames = {k: v.drop_duplicates("row_id").set_index("row_id") for k, v in stay.frames.items()
                  if isinstance(v, pd.DataFrame) and "row_id" in v.columns}
        frames["chart"] = fetch._labelled_chart(stay, stay.chart).drop_duplicates("row_id").set_index("row_id")
        d_items = stay.dictionaries["d_items"]
        d_category = dict(zip(d_items["itemid"], d_items["category"]))
        for end in entry["window_ends_min"]:
            end = int(end); t["windows"] += 1
            texts = agent_text(stay, icu, end)
            for name, text in texts.items():
                t[f"chars_max_{name}"] = max(t[f"chars_max_{name}"], len(text))
            lines = [x for name, text in texts.items() for x in printed_lines(name, text)]
            low = [ln.lower() for _, ln in lines]
            alltext = "\n".join(low)
            at = defaultdict(list)
            for i, (_, ln) in enumerate(lines):
                for k in times_in(ln):
                    at[k].append(i)
            words = re.findall(r"[a-z0-9]+", alltext)
            shingles = {" ".join(words[i:i + 6]) for i in range(len(words) - 5)}
            therapy = texts["CurrentTherapy"].splitlines()

            # the bedside monitor: half-hour lines and minute blocks, same renderer on both sides
            for m in case.payload.get("monitor", []):
                if m["a"] >= end:
                    continue
                for sub in m["text"].splitlines():
                    t["monitor_lines"] += 1
                    if sub in texts["Vitals"]:
                        continue
                    kind = lambda ln: (ln.split("|")[0], "ECG:" in ln)          # noqa: E731
                    same = [ln for ln in texts["Vitals"].splitlines() if "|" in ln and kind(ln) == kind(sub)]
                    rhythm_only = bool(same) and _no_rhythm(same[0]) == _no_rhythm(sub)
                    t["monitor_lines_rhythm_charted_later" if rhythm_only else "monitor_lines_other"] += 1
                    if not rhythm_only:                    # patient values: printed for the reader, never written
                        print(f"monitor line differs:\n  Oracle {sub}\n  agent  {same[0] if same else None}", file=sys.stderr)
            for r in case.payload.get("monitor_raw", []):
                if r["a"] >= end:
                    continue
                own = int(r["a"]) == end - 1
                t["minute_blocks_own_window" if own else "minute_blocks_earlier_window"] += 1
                if own and r["text"] not in texts["Vitals"]:
                    t["minute_blocks_own_window_differ"] += 1
                    diff = [x for x in r["text"].splitlines() if x not in texts["Vitals"]]
                    print(f"minute block differs ({entry['alias']}, end {end}):", *diff[:3], sep="\n  ", file=sys.stderr)

            for r in case.records:
                if r.get("t") is None or not gui.agent_can_read(r, end):
                    continue
                table, _, rid = str(r.get("source") or "").partition(":")
                item = str(r.get("name") or "")
                t["records"] += 1
                key = (table, item)
                if r["type"] == "note":
                    body = r.get("text") or ""
                    if "FINAL REPORT" in body:              # radiology: the request header is condensed by the agent
                        body = body.split("FINAL REPORT", 1)[1]
                    nw = re.findall(r"[a-z0-9]+", body.lower())
                    sh = {" ".join(nw[i:i + 6]) for i in range(max(len(nw) - 5, 1))}
                    share = sum(x in shingles for x in sh) / len(sh) if sh else 1.0
                    t["note_shingle_share_sum"] += share
                    per_item[key]["printed" if share >= 0.5 else "not_printed"] += 1
                    continue
                if table == "INPUTEVENTS":
                    drug = item[3:] if item.startswith("IN ") else item
                    when = format_offset(int(r["t"]))
                    if any(drug in ln and when in ln for ln in therapy):
                        level = "printed"
                    elif render.is_vehicle(drug) or (r.get("value") is not None and float(r["value"]) <= 0):
                        level = "by_design"
                    else:
                        level = "not_printed"
                    per_item[key][level] += 1
                    where[key]["CurrentTherapy" if level == "printed" else None] += 1
                    continue
                values, labels, row = [r.get("value")], {item_name(item), FLOW_COLUMN.get(item, "")}, None
                frame = frames.get(FRAME.get(table, ""))
                if rid.isdigit() and frame is not None and int(rid) in frame.index:
                    row = frame.loc[int(rid)]
                    values += [row[c] for c in ("value", "valuenum", "amount", "rate") if c in row.index and pd.notna(row[c])]
                    if table == "CHARTEVENTS":
                        labels.add(str(row.get("label")))
                        labels.add(fetch.display_label(row.get("label")))   # without MetaVision's build marker
                        labels.add(VENT_COLUMN.get(int(row["itemid"]), ""))
                        values.append(fetch.display_value(row.get("value"), row.get("param_type")))  # checkbox yes/no
                        category[key].add(str(d_category.get(int(row["itemid"]), "")))
                labels = {x.lower() for x in labels if x and x != "None"}
                near = {i for k in record_times(r["t"]) for i in at.get(k, ())}
                # the item as printed: 'Label: value' or a table column 'Label (unit): cell'
                item_at = [re.compile(r"(?:^|[\s(\[;*])" + re.escape(x) + r"(?:\s*\([^)]*\))?\s*:") for x in labels]

                def named(i, loose=False):
                    if not any(x in low[i] for x in labels):
                        return False
                    return loose or any(p.search(low[i]) for p in item_at)

                if table in ("MICROBIOLOGY", "PROCEDUREEVENTS"):           # the specimen / the line, at its time
                    hit = [i for i in near if named(i, loose=True)]
                    level = "printed" if hit else "not_printed"
                elif table in ("PRESCRIPTIONS", "SERVICES"):               # date-only orders: the order text
                    text = str(r.get("value") or "").lower()
                    hit = [i for i in range(len(lines)) if text and text in low[i]]
                    level = "printed" if hit else (
                        "by_design" if table == "PRESCRIPTIONS" and any(text.startswith(v) for v in render.VEHICLE_NAMES)
                        else "not_printed")
                else:
                    pats = value_patterns(values)
                    hit = [i for i in near if named(i) and any(p.search(lines[i][1]) for p in pats)]
                    level = "printed"
                    if not hit:
                        hit = [i for i in range(len(lines)) if named(i) and any(p.search(lines[i][1]) for p in pats)]
                        level = "undated" if hit else "not_printed"
                per_item[key][level] += 1
                where[key][lines[hit[0]][0] if hit else None] += 1
        print(f"{entry['alias']}: {t['windows']} window ends, {t['records']:,} records", file=sys.stderr)

    by_source = defaultdict(Counter)
    for (table, _), c in per_item.items():
        by_source[table].update(c)
    never, partly = [], []
    for (table, item), c in per_item.items():
        n = sum(c.values())
        row = {"source": table, "item": item, "rows": n, **dict(c),
               "category": ";".join(sorted(x for x in category.get((table, item), ()) if x and x != "nan")),
               "printed_by": dict(Counter({k: v for k, v in where[(table, item)].items() if k}).most_common(2))}
        if c["not_printed"] and c["not_printed"] >= 0.95 * n:
            never.append(row)
        elif c["not_printed"]:
            partly.append(row)
    never.sort(key=lambda x: -x["rows"]); partly.sort(key=lambda x: -x["not_printed"])
    undated = sorted(({"source": tb, "item": it, "rows": sum(c.values()), "undated": c["undated"],
                       "printed_by": dict(Counter({k: v for k, v in where[(tb, it)].items() if k}).most_common(1))}
                      for (tb, it), c in per_item.items() if c["undated"]), key=lambda x: -x["undated"])
    report = {"checked": datetime.now().isoformat(timespec="seconds"), "run": args.run, "patients": len(man),
              "counts": dict(t), "by_source": {k: dict(v) for k, v in sorted(by_source.items())},
              "never_printed": never, "partly_not_printed": partly, "undated": undated}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    write_md(report)
    print((OUT / "report.md").read_text())


def write_md(rep):
    t = rep["counts"]
    L = ["# Oracle -> agent parity on the printed text (every record of the parity payload)", "",
         f"{rep['checked']}: {rep['patients']} physician-check patients ({rep['run']}), {t['windows']} window ends, "
         f"{t['records']:,} Oracle records readable at those ends (summed over window ends).", "",
         "| source | printed with its time | printed, not at its time | not printed | not printed by design |",
         "|---|---|---|---|---|"]
    for table, c in rep["by_source"].items():
        L.append(f"| {table} | {c.get('printed', 0):,} | {c.get('undated', 0):,} | {c.get('not_printed', 0):,} | "
                 f"{c.get('by_design', 0):,} |")
    L += ["", "Bedside monitor (same renderer for both): "
          f"{t['monitor_lines']:,} half-hour lines, {t.get('monitor_lines_rhythm_charted_later', 0)} differ only in the "
          "nurse-charted rhythm (charted before the end, stored after it: the Oracle reads it in hindsight), "
          f"{t.get('monitor_lines_other', 0)} differ otherwise. Minute blocks of the window itself: "
          f"{t['minute_blocks_own_window']}, {t.get('minute_blocks_own_window_differ', 0)} differ. Minute blocks of the "
          f"request's earlier windows (the Oracle reads them, the agent's block covers only its own last 150 min): "
          f"{t.get('minute_blocks_earlier_window', 0)}.", "",
          "## Chart items and sources the agent never prints", "", "| item | source / category | rows |", "|---|---|---|"]
    L += [f"| {x['item']} | {x['category'] or x['source']} | {x['rows']:,} |" for x in rep["never_printed"]]
    L += ["", "## Printed in part (rows not printed)", "", "| item | source / category | rows | not printed | undated | printed by |",
          "|---|---|---|---|---|---|"]
    L += [f"| {x['item']} | {x['category'] or x['source']} | {x['rows']:,} | {x['not_printed']:,} | "
          f"{x.get('undated', 0):,} | {', '.join(x['printed_by']) or '-'} |" for x in rep["partly_not_printed"]]
    L += ["", "## Printed, but not at the record's own time (top 40)", "", "| item | source | rows | undated | printed by |",
          "|---|---|---|---|---|"]
    L += [f"| {x['item']} | {x['source']} | {x['rows']:,} | {x['undated']:,} | {', '.join(x['printed_by']) or '-'} |"
          for x in rep["undated"][:40]]
    L += ["", "Longest printed text per tool: " + ", ".join(f"{k[10:]} {v:,}" for k, v in sorted(t.items())
                                                       if k.startswith("chars_max_")) + " characters."]
    (OUT / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
