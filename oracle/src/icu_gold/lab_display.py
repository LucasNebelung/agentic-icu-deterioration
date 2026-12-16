"""How the consoles print laboratory results: German units, and what a blood gas was drawn from.

A physician's feedback on the Oracle check (2026-11-17): units should be uniform and as in German laboratories,
where calcium is in mmol/L in the central laboratory and in the blood gas alike (MIMIC: mg/dL and mmol/L); and a
blood gas should say whether it was arterial or venous, where the record knows.

Display only. The payload - the Oracle's input - and the agent's tools keep MIMIC's own units, so no prompt
hash and no review run id changes. The console (``label_review_gui``
and the e-mailed HTML files built from it) apply :func:`apply` to a case's records once, when it loads.

Units
    Electrolytes, bicarbonate, base excess and anion gap: mmol/L (MIMIC: mEq/L - the same number for a
    monovalent ion, half of it for calcium and magnesium). Calcium, magnesium and phosphate: mmol/L from
    mg/dL. Albumin and total protein: g/L from g/dL; fibrinogen: g/L from mg/dL. What German laboratories
    also report in conventional units stays as charted: glucose, creatinine, urea nitrogen, bilirubin (mg/dL),
    haemoglobin (g/dL). A converted result keeps MIMIC's value in ``extra.as_charted``.

Blood-gas specimen
    MIMIC-IV reports it (``Specimen Type``: ART., VEN., MIX., CENTRAL VENOUS.); CareVue-era MIMIC-III too
    (``SPECIMEN TYPE``). MetaVision-era MIMIC-III does not, but MetaVision copied each blood gas into the ICU
    chart under arterial or venous items (``PH (Arterial)`` / ``PH (Venous)``, ``Arterial O2 pressure`` /
    ``Venous O2 Pressure``, ...). A draw's results are matched to those copies by stay, value and time (the
    chart's clock, or an hour off - the LABEVENTS lag of mimic-code #784), and the draw gets a ``Specimen
    Type (Blood)`` row of its own (the blood-gas panel's first row, ``grouping.LAYOUT``). On the eight Oracle-
    check stays (oracle_validation_v5) this names 84 of 89 draws with a pH; 3 of the other 5 were drawn before
    the ICU, where the chart has no copy. A draw without a match shows no specimen. Every result of a named
    draw carries ``extra.specimen``.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from icu_gold.grouping import layout_for

# ------------------------------------------------------------------------------------------------- units

#: (analyte, MIMIC unit) -> (unit shown, factor, decimals); the first rule that matches wins. ``decimals``
#: None keeps the number as charted (a relabelling only).
UNIT_RULES = (
    (re.compile(r"calcium|magnesium"), "meq/l", "mmol/L", 0.5, 2),
    (re.compile(r"calcium"), "mg/dl", "mmol/L", 0.2495, 2),
    (re.compile(r"magnesium"), "mg/dl", "mmol/L", 0.4114, 2),
    (re.compile(r"phosphate"), "mg/dl", "mmol/L", 0.3229, 2),
    (re.compile(r".*"), "meq/l", "mmol/L", 1, None),
    (re.compile(r"^albumin|protein"), "g/dl", "g/L", 10, 0),
    (re.compile(r"fibrinogen"), "mg/dl", "g/L", 0.01, 2),
)
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        return float(value)
    return None


def _round(value, decimals):
    out = round(value, decimals)
    return int(out) if decimals == 0 else out


def _text(value):
    return f"{value:g}" if isinstance(value, float) else str(value)


def to_shown(name, value, unit, ref=None):
    """``(value, unit, ref, as_charted)`` as the console prints a result; ``as_charted`` is MIMIC's
    ``"8.1 mg/dL"`` where the number changed, else None. Anything no rule covers comes back as it was."""
    low, u = str(name or "").casefold(), str(unit or "").strip().casefold()
    for pattern, src, shown, factor, decimals in UNIT_RULES:
        if u != src or not pattern.search(low):
            continue
        if factor == 1:
            return value, shown, ref, None
        number = _number(value)
        if number is None:                       # "<0.5", "ERROR": the number cannot be converted
            return value, unit, ref, None
        new_ref = ref
        if ref and len(ref) == 2 and all(_number(x) is not None for x in ref):
            new_ref = [_round(_number(x) * factor, decimals) for x in ref]
        return _round(number * factor, decimals), shown, new_ref, f"{_text(value)} {unit}"
    return value, unit, ref, None


def _is_lab(record):
    return str(record.get("source") or "").startswith("LABEVENTS")


def convert_units(records):
    """Every laboratory result in the units shown (in place)."""
    for r in records:
        if not _is_lab(r) or r.get("type") == "note":
            continue
        extra = r.get("extra")
        extra = dict(extra) if isinstance(extra, dict) else {}
        value, unit, ref, charted = to_shown(r.get("name"), r.get("value"), r.get("unit"), extra.get("ref"))
        if unit == r.get("unit") and charted is None:
            continue
        r["value"], r["unit"] = value, unit
        if ref is not None:
            extra["ref"] = ref
        if charted:
            extra["as_charted"] = charted
        r["extra"] = extra


# ---------------------------------------------------------------------------------------- blood-gas specimen

SPECIMEN_NAME = "Specimen Type (Blood)"
_WORDS = {"ART": "arterial", "VEN": "venous", "MIX": "mixed venous", "CENTRAL VENOUS": "central venous"}
#: MetaVision's chart copies of a blood gas (D_ITEMS category "Labs") and what each one says about the sample
CHART_COPIES = {
    223830: "arterial", 220224: "arterial", 220235: "arterial", 224828: "arterial", 225698: "arterial",
    220227: "arterial",
    220274: "venous", 226063: "venous", 226062: "venous", 223679: "venous",
    227516: "mixed venous", 225674: "mixed venous",
    227686: "central venous", 226541: "central venous",
}
#: MIMIC-III icustay ids (MIMIC-IV stay ids start at 30,000,000)
_MIMIC3_STAYS = range(200_000, 300_000)
PARQUET = Path(os.environ.get("MIMIC3_PARQUET_DIR",
                              Path.home() / "!Developing_Code/Datasets/mimic-iii_parquet"))
_con = None


def specimen_word(value):
    """``ART.`` -> ``arterial`` (MIMIC-IV, CareVue); anything else as it was, in lower case."""
    text = str(value or "").strip()
    return _WORDS.get(text.rstrip(".").strip().upper(), text.lower() or None)


def _is_gas(record):
    return _is_lab(record) and (record.get("layout") or {}).get("p") == "gas" and record.get("t") is not None


def _is_specimen(record):
    return _is_lab(record) and str(record.get("name") or "").casefold().startswith("specimen type")


def _chart_copies(icustay_id):
    """{(minute, value): {specimen, ...}} for one MetaVision stay; {} where MIMIC-III is not at hand."""
    global _con
    if icustay_id is None or int(icustay_id) not in _MIMIC3_STAYS:
        return {}
    chart, stays = PARQUET / "CHARTEVENTS.parquet", PARQUET / "ICUSTAYS.parquet"
    if not chart.exists() or not stays.exists():
        return {}
    import duckdb

    if _con is None:
        _con = duckdb.connect()
    rows = _con.execute(f"""
        SELECT c.itemid, date_diff('second', s.intime, c.charttime) / 60.0, c.valuenum
        FROM '{chart}' c JOIN (SELECT intime FROM '{stays}' WHERE icustay_id = ?) s ON TRUE
        WHERE c.icustay_id = ? AND c.itemid IN ({",".join(map(str, CHART_COPIES))})
          AND c.valuenum IS NOT NULL AND coalesce(c.error, 0) = 0""",
                        [int(icustay_id), int(icustay_id)]).fetchall()
    out = defaultdict(set)
    for item, minute, value in rows:
        out[(round(minute), round(float(value), 3))].add(CHART_COPIES[int(item)])
    return out


def _vote(draw, copies):
    """The specimen the chart's copies name for one draw, or None."""
    for shift in (0, 60, -60):
        votes = Counter()
        for r in draw:
            value = _number(r.get("value"))
            if value is None:
                continue
            for kind in copies.get((round(r["t"]) + shift, round(value, 3)), ()):
                votes[kind] += 1
        if not votes:
            continue
        # a central or mixed venous sample's pH is copied as "PH (Venous)": the narrower name wins
        for narrow in ("mixed venous", "central venous"):
            if narrow in votes and set(votes) <= {narrow, "venous"}:
                return narrow
        ranked = votes.most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return None
        return ranked[0][0]
    return None


def add_specimens(records, icustay_id, lab_delay=None):
    """Name each blood gas's specimen (in place); returns the ``Specimen Type`` rows it added.

    ``lab_delay(name)`` gives the result delay of a lab without its own (the console passes
    ``mimic_availability.lab_delay_by_name``), so an added row is readable exactly when its draw is.
    """
    draws = defaultdict(list)
    for r in records:
        if _is_gas(r):
            draws[round(r["t"])].append(r)
    if not draws:
        return []
    named = {}
    for t, draw in draws.items():
        own = [r for r in draw if _is_specimen(r)]
        for r in own:
            r["value"] = specimen_word(r.get("value"))
        if own and own[0]["value"]:
            named[t] = own[0]["value"]
    added = []
    if not named:                                  # MetaVision-era MIMIC-III: the chart's copies
        copies = _chart_copies(icustay_id)
        for t, draw in sorted(draws.items()):
            results = [r for r in draw if _number(r.get("value")) is not None]
            kind = _vote(results, copies) if copies and results else None
            if kind is None:
                continue
            named[t] = kind
            anchor = next((r for r in results if str(r.get("name", "")).startswith("pH")), results[0])
            row = {
                "id": f"{anchor['id']}-specimen", "t": anchor["t"], "a": anchor.get("a"),
                "name": SPECIMEN_NAME, "concept": SPECIMEN_NAME, "value": kind, "unit": "",
                "type": "measurement", "source": anchor.get("source"), "group": "lab",
                "layout": layout_for("lab", SPECIMEN_NAME),
                "extra": {"derived": "from the ICU chart's copy of this blood gas (arterial or venous items)"},
                "date_only": False,
            }
            for key in ("result_delay_min", "clock_shift_min"):
                if key in anchor:
                    row[key] = anchor[key]
            if "result_delay_min" not in row and lab_delay is not None:
                row["result_delay_min"] = float(lab_delay(anchor.get("name")))
            added.append(row)
    for t, kind in named.items():
        for r in draws[t]:
            if not _is_specimen(r):
                r["extra"] = {**(r.get("extra") or {}), "specimen": kind}
    records.extend(added)
    return added


def apply(records, icustay_id=None, lab_delay=None):
    """Units and specimens, as the consoles show them (in place)."""
    convert_units(records)
    return add_specimens(records, icustay_id, lab_delay)
