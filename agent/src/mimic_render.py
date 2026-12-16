"""
Results -> the text the agent sees.

Rendering is kept separate from retrieval (:mod:`mimic_fetch`). MIRA went through a FHIR server; here what the
agent sees is text, so text is what this module produces.

One convention runs through all of it and is worth stating once: **an empty
result is never rendered as a normal result.**  Every renderer distinguishes
"nothing was recorded", "the boundary withheld it", "this era does not chart
it" and "this extract does not contain it", because those four are clinically
different and only the last two are properties of the port rather than of the
patient.
"""

from __future__ import annotations

import re
from typing import Optional

import mimic_availability as availability
from mimic_clock import format_span

# Notes and reports are printed whole since 2026-12-07. Until then
# each was cut at 6,000 characters after formatting: 15 of the 34 physician notes of the agent's test windows, the
# 'Assessment and Plan' of 3 of them after the cut. Whole, the Notes tool prints at most ~52,000 characters at a test
# window (~72,000 at a validation window), against a served context of 262,144 tokens.


def _fmt(value: Optional[float], text: Optional[str], unit: Optional[str]) -> str:
    if value is not None:
        rendered = f"{value:g}"
    elif text:
        rendered = str(text)
    else:
        return "no value recorded"
    return f"{rendered} {unit}".strip() if unit else rendered


# --------------------------------------------------------------------------
# Laboratory
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Vital signs
# --------------------------------------------------------------------------


def gcs_text(reading: dict) -> str:
    """"14 (E3 V5 M6)" - the way a coma scale is written and handed over. With an artificial airway the verbal
    response cannot be tested: "11T (E4 VT M6; ...)" as at the bedside, not "11 (E4 V1 M6)" (2026-12-07)."""
    parts, intubated = [], False
    for short in ("E", "V", "M"):
        component = (reading.get("components") or {}).get(short)
        if component is None:
            continue
        score = component.get("score")
        if short == "V" and component.get("intubated"):          # mimic_items.INTUBATED_VERBAL, read by the fetch
            intubated = True
            parts.append("VT")
            continue
        parts.append(f"{short}{score:g}" if score is not None else f"{short}?")
    total = reading.get("latest")
    head = (f"{total:g}" + ("T" if intubated else "")) if total is not None else "total not charted"
    if intubated:
        parts[-1] += f"; verbal not testable, charted as '{reading['components']['V']['text']}'"
    return head + (f" ({' '.join(parts)})" if parts else "")


#: Units printed to one decimal: a temperature charted in Fahrenheit reaches the record converted, with four
#: (37.4444 degC; 2026-12-06).
ONE_DECIMAL_UNITS = ("degC", "°C", "degF", "°F")


def _reading(value, unit) -> str:
    """A charted number as Vitals prints it: a temperature to one decimal, anything else as recorded."""
    return f"{round(value, 1):g}" if unit in ONE_DECIMAL_UNITS else f"{value:g}"


def _cell(value, unit) -> str:
    """A flowsheet cell: a number as :func:`_reading` prints it, a marked one ("1T", verbal not testable) as it is."""
    return value if isinstance(value, str) else _reading(value, unit)


def _summary_line(name: str, reading: dict) -> str:
    if reading.get("components"):
        return f"- {name}: {gcs_text(reading)} ({reading.get('latest_when')})"
    if reading.get("textual"):
        return f"- {name}: {reading.get('latest_text') or 'not recorded'} ({reading['latest_when']})"
    unit = reading.get("unit") or ""
    line = f"- {name}: {_reading(reading['latest'], unit)} {unit}".rstrip()
    line += f" ({reading['latest_when']})"
    # Not every reading carries a spread: a reconstructed GCS total is a single
    # derived number with a count of its source rows, so guarding on `n > 1`
    # alone raised KeyError('median') on 22 of the demo's 129 stays.
    has_spread = all(k in reading for k in ("median", "minimum", "maximum"))
    if has_spread and reading.get("n", 0) > 1:
        line += (
            f"; median {_reading(reading['median'], unit)}, range "
            f"{_reading(reading['minimum'], unit)}-{_reading(reading['maximum'], unit)} over {reading['n']} readings"
        )
        if reading.get("span_minutes"):
            hours = reading["span_minutes"] / 60.0
            line += f" spanning {hours:.1f} h"
    if reading.get("basis"):
        line += f" [{reading['basis']}]"
    return line


def render_vitals(vitals: Optional[dict]) -> str:
    if not vitals:
        return (
            "**Vital signs**\n\nNothing charted up to this moment. The nursing "
            "chart usually starts at or just after arrival on the unit. It does "
            "not mean the observations were normal."
        )
    lines = ["**Vital signs**", ""]
    for name, reading in sorted(vitals.items()):
        lines.append(_summary_line(name, reading))
    return "\n".join(lines)


def render_vital_series(payload: dict, max_points: int | None = None) -> str:
    """The flowsheet as a table, one row per grid point. Since 2026-12-03 every point of the stay so far (the
    Oracle reads every charted value); until then only the last 96, which cut the start of stays beyond ~3 days."""
    series = payload.get("series") or {}
    grid = payload.get("grid") or []
    if not series or not grid:
        return (
            "**Vital-sign trajectory**\n\nNo trajectory yet. The nursing chart is "
            "written roughly hourly, so at the moment of admission there may be "
            "only one or two points."
        )
    if max_points is not None and len(grid) > max_points:
        keep = list(range(len(grid) - max_points, len(grid)))
        grid = [grid[i] for i in keep]
        series = {
            name: {"unit": s["unit"], "values": [s["values"][i] for i in keep]}
            for name, s in series.items()
        }

    names = sorted(series)
    header = ["time"] + [
        (f"{_CHART_SHORT.get(n, _MONITOR_SHORT.get(n, n))}"
         + (f" ({series[n]['unit']})" if series[n].get("unit") else "")).strip()
        for n in names
    ]
    widths = [max(len(header[0]), 8)] + [max(len(h), 8) for h in header[1:]]

    rows = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
    rows.append("  ".join("-" * w for w in widths))
    for i, t in enumerate(grid):
        stamp = f"{'-' if t < 0 else '+'}{abs(int(t)) // 60}:{abs(int(t)) % 60:02d}"
        cells = [stamp.ljust(widths[0])]
        for j, name in enumerate(names):
            value = series[name]["values"][i]
            unit = series[name].get("unit")
            text = ("" if value is None else "/".join(_cell(v, unit) for v in value) if isinstance(value, list)
                    else _cell(value, unit))
            cells.append(text.ljust(widths[j + 1]))
        rows.append("  ".join(cells))

    return "\n".join(
        [
            "**Vital-sign trajectory** "
            f"(one point per {payload.get('every_minutes', 5)} min, time as h:mm "
            f"from ICU admission; a/b = two readings in the same point, in charting order; "
            + ("GCS V 1T = verbal response not testable with an artificial airway (charted 'No Response-ETT', "
               "scored 1); "
               if any(str(v).endswith("T") or (isinstance(v, list) and any(str(x).endswith("T") for x in v))
                      for v in (series.get("GCS verbal response") or {}).get("values") or []) else "")
            + f"source: {payload.get('source', 'flowsheet')})",
            "",
            "```",
            *rows,
            "```",
        ]
    )


# --------------------------------------------------------------------------
# Assessment
# --------------------------------------------------------------------------


def render_nursing_assessment(assessment: Optional[dict]) -> str:
    if assessment is None:
        return (
            "**Bedside assessment**\n\nNothing recorded up to this moment. "
            "The flowsheet assessment fields are populated by the receiving "
            "nurse and may not yet exist at the moment of admission."
        )
    lines = [f"**Bedside assessment** ({assessment['when']})", ""]
    for system, findings in assessment["findings"].items():
        lines.append(f"*{system}*")
        for finding in findings:
            lines.append(f"- {finding}")
        lines.append("")
    history = assessment.get("history") or []
    if history:
        lines += ["**Earlier findings** (each finding when first charted and whenever it changed, oldest first; "
                  "time h:mm after ICU admission)", ""]
        lines += timed_lines(history)
        lines.append("")
    return "\n".join(lines).rstrip()


def hmm(offset: float) -> str:
    """Minutes after ICU admission as h:mm, negative before it."""
    o = int(offset)
    return f"{'-' if o < 0 else ''}{abs(o) // 60}:{abs(o) % 60:02d}"


def timed_lines(entries: list[dict]) -> list[str]:
    """One line per minute: ``- h:mm  item: value; item: value``."""
    return [f"- {hmm(entry['offset'])}  " + "; ".join(entry["findings"]) for entry in entries]


def render_admission_form(entries: list[dict]) -> str:
    """The nurses' admission history (Adm History/FHPA), as charted."""
    if not entries:
        return "**Nursing admission history**\n\nNothing charted up to this moment."
    return "\n".join(["**Nursing admission history** (as the nurses charted it; each item when first charted and "
                      "whenever it changed, oldest first; time h:mm after ICU admission)", "", *timed_lines(entries)])


#: What the medication list of Background is and is not (2026-12-07, after a fresh review: until then it stood
#: under "Past medical history (reconstructed)", so an insulin sliding scale ordered on the ward read like diabetes).
ORDERS_NOT_HOME = ("These are the orders of this hospital admission by drug class, not what the patient took at home: "
                   "MIMIC-III holds no home medication list, though the discharge summary of an earlier admission in "
                   "Notes, where there is one, lists the medication at that discharge.")


def render_past_history(history: Optional[dict], admission_form: bool = False) -> str:
    if not history:
        return "**Hospital service and medication orders of this admission**\n\nNothing available."
    lines = [
        "**Hospital service and medication orders of this admission**",
        "",
        (f"{ORDERS_NOT_HOME} The nurses' admission history is below."
         if admission_form else
         f"No admission history was charted for this patient. {ORDERS_NOT_HOME}"),
        "",
    ]
    if history.get("service"):
        lines.append(f"- Hospital service: {history['service']} (the latest by this moment)")
    meds = history.get("medications") or []
    if meds:
        # One line per drug, not per order: every dose and flush of it made this
        # the longest thing in the chart while saying the same drug five times.
        # Doses and rates of what is actually running belong to CurrentTherapy.
        grouped: dict[str, dict] = {}
        for entry in meds:
            group = grouped.setdefault(
                str(entry["drug"]).casefold(),
                {"drug": entry["drug"], "routes": [], "orders": 0},
            )
            group["orders"] += 1
            route = entry.get("route")
            if route and route not in group["routes"]:
                group["routes"].append(route)
        drugs = [g for g in grouped.values() if not is_vehicle(g["drug"])]
        lines.append(
            f"- Medication ordered on days that have already ended "
            f"({len(drugs)} drug(s), {len(meds)} order(s)). Orders carry a date but no "
            "time, so today's appear only tomorrow:"
        )
        by_group: dict[str, list[str]] = {}
        for group in drugs:
            routes = f" ({'/'.join(group['routes'][:3])})" if group["routes"] else ""
            by_group.setdefault(drug_group(group["drug"]), []).append(
                f"{group['drug']}{routes}"
            )
        for name in GROUP_ORDER:
            if name in by_group:
                more = len(by_group[name]) - 12          # said since 2026-12-07; CurrentTherapy lists every order
                lines.append(f"    {name}: " + ", ".join(by_group[name][:12])
                             + (f", and {more} more (every order is in CurrentTherapy)" if more > 0 else ""))
    else:
        lines.append("- No medication recorded at or before the cutoff.")
    return "\n".join(lines)


def render_admission_context(context: dict) -> str:
    age = context.get("age")
    age_text = "unknown age" if age is None else (
        f"{age} years or older (ages over 89 are not recorded exactly)"
        if context.get("age_masked") else f"{age} years old"
    )
    lines = ["**Admission context**", ""]
    lines.append(f"- {age_text}, {context.get('sex') or 'sex not recorded'}")
    lines.append(f"- Admitted to the {context.get('care_unit') or 'ICU'} "
                 f"({context.get('admission_type') or 'admission type unknown'})")
    if context.get("admission_location"):
        lines.append(f"- Route into hospital: {context['admission_location']}")
    if context.get("referral_reason"):
        lines.append(f"- Reason recorded at admission: {context['referral_reason']}")
    if context.get("chief_complaint"):
        lines.append(f"- Chief complaint (the discharge letter's admission section): "
                     f"{context['chief_complaint']}")
    if context.get("pre_icu_minutes") is not None:
        pre_icu = max(int(context["pre_icu_minutes"]), 0)
        line = f"- In hospital {format_span(pre_icu)} before reaching the unit"
        ed = context.get("ed_minutes")
        if ed is not None:
            line += (f", and in the emergency department for {format_span(ed)} "
                     "(registered there before the hospital admission was recorded)"
                     if ed > pre_icu else
                     f", of which {format_span(ed)} in the emergency department")
        lines.append(line)
    # "Charted in metavision" until 2026-12-06: every stay of the cohort is MetaVision, so it said nothing
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Therapy
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Drug groups
# --------------------------------------------------------------------------
#
# 2026-09-16: medications are shown in drug groups, as a physician sorts them.
# A drug chart of twelve flat lines makes the reader do the
# sorting, and the sorting is the clinical part: a pressor and two antibiotics
# matter, four saline entries do not.
#
# Matched in this order, first fragment wins, because the order carries meaning:
# "heparin flush" is line care rather than anticoagulation, and "sodium chloride
# 3%" is neurological rather than a fluid.
#: Rows that are packaging, not therapy. MIMIC-III writes the vehicle as its own
#: prescription line, so a chart carries "Bag", "Vial" and "Syringe" among the
#: drugs; they are counted and left out rather than listed.
VEHICLE_NAMES = frozenset({
    "bag", "vial", "syringe", "soln", "soln.", "solution", "premix", "tubing",
    "iv soln", "dextrose 5%", "0.9% sodium chloride (mini bag plus)",
})

DRUG_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Line care and flushes", ("flush", "citrate 4%", "heparin lock")),
    ("Contrast and diagnostic agents", (
        "barium", "readi-cat", "iohexol", "omnipaque", "gadolinium", "gastrografin",
        "fluorescein", "indocyanine",
    )),
    ("Neurological", (
        "levetiracetam", "keppra", "phenytoin", "dilantin", "fosphenytoin", "valproate",
        "depakote", "mannitol", "nimodipine", "hypertonic", "3%", "23.4%", "naloxone",
        "physostigmine", "flumazenil",
    )),
    ("Immunosuppression", (
        "tacrolimus", "mycophenolate", "cyclosporine", "sirolimus", "azathioprine",
        "basiliximab", "thymoglobulin", "antithymocyte",
    )),
    ("Vasoactive and cardiovascular", (
        "norepinephrine", "levophed", "epinephrine", "phenylephrine", "neo-synephrine",
        "vasopressin", "dopamine", "dobutamine", "milrinone", "nicardipine", "clevidipine",
        "cleviprex", "nitroglycerin", "nitroprusside", "nipride", "labetalol", "metoprolol",
        "esmolol", "hydralazine", "amiodarone", "diltiazem", "cardizem", "digoxin",
        "adenosine", "atropine", "lidocaine", "procainamide", "sotalol", "carvedilol",
        "lisinopril", "enalapril", "captopril", "losartan", "amlodipine", "nifedipine",
        "atenolol", "bisoprolol", "propranolol", "nebivolol", "ranolazine", "ivabradine",
        "isosorbide", "verapamil", "atorvastatin", "simvastatin", "pravastatin",
    )),
    ("Diuretics", (
        "furosemide", "lasix", "bumetanide", "bumex", "torsemide", "chlorothiazide",
        "diuril", "metolazone", "acetazolamide", "spironolactone", "hydrochlorothiazide",
    )),
    ("Sedation, analgesia and paralysis", (
        "fentanyl", "morphine", "hydromorphone", "dilaudid", "propofol", "midazolam",
        "versed", "lorazepam", "ativan", "dexmedetomidine", "precedex", "ketamine",
        "remifentanil", "oxycodone", "hydrocodone", "acetaminophen", "tylenol", "ibuprofen",
        "ketorolac", "toradol", "tramadol", "methadone", "cisatracurium", "nimbex",
        "vecuronium", "rocuronium", "succinylcholine", "haloperidol", "haldol",
        "diazepam", "gabapentin", "diphenhydramine", "benadryl", "zolpidem", "ambien",
        "melatonin", "clonazepam", "alprazolam", "hydroxyzine", "bupivacaine",
        "ropivacaine", "lidocaine patch", "neostigmine", "glycopyrrolate", "sugammadex",
    )),
    ("Psychiatric and delirium", (
        "haloperidol", "haldol", "quetiapine", "seroquel", "olanzapine", "risperidone",
        "citalopram", "escitalopram", "sertraline", "fluoxetine", "paroxetine",
        "mirtazapine", "bupropion", "venlafaxine", "duloxetine", "trazodone", "lithium",
        "buspirone", "amitriptyline", "nortriptyline",
    )),
    ("Anti-infectives", (
        "vancomycin", "gentamicin", "tobramycin", "amikacin", "cefazolin", "ancef",
        "ceftriaxone", "cefepime", "ceftazidime", "cefotaxime", "piperacillin", "zosyn",
        "meropenem", "imipenem", "ertapenem", "ampicillin", "unasyn", "nafcillin",
        "oxacillin", "penicillin", "metronidazole", "flagyl", "levofloxacin",
        "ciprofloxacin", "moxifloxacin", "azithromycin", "erythromycin", "clindamycin",
        "linezolid", "daptomycin", "aztreonam", "doxycycline", "sulfamethoxazole",
        "bactrim", "fluconazole", "micafungin", "caspofungin", "voriconazole",
        "amphotericin", "acyclovir", "oseltamivir", "tamiflu", "rifampin", "isoniazid",
        "colistin", "polymyxin", "ceftaroline", "tigecycline", "sulfameth",
        "ganciclovir", "nitrofurantoin", "cefuroxime", "cefpodoxime", "atovaquone",
        "nystatin", "miconazole", "clotrimazole", "terbinafine", "mupirocin",
    )),
    ("Respiratory", (
        "albuterol", "levalbuterol", "ipratropium", "atrovent", "duoneb", "budesonide",
        "pulmicort", "acetylcysteine", "mucomyst", "epoprostenol", "nitric oxide",
        "theophylline", "montelukast",
    )),
    ("Anticoagulation and haemostasis", (
        "heparin", "enoxaparin", "lovenox", "warfarin", "coumadin", "argatroban",
        "bivalirudin", "apixaban", "rivaroxaban", "aspirin", "clopidogrel", "plavix",
        "protamine", "phytonadione", "vitamin k", "tranexamic", "aminocaproic", "amicar",
        "desmopressin", "ddavp", "alteplase",
    )),
    ("Endocrine and steroids", (
        "insulin", "hydrocortisone", "solu-cortef", "methylprednisolone", "solumedrol",
        "solu-medrol", "dexamethasone", "prednisone", "levothyroxine", "synthroid",
        "glucagon", "octreotide", "fludrocortisone",
    )),
    ("Gastrointestinal and prophylaxis", (
        "pantoprazole", "protonix", "omeprazole", "esomeprazole", "famotidine", "pepcid",
        "ranitidine", "ondansetron", "zofran", "metoclopramide", "reglan", "docusate",
        "colace", "senna", "bisacodyl", "dulcolax", "lactulose", "polyethylene glycol",
        "miralax", "sucralfate", "prochlorperazine", "milk of magnesia", "chlorhexidine",
        "lansoprazole", "rabeprazole", "loperamide", "rifaximin", "dicyclomine",
        "vaccine", "pneumococcal", "influenza virus", "simethicone", "bowel",
    )),
    ("Blood products and haematology", (
        "packed red", "prbc", "red blood cell", "fresh frozen plasma", "ffp", "platelet",
        "cryoprecipitate", "albumin", "hetastarch", "factor vii", "epoetin",
        "darbepoetin", "filgrastim",
    )),
    ("Nutrition and supplements", (
        "tube feed", "tpn", "parenteral nutrition", "nepro", "osmolite", "prosource",
        "vivonex", "replete", "impact", "thiamine", "folic acid", "multivitamin",
        "calcium carbonate", "vitamin d", "ergocalciferol", "cholecalciferol",
        "ascorbic", "zinc", "magnesium oxide", "ferrous", "iron sucrose", "pyridoxine",
    )),
    ("Fluids and electrolytes", (
        "sodium chloride", "nacl", "normal saline", "lactated ringer", "ringer", "dextrose",
        "d5", "d10", "d50", "free water", "sterile water", "potassium", "kcl", "magnesium",
        "calcium gluconate", "calcium chloride", "sodium bicarbonate", "bicarbonate",
        "phosphate", "kphos", "piggyback", "iso-osmotic", "sodium acetate",
        "neutra-phos", "sodium chloride", "ns", "1/2ns", "d5w", "d5ns", "lr", "sw",
        "polystyrene sulfonate", "kayexalate", "patiromer", "sodium polystyrene",
        "sterile water", "potassium chloride",
    )),
]

#: Reading order on the page: what changes management first, fluids last.
GROUP_ORDER = [
    "Vasoactive and cardiovascular", "Sedation, analgesia and paralysis", "Anti-infectives",
    "Respiratory", "Neurological", "Diuretics", "Anticoagulation and haemostasis",
    "Endocrine and steroids", "Immunosuppression", "Psychiatric and delirium",
    "Gastrointestinal and prophylaxis",
    "Blood products and haematology", "Nutrition and supplements",
    "Fluids and electrolytes", "Line care and flushes", "Contrast and diagnostic agents",
    "Other",
]


def is_vehicle(name: str) -> bool:
    return str(name or "").strip().casefold().rstrip(".") in {
        v.rstrip(".") for v in VEHICLE_NAMES
    }


def drug_group(name: str) -> str:
    """The bucket a physician would read this drug under.

    Fragments of three characters or fewer must match a whole word: "ns" is
    normal saline on its own and a substring of ondansetron.
    """
    low = str(name or "").casefold()
    for group, fragments in DRUG_GROUPS:
        for fragment in fragments:
            if len(fragment) <= 3:
                if re.search(rf"(?<![a-z]){re.escape(fragment)}(?![a-z])", low):
                    return group
            elif fragment in low:
                return group
    return "Other"


def _grouped(entries: list[dict]) -> tuple[list[tuple[str, list[dict]]], int]:
    """Entries by drug group in reading order, and how many vehicle rows were left out."""
    buckets: dict[str, list[dict]] = {}
    vehicles = 0
    for entry in entries:
        if is_vehicle(entry["drug"]):
            vehicles += 1
            continue
        buckets.setdefault(drug_group(entry["drug"]), []).append(entry)
    return [(g, buckets[g]) for g in GROUP_ORDER if g in buckets], vehicles


def vasopressor_load_text(load: Optional[dict]) -> Optional[str]:
    """One line for the vasopressors running now (mimic_availability), shared with the
    physician console so both arms read the same sentence."""
    if not load:
        return None
    number = availability.number_text
    parts = ", ".join(f"{name.lower()} {number(rate)} {unit}" for name, rate, unit in load["parts"])
    text = (f"Vasopressor load: {number(load['total'])} mcg/kg/min norepinephrine equivalents"
            f" ({parts}; {load['formula']})" if load["parts"] else "Vasopressor load: not computable")
    if load.get("unconverted"):
        text += f" - not counted, charted in another unit: {', '.join(load['unconverted'])}"
    return text


#: How an infusion row ended, in MetaVision's words (INPUTEVENTS_MV.statusdescription): "Changed" is a new row for a
#: changed rate or dose, not a stop. Until 2026-12-07 every ended row printed "stopped".
INFUSION_END = {"Changed": "changed", "FinishedRunning": "finished", "Stopped": "stopped", "Paused": "paused",
                "Flushed": "flushed"}


def render_current_therapy(therapy: dict) -> str:
    """The drug chart, grouped as a physician reads one.

    Running infusions, everything given before in this stay and every written order are
    shown together under the group they belong to, each line saying which it is,
    rather than in lists that have to be cross-read. Identical repeated lines
    collapse to one with a count. A running infusion shows its rate, how that rate
    got there, its start and how long it has run (a fluid also its volume so far),
    never its end or total - both lie after this moment. The vasopressors running
    are summed in norepinephrine equivalents.
    """
    infusions = therapy.get("infusions") or []
    meds = therapy.get("medications") or []
    if not meds and not infusions:
        return (
            "**Current therapy**\n\nNothing running and nothing given so far in this stay. "
            "Orders carry a date but no time, so today's appear only tomorrow."
        )

    entries: list[dict] = []
    # The fetch puts running infusions first, then the most recently stopped.
    for entry in infusions:
        if entry.get("running"):
            detail = f"at {entry['rate']}" if entry.get("rate") else (
                f"{entry['as_started']} as started" if entry.get("as_started") else "")
            trend = entry.get("trend") or {}
            if trend.get("previous"):
                detail += f", {trend['direction']} from {trend['previous']} at {trend['changed']}"
            if trend.get("max_6h"):
                detail += f", max {trend['max_6h']} in the last 6 h"
            # since 2026-12-07 a run continued across rate changes or a new bag starts where the run began; the row
            # now running keeps its own start, in the trend ("up from ... at") or as the last change
            since = (f"running since {entry['run_since']}" + (
                f", for {entry['running_for']}" if entry.get("running_for") else "")
                + ("" if trend.get("previous") else f", last change {entry['when']}")) if entry.get("run_since") \
                else f"running since {entry['when']}" + (
                    f", for {entry['running_for']}" if entry.get("running_for") else "")
            state = since + (f", {entry['so_far']} so far" if entry.get("so_far") else "")
        else:
            # a rate reads better than an interval total (2026-10-30); a bolus has only the total
            detail = (f"at {entry['rate']}" if entry.get("rate") else entry.get("amount") or "")
            state = (f"given {entry['when']}, {INFUSION_END.get(entry.get('status'), 'ended')} {entry['ended']}"
                     if entry.get("ended") else f"given {entry['when']}")
        entries.append({"drug": entry["drug"], "detail": detail, "state": state})
    for entry in meds:
        detail = " ".join(str(p) for p in (entry.get("dosage"), entry.get("route")) if p)
        entries.append({"drug": entry["drug"], "detail": detail,
                        "state": (f"ordered, {entry.get('when')}" if entry.get("current", True)
                                  else f"ordered earlier, no longer current, {entry.get('when')}")})

    lines = ["**Current therapy** (running now, then everything given and ordered so far in this stay, "
             "newest first)", ""]
    load = vasopressor_load_text(therapy.get("vasopressor_load"))
    if load:
        lines += [load, ""]
    grouped, vehicles = _grouped(entries)
    for group, members in grouped:
        lines.append(f"*{group}*")
        seen: dict[tuple, int] = {}
        order: list[tuple] = []
        for entry in members:
            key = (entry["drug"], entry["detail"], entry["state"])
            if key not in seen:
                seen[key] = 0
                order.append(key)
            seen[key] += 1
        for key in order:
            drug, detail, state = key
            repeats = f" x{seen[key]}" if seen[key] > 1 else ""
            lines.append(
                f"- {drug}{(' ' + detail) if detail else ''}{repeats} ({state})"
            )
        lines.append("")
    if vehicles:
        lines.append(
            f"{vehicles} further line(s) name only the container (bag, vial, syringe) "
            "and are not shown."
        )
    lines.append(
        "Infusions: what runs now, then everything given before in this stay. Orders carry a date but no time, "
        "so they appear once their day is over."
    )
    return "\n".join(lines).rstrip()

def render_ventilator_table(table: dict) -> str:
    """The ventilator and oxygen values of the stay so far (the last 26 hours until 2026-12-06), one row per charting
    minute (mimic_fetch.fetch_ventilator_table). Only the items charted for this patient get a column."""
    hours = table.get("hours")
    span = "in this stay so far" if hours is None else f"in the last {hours} h"
    if not table.get("rows"):
        return f"No ventilator or oxygen values charted {span}."
    cols = table["columns"]
    header = ["time"] + [label for _, label in cols]

    def cell(values):
        return "-" if not values else ",".join(f"{v:g}" for v in values)

    body = []
    for row in table["rows"]:
        m = int(row["minute"])
        stamp = f"{'-' if m < 0 else ''}{abs(m) // 60}:{abs(m) % 60:02d}"
        body.append([stamp] + [cell(row["values"].get(i)) for i, _ in cols])
    widths = [max(len(r[j]) for r in [header] + body) for j in range(len(header))]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in body]
    return "\n".join([
        f"**Ventilator and oxygen, {'this stay so far' if hours is None else f'last {hours} h'}** (oldest first; "
        "time h:mm after ICU admission; Vt in mL, "
        "PEEP, PS and pressures in cmH2O, rates per minute; - = not charted at that time)",
        "", "```", *lines, "```"])


def render_respiratory_entries(entries: dict) -> str:
    """The other Respiratory chart items, and the set-points, alarm limits and equipment (mimic_fetch
    .fetch_respiratory_entries)."""
    parts = []
    for key, title in (("entries", "Other respiratory entries"),
                       ("settings", "Ventilator set-points, alarm limits and equipment")):
        if entries.get(key):
            parts.append("\n".join([f"**{title}** (each item when first charted and whenever it changed, oldest "
                                    "first; time h:mm after ICU admission)", "", *timed_lines(entries[key])]))
    return "\n\n".join(parts)


#: How the course names a level of support charted outside any ventilation episode (2026-12-07); the device as charted
#: follows in brackets.
COURSE_LEVEL_TEXT = {
    "ventilator": "ventilator charted as the oxygen device (invasive or non-invasive not recorded)",
    "endotracheal tube": "endotracheal tube charted, no ventilation episode running",
    "tracheostomy": "tracheostomy, no ventilation episode running",
    "T-piece": "T-piece (breathing through an artificial airway), no ventilation episode running",
    "NIV mask": "NIV mask charted, no NIV episode recorded",
    "high-flow nasal cannula": "high-flow nasal cannula",
    "conventional oxygen": "conventional oxygen",
    "room air": "room air",
    "other": "oxygen device not named",
}
EPISODE_NAME = {"invasive": "invasive ventilation", "non-invasive": "non-invasive ventilation"}


def _setting_lines(settings: dict) -> list[str]:
    """One sub-line per setting: ``  - PEEP: 8 cmH2O (25:00)``."""
    out = []
    for name, entry in settings.items():
        value = entry["text"] if "text" in entry else f"{entry['value']:g} {entry.get('unit', '')}".rstrip()
        out.append(f"  - {name}: {value} ({hmm(entry['offset'])})")
    return out


def _as_charted(values: list[str], named: str) -> str:
    """The device as charted, in brackets, unless it only repeats what the text already names."""
    def plain(text: str) -> str:
        return text.casefold().replace("-", " ").strip()
    return "" if len(values) == 1 and plain(values[0]) == plain(named) else f" ({'; '.join(values)})"


def _course_line(entry: dict) -> str:
    """One entry of the course (mimic_fetch.fetch_respiratory_support): an episode's start or end, an airway event,
    or the device where the level of support changed."""
    kind = entry.get("type")
    if kind == "start":
        text = f"{EPISODE_NAME[entry['kind']]} started"
        if entry.get("mask"):
            text += f" ({'; '.join(entry['mask'])})"
        if entry.get("after_extubation") is not None:
            text += (f", {format_span(entry['offset'] - entry['after_extubation'])} after the extubation at "
                     f"{hmm(entry['after_extubation'])} (no intubation charted)")
        return text
    if kind == "end":
        return f"{EPISODE_NAME[entry['kind']]} ended, after {format_span(entry['lasted'])}"
    if kind == "event":
        if entry.get("after_extubation") is not None:
            return (f"re-intubated, {format_span(entry['offset'] - entry['after_extubation'])} after the extubation "
                    f"at {hmm(entry['after_extubation'])}")
        return entry["what"]
    if entry["level"] == "room air":
        return "room air (no oxygen device)"
    return COURSE_LEVEL_TEXT[entry["level"]] + _as_charted(entry["values"], entry["level"])


def render_respiratory_support(support: dict, source_system: Optional[str] = None) -> str:
    """Respiratory support at this moment, said outright, then its course so far (mimic_fetch.fetch_respiratory_support).

    2026-09-16: say that a patient is NOT intubated rather than leave an absence to interpret. 2026-12-07:
    whether it is intubation, NIV or something else matters most, and so does the course (spontaneous -> NIV ->
    intubation). An episode still running shows its start and the time so far, never an end or a duration; ventilator
    settings of an episode that has ended are said to be that episode's.
    """
    t = support.get("cutoff")

    def at(offset) -> str:
        return f"{hmm(offset)}, {format_span(t - offset)} ago" if t is not None else hmm(offset)

    status, reason = support.get("status"), support.get("reason")
    device, oxygen = support.get("device"), support.get("oxygen") or {}
    episode, trach = support.get("episode"), support.get("tracheostomy")
    invasive_end = support.get("last_invasive_end")
    ended_note = f" (the last invasive ventilation ended at {hmm(invasive_end)})" if invasive_end is not None else ""

    def device_text(d: dict) -> str:
        parts = ["; ".join(d["values"])]
        for name in ("Oxygen flow", "FiO2"):
            entry = oxygen.get(name)
            if entry:
                label = "FiO2 " if name == "FiO2" else ""
                parts.append(f"{label}{entry['value']:g} {entry.get('unit', '')}".rstrip() + f" ({hmm(entry['offset'])})")
        return ", ".join(parts) + f"; device charted at {at(d['offset'])}"

    def trach_text() -> str:
        if trach is None:
            return ""
        if trach["source"] == "procedure":
            return f"{trach['text']} at {hmm(trach['offset'])}"
        return f"{trach['text']} charted at {hmm(trach['offset'])}"

    lines = ["**Respiratory support at this moment** (time h:mm after ICU admission)", ""]
    if status == "invasive ventilation":
        airway = support.get("airway")
        if airway is None:
            via = "the airway is not charted since this episode began"
        else:
            tube = "a tracheostomy" if airway["kind"] == "tracheostomy" else "an endotracheal tube"
            evidence = {"procedure": f"{airway['text']} at {hmm(airway['offset'])}",
                        "intubation": f"intubated at {hmm(airway['offset'])}",
                        "ETT location": f"ETT location {airway['text']}, charted at {hmm(airway['offset'])}"}.get(
                airway["source"], f"{airway['text']} charted at {hmm(airway['offset'])}")
            via = f"via {tube} ({evidence})"
        lines.append(f"- **Invasive ventilation** since {hmm(episode['start'])} "
                     f"({format_span(t - episode['start'])} so far), {via}.")
        if support.get("also_running"):
            lines.append(f"- A non-invasive ventilation episode begun at {hmm(support['also_running']['start'])} is "
                         "also still open in the record.")
    elif status == "non-invasive ventilation":
        mask = (f", by {'; '.join(device['values'])} (charted at {hmm(device['offset'])})" if device
                else "; the mask is not charted")
        lines.append(f"- **Non-invasive ventilation**, not intubated, since {hmm(episode['start'])} "
                     f"({format_span(t - episode['start'])} so far){mask}.")
    elif status == "NIV mask without episode":
        lines.append(f"- **Not intubated; NIV mask charted**: {device_text(device)}. No non-invasive ventilation "
                     "episode is recorded.")
    elif status == "spontaneous breathing":
        level = support.get("level")
        who = "Tracheostomy" if trach is not None else "Not intubated"
        if level == "tracheostomy":
            text = f"- **Tracheostomy, breathing spontaneously**, no ventilation episode running ({trach_text()})"
            if device is not None and device["level"] != "endotracheal tube":
                text += f": {device_text(device)}."
            else:
                text += "; no oxygen device charted since" + (f" the ventilation ended at {hmm(invasive_end)}."
                                                              if invasive_end is not None else ".")
            lines.append(text)
        elif level == "room air":
            lines.append(f"- **{who}, breathing spontaneously on room air** (no oxygen device; charted at "
                         f"{at(device['offset'])}).")
        elif level == "conventional oxygen":
            lines.append(f"- **{who}, breathing spontaneously with conventional oxygen**: {device_text(device)}.")
        elif level == "high-flow nasal cannula":
            lines.append(f"- **{who}, on high-flow nasal cannula**: {device_text(device)}.")
        elif reason == "extubated":
            ext = support["extubation"]
            lines.append(f"- **{who}**: {ext['what']} at {at(ext['offset'])}; no oxygen device charted since.")
        elif reason == "NIV ended":
            lines.append(f"- **{who}**: the last non-invasive ventilation ended at "
                         f"{at(support['last_ended']['end'])}; no oxygen device charted since.")
        if trach is not None and level != "tracheostomy":
            lines.append(f"- Tracheostomy: {trach_text()}.")
        if support.get("no_extubation_after") is not None:
            lines.append(f"- No extubation is charted after the intubation at {hmm(support['no_extubation_after'])}, "
                         "but the oxygen device charted since is not an artificial airway.")
    elif status == "airway unclear":
        if reason == "intubation":
            lines.append(f"- **Airway unclear**: intubated at {at(support['intubation'])}, and no extubation is charted "
                         f"since, but no ventilation episode is running{ended_note}.")
            lines.append(f"- Charted since: {'; '.join(device['values'])} at {at(device['offset'])}." if device
                         else "- No oxygen device charted since the intubation.")
        elif reason == "tube":
            what = ("an endotracheal tube" if device["level"] == "endotracheal tube"
                    else "a T-piece (breathing through an artificial airway)")
            lines.append(f"- **Airway unclear**: {what} charted at {at(device['offset'])}"
                         f"{_as_charted(device['values'], device['level'])}, with no extubation charted since, but no "
                         f"invasive ventilation episode is running{ended_note}.")
        elif reason == "other device":
            lines.append(f"- **Airway unclear**: the oxygen device is charted as {'; '.join(device['values'])} at "
                         f"{at(device['offset'])}, which names no device.")
        elif reason == "episode ended":
            lines.append(f"- **Airway unclear**: the last invasive ventilation ended at {at(invasive_end)}, and neither "
                         "an extubation nor an oxygen device is charted since.")
        else:
            last = max(entry["offset"] for entry in (support.get("settings") or {}).values())
            lines.append(f"- **Airway unclear**: ventilator settings are charted (last at {at(last)}), but no "
                         "ventilation episode, airway event or oxygen device.")
    elif status == "ventilator, kind not recorded":
        if reason == "device":
            lines.append(f"- **On a ventilator**: {'; '.join(device['values'])} charted as the oxygen device at "
                         f"{at(device['offset'])}. This record (CareVue) has no ventilation episodes, so whether the "
                         "ventilation is invasive or non-invasive is not recorded.")
        else:
            last = max(entry["offset"] for entry in (support.get("settings") or {}).values())
            lines.append(f"- **Ventilator settings charted** (last at {at(last)}). This record (CareVue) has no "
                         "ventilation episodes, so whether the ventilation is invasive or non-invasive, or still "
                         "running, is not recorded.")
    elif str(source_system).lower() == "carevue":
        lines.append("- No ventilator settings, airway or oxygen device recorded up to this moment. For this patient's "
                     "era the settings are the only trace ventilation leaves, so absence is weaker evidence than it "
                     "looks.")
    else:
        lines.append("- Nothing charted up to this moment: no ventilation episode, airway event, oxygen device or "
                     "ventilator setting, so the chart says nothing either way.")

    settings, basis = support.get("settings") or {}, support.get("settings_basis")
    if basis == "episode":
        if settings:
            lines += ["- Settings of this episode (latest of each since it began):", *_setting_lines(settings)]
        else:
            lines.append("- No ventilator setting charted since this episode began.")
    elif basis == "ended episode" and settings:
        ended = support["settings_episode"]
        lines += [f"- Last ventilator settings, during the {EPISODE_NAME[ended['kind']]} that ended at "
                  f"{hmm(ended['end'])} (not current):", *_setting_lines(settings)]
    elif basis == "outside episode" and settings:
        lines += ["- Ventilator settings charted outside any ventilation episode (latest of each):",
                  *_setting_lines(settings)]
    elif basis == "carevue" and settings:
        lines += ["- Ventilator settings (latest of each; invasive or non-invasive is not recorded in this era):",
                  *_setting_lines(settings)]

    course = support.get("course") or []
    if course:
        by_minute: dict[int, list[str]] = {}
        for entry in course:
            by_minute.setdefault(int(entry["offset"]), []).append(_course_line(entry))
        lines += ["", "**Course so far** (oldest first; time h:mm after ICU admission; ventilation episodes, airway "
                      "events, and the oxygen device wherever the level of support changed outside an episode)", ""]
        lines += [f"- {hmm(minute)}  " + "; ".join(texts) for minute, texts in sorted(by_minute.items())]
    return "\n".join(lines)


def render_fluid_balance(balance: dict) -> str:
    """One fact per line: what came out, how fast, what went in."""
    lines = ["**Fluid balance**", ""]
    urine = balance.get("urine")
    if urine:
        hours, minutes = divmod(int(urine.get("covered_minutes") or 0), 60)
        span = (f"{hours} h" + (f" {minutes} min" if minutes else "")) if hours else f"{minutes} min"
        rate = ""
        if urine.get("ml_per_hour") is not None:
            rate = f", {urine['ml_per_hour']:g} mL/h"
            if urine.get("ml_per_kg_per_hour") is not None:
                rate += (f" = {urine['ml_per_kg_per_hour']:g} mL/kg/h "
                         f"at {balance['weight_kg']:g} kg")
        lines.append(f"- Urine: {urine['total_ml']:g} mL over {span}{rate}")
        if urine.get("last_hour_ml") is not None:
            lines.append(f"- In the last hour: {urine['last_hour_ml']:g} mL")
        elif urine.get("latest_when"):
            # 2026-12-07: was "In the last hour: 0 mL" whenever the hour's entry was not yet charted or stored
            lines.append(f"- In the last hour: no entry yet. The latest, {urine['latest_ml']:g} mL, was charted "
                         f"{urine['latest_when']}. A missing hourly entry is not 0 mL.")
        lines.append(
            f"- Charted {urine['n_records']} time(s), {urine['from']} to {urine['to']}"
        )
    else:
        lines.append(
            "- Urine: nothing recorded up to this moment. Hourly urine is charted "
            "only once a catheter is in, so this is not oliguria."
        )
    for entry in balance.get("outputs") or []:
        lines.append(
            f"- {entry['label']}: {entry['total']:g} {entry.get('unit') or ''}".rstrip()
            + f" over {entry['n']} record(s)"
        )
    intake = balance.get("intake")
    if intake:
        top = ", ".join(f"{e['label']} {e['ml']:g} mL" for e in intake.get("top") or [])
        lines.append(f"- Given: {intake['total_ml']:g} mL" + (f" ({top})" if top else ""))
        if urine:
            net = intake["total_ml"] - urine["total_ml"]
            lines.append(
                f"- Net: {net:+g} mL against urine alone. Only what was charted as "
                "given is counted; oral intake is not recorded."
            )
    else:
        lines.append("- Given: no infused volume recorded up to this moment.")
    if balance.get("entries"):
        lines += ["", "**Every output entry** (oldest first; time h:mm after ICU admission; each entry is the volume "
                  "charted at that time)", ""]
        lines += timed_lines(balance["entries"])
    return "\n".join(lines)

def _deid(text: str) -> str:
    """Flatten MIMIC-III's de-identification markers.

    Surrogate dates and names are written ``[**2100-1-1**]``. The brackets say
    honestly that the value was replaced, and they stay; the asterisks are
    markdown emphasis, so every redaction renders bold and a note reads as if
    the surrogate were the point of the sentence.
    """
    return re.sub(r"\[\*\*(.*?)\*\*\]", r"[\1]", text, flags=re.S)


#: The two pieces of dictation furniture that carry no words: a row of underscores (dashes, equals signs) between
#: the blocks of a dictated report, and the clip number of the dictation ("Clip # [Clip Number (Radiology) 123]").
_RULE = re.compile(r"^[_\-=*]{4,}$")
_CLIP = re.compile(r"\s*Clip #\s*\[[^\]]*\]\s*", re.I)


def _format_note(text: str) -> str:
    """One note or report as written: the de-identification markers flattened (:func:`_deid`), dictation rules and
    clip numbers dropped, trailing blanks and runs of empty lines closed up. Every other line stays, in its order.

    Until 2026-12-07 this pass gave a note structure: a line "Words: text" became a bold section header, sections
    under the same header were merged across the whole note, a line said twice was dropped, and lines beginning
    "Dr.", "signed", "dictated", "transcribed" or "cc:" went as signatures, as did lines holding only a date and a
    time. Built for dictated radiology reports, it scrambled the problem-by-problem notes of nurses and physicians
    (fresh review, 2026-12-07): on the notes the agent reads in the 300 official agent stays it moved text between
    sections in 91 of 162 nursing notes and 99 of 107 physician notes (the Assessment of one problem joined that of
    the next), and it cut clock times ("Levophed started at 14:30" became a header "Levophed Started At 14"). The
    Oracle reads every note as written (icu_gold.extract.fetch_notes), and so does the agent now.
    """
    lines: list[str] = []
    for raw in _deid(text).splitlines():
        line = _CLIP.sub(" ", raw).rstrip()
        if _RULE.match(line.strip()):
            continue
        if not line.strip():
            if not lines or lines[-1] == "":
                continue
            line = ""
        lines.append(line)
    return "\n".join(lines).strip()

def render_notes(result: dict, newest_first: bool = False) -> str:
    """The notes in the order given; ``newest_first`` (the agent's NursingAssessmentAndNotes since 2026-12-08) only
    says so in the heading."""
    if not result.get("available"):
        return f"**Clinical notes**\n\n{result.get('reason', 'Unavailable.')}"
    notes = result.get("notes") or []
    if not notes:
        return (
            # until 2026-12-06 also "Other patients here have notes, so this is a real absence rather than a
            # missing source": not true where MIMIC-III lacks a stretch's notes
            "**Clinical notes**\n\nNo notes in the record for this patient up to this moment."
        )
    lines = ["**Clinical notes**" + (", newest first" if newest_first else ""), ""]
    for note in notes:
        title = note.get("description") or note.get("category") or "Note"
        text = _format_note(note["text"])
        if note.get("prior_admission"):
            # an earlier admission's letter (mimic_fetch.fetch_prior_summaries): which admission it belongs to is the
            # first thing to know about it
            title = ("Addendum to the discharge summary of an earlier hospital admission"
                     if "addendum" in str(note.get("description") or "").casefold()
                     else "Discharge summary of an earlier hospital admission")
        elif note.get("category") and note.get("description") and \
                note["category"].casefold() not in note["description"].casefold():
            title = f"{note['description']} ({note['category']})"
        saves = int(note.get("saves") or 1)
        lines.append(f"#### {title} - {note['when']}"
                     + (f" (saved {saves} times; the latest save)" if saves > 1 else ""))
        lines.append(text.strip())
        lines.append("")
    return "\n".join(lines).rstrip()


# --------------------------------------------------------------------------
# Procedures and overview
# --------------------------------------------------------------------------


def render_procedures(procedures: list[dict], source_system: Optional[str] = None) -> str:
    if not procedures:
        if str(source_system).lower() == "carevue":
            return (
                "**Lines and procedures**\n\nNothing can be shown for this "
                "patient: in their era lines and bedside procedures were never "
                "recorded as such. It does not mean no lines are in - read them "
                "off the chart instead, where an invasive arterial pressure "
                "implies an arterial line."
            )
        return (
            "**Lines and procedures**\n\nNothing recorded up to this moment."
        )
    lines = ["**Lines and procedures**", ""]
    for entry in procedures:
        location = f" ({entry['location']})" if entry.get("location") else ""
        if entry.get("in_place"):
            when = f"in place since {entry['when']}" + (
                f", for {entry['in_place_for']}" if entry.get("in_place_for") else "")
        elif entry.get("until"):
            when = f"{entry['when']} to {entry['until']}"
        else:
            when = entry["when"]
        lines.append(f"- {entry['procedure']}{location} ({when})")
    return "\n".join(lines)


def render_chart_overview(overview: dict) -> str:
    lines = [
        f"**Chart inventory - ICU stay {overview['icustay_id']}**",
        "",
        f"Source system: {overview.get('source_system')} | "
        f"Unit: {overview.get('care_unit')}",
        f"Boundary: {overview.get('boundary')}",
        "",
        "Rows available up to this moment, by domain:",
    ]
    for entry in overview.get("domains", []):
        marker = "" if entry["rows_in_window"] else "   <- empty"
        lines.append(f"- {entry['domain']}: {entry['rows_in_window']}{marker}")

    gaps = overview.get("structural_gaps") or []
    if gaps:
        lines += ["", "**Structural gaps - these are properties of the record, not of the patient:**"]
        for gap in gaps:
            lines.append(f"- {gap}")

    concepts = overview.get("vital_concepts_resolved") or []
    if concepts:
        lines += ["", f"Vital-sign concepts resolvable for this stay ({len(concepts)}):",
                  "  " + ", ".join(concepts)]

    analytes = overview.get("laboratory_analytes_on_record") or []
    if analytes:
        lines += [
            "",
            f"Laboratory analytes on record up to this moment ({len(analytes)}). "
            "Ordering anything not on this list will return nothing:",
            "  " + ", ".join(analytes),
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Waveforms
# --------------------------------------------------------------------------


#: Flowsheet concepts, shortened for a table header. The coma scale keeps its
#: three columns here - a trajectory is exactly where a falling GCS shows - but
#: reads as one scale (2026-09-16).
_CHART_SHORT = {
    "GCS eye opening": "GCS E",
    "GCS verbal response": "GCS V",
    "GCS motor response": "GCS M",
    "Glasgow Coma Scale": "GCS total",
    "Blood glucose": "Glucose",
    "Heart rhythm": "Rhythm",
}

#: Monitor channels are named in full by the record; a table 200 characters
#: wide is unreadable, and these are the names on the bedside screen anyway.
_MONITOR_SHORT = {
    "Heart rate": "HR",
    "Pulse rate": "Pulse",
    "Respiratory rate": "RR",
    "Oxygen saturation": "SpO2",
    "Temperature": "Temp",
    "Mean arterial pressure (non-invasive)": "NIBP mean",
    "Systolic blood pressure (non-invasive)": "NIBP sys",
    "Diastolic blood pressure (non-invasive)": "NIBP dia",
    "Mean arterial pressure (arterial)": "ABP mean",
    "Systolic blood pressure (arterial)": "ABP sys",
    "Diastolic blood pressure (arterial)": "ABP dia",
    "Central venous pressure": "CVP",
    "Pulmonary artery pressure": "PAP",
}


# --------------------------------------------------------------------------
# Whole-domain reads (2026-09-16)
# --------------------------------------------------------------------------


#: Laboratory panels, the way results come back on a report and the way a
#: physician reads them (2026-09-16). Matched like the drug groups: first
#: fragment wins, and a fragment of three characters or fewer must match a whole
#: word, so "ph" is the blood gas and not phosphate.
LAB_PANELS: list[tuple[str, tuple[str, ...]]] = [
    ("Blood gas", ("ph", "po2", "pco2", "base excess", "calculated total co2",
                   "oxygen saturation", "lactate", "carboxyhemoglobin", "methemoglobin")),
    ("Electrolytes and renal", (
        "sodium", "potassium", "chloride", "bicarbonate", "anion gap", "urea nitrogen",
        "creatinine", "calcium", "magnesium", "phosphate", "osmolality", "glucose",
        "estimated gfr",
    )),
    ("Liver and pancreas", (
        "bilirubin", "alanine aminotransferase", "asparate aminotransferase",
        "alkaline phosphatase", "albumin", "amylase", "lipase", "ammonia",
        "total protein", "globulin", "ggt",
    )),
    ("Full blood count", (
        "white blood cells", "red blood cells", "hemoglobin", "hematocrit", "mcv", "mch",
        "mchc", "rdw", "platelet", "neutrophil", "lymphocyte", "monocyte", "eosinophil",
        "basophil", "bands", "metamyelocytes", "myelocytes", "blasts", "atypical",
        "promyelocytes", "nucleated red cells", "reticulocyte",
    )),
    ("Coagulation", ("pt", "ptt", "inr", "fibrinogen", "d-dimer", "thrombin")),
    ("Cardiac markers", ("troponin", "creatine kinase", "ck-mb", "ntprobnp", "bnp")),
    ("Infection and inflammation", (
        "c-reactive protein", "sedimentation rate", "procalcitonin",
    )),
    ("Endocrine", ("tsh", "cortisol", "hba1c", "thyroxine", "triiodothyronine", "vitamin")),
    ("Drug levels and toxicology", (
        "acetaminophen", "salicylate", "ethanol", "vancomycin", "gentamicin", "tobramycin",
        "digoxin", "phenytoin", "lithium", "barbiturate", "benzodiazepine", "tricyclic",
        "amphetamine", "cocaine", "opiate", "methadone",
    )),
]
LAB_PANEL_ORDER = [name for name, _ in LAB_PANELS] + ["Other"]


def lab_panel(analyte: str) -> str:
    """The panel a result would come back under."""
    low = str(analyte or "").casefold()
    for panel, fragments in LAB_PANELS:
        for fragment in fragments:
            if len(fragment) <= 3:
                if re.search(rf"(?<![a-z]){re.escape(fragment)}(?![a-z])", low):
                    return panel
            elif fragment in low:
                return panel
    return "Other"


def _lab_line(entry: dict, show_fluid: bool = True, show_when: bool = True) -> str:
    """One result: value, unit, whether it is outside the range, and the range."""
    latest, history = entry["latest"], entry.get("history") or []
    fluid = entry.get("fluid")
    name = entry["analyte"] + (
        f" ({fluid})" if show_fluid and fluid
        and str(fluid).casefold() not in ("blood", "") else ""
    )
    numeric = latest.get("value") is not None
    # "NEG mg/dL" is not a result. A qualitative value carries no unit, and a
    # range whose ends are equal ("ref 0-0") says nothing either.
    line = f"- {name}: " + (
        _fmt(latest.get("value"), latest.get("text"), latest.get("unit")) if numeric
        else str(latest.get("text") or "no value recorded")
    )
    direction = entry.get("direction")
    reference = entry.get("reference")
    if reference and (not numeric or reference[0] == reference[1]):
        reference = None
        direction = None
    if direction:
        line += f" **{direction}**"
    if reference:
        line += f" (ref {_fmt(reference[0], None, None)}-{_fmt(reference[1], None, None)})"
    elif latest.get("flag") and str(latest["flag"]).casefold() == "abnormal":
        line += " (flagged abnormal by the laboratory; no reference range on file)"
    if show_when:
        line += f", {latest['when']}"
    if history:
        # newest first, each with its draw time (since 2026-12-06)
        earlier = ", ".join(
            f"{_fmt(point.get('value'), point.get('text'), None)} ({hmm(point['offset'])})"
            for point in reversed(history)
        )
        line += f"; earlier {earlier}"
    return line


#: A urine specimen is read as a urinalysis, not as a chemistry list: how it
#: looks, what the stick says, what the microscope saw, then the sent chemistry.
URINE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Appearance", ("urine appearance", "urine color", "urine clarity", "odor")),
    ("Dipstick", ("blood", "protein", "glucose", "ketone", "nitrite", "leukocytes",
                  "bilirubin", "urobilinogen", "ph", "specific gravity")),
    ("Microscopy", ("rbc", "wbc", "bacteria", "casts", "epithelial", "yeast", "crystals",
                    "amorphous", "mucous", "hyaline", "sperm", "trichomonas",
                    "renal epithelial")),
    ("Sent chemistry", ("sodium", "potassium", "chloride", "creatinine", "urea nitrogen",
                        "osmolality", "albumin", "total protein", "calcium", "phosphate",
                        "uric acid", "amylase", "eosinophils")),
]
#: Rows that describe the specimen's handling rather than the patient.
URINE_WORKFLOW = ("hold", "length of urine collection", "specimen type", "source",
                  "collection")


def render_urinalysis(payload: dict) -> str:
    """The urine, as a urinalysis report reads."""
    analytes = payload.get("analytes") or []
    if not analytes:
        return ("**Urine**\n\nNo urine has been sent up to this moment. Urine output "
                "itself is in Fluid balance.")
    buckets: dict[str, list[dict]] = {}
    collection = None
    for entry in analytes:
        low = str(entry["analyte"]).casefold()
        if any(fragment in low for fragment in URINE_WORKFLOW):
            if "collection" in low:
                collection = str(entry["latest"].get("text") or "").strip().casefold()
            continue
        for group, fragments in URINE_GROUPS:
            if any(fragment in low for fragment in fragments):
                buckets.setdefault(group, []).append(entry)
                break
        else:
            buckets.setdefault("Other", []).append(entry)
    if not buckets:
        return ("**Urine**\n\nOnly specimen-handling rows are recorded up to this "
                "moment - no result yet.")
    # One specimen, one time: repeating it on fourteen lines is noise.
    times = {entry["latest"].get("when") for entry in analytes}
    one_moment = len(times) == 1
    when = analytes[0]["latest"].get("when")
    # with earlier specimens (listed after each value since 2026-12-06) the time is the latest specimen's
    earlier = any(entry.get("history") for entry in analytes)
    head = f"**Urine**\n\n{'Latest' if earlier else 'One'} {collection or ''} specimen".strip().replace("  ", " ")
    lines = [f"{head}, {when}." if when else f"{head}.", ""]
    for group, _ in URINE_GROUPS + [("Other", ())]:
        if group not in buckets:
            continue
        lines.append(f"*{group}*")
        lines += [_lab_line(entry, show_fluid=False, show_when=not one_moment)
                  for entry in buckets[group]]
        lines.append("")
    return "\n".join(lines).rstrip()


def render_lab_panel(payload: dict, title: str = "Laboratory",
                     empty_note: Optional[str] = None, by_panel: bool = True) -> str:
    """Every analyte resulted by now, in panels, with the laboratory's ranges."""
    analytes = payload.get("analytes") or []
    if not analytes:
        return f"**{title}**\n\n" + (
            empty_note
            or "Nothing resulted for this patient yet. That is an absence of "
               "results, not a set of normal ones."
        )
    flagged = sum(1 for entry in analytes if entry.get("direction"))
    lines = [
        f"**{title}**",
        "",
        # "from 48 hours before ICU admission" since 2026-12-07: every other source reaches back to the hospital
        # admission now, the laboratory results 48 h before the unit door as in the Oracle's input
        f"Everything resulted from 48 hours before ICU admission up to this moment: "
        f"{payload.get('n_analytes', len(analytes))} "
        f"analyte(s), {payload.get('n_results', 0)} result(s), {flagged} outside the "
        "reference range. Times are when the sample was drawn; a result is listed once "
        "the laboratory had reported it. Each latest result is followed by every earlier one, "
        "newest first, with its draw time (h:mm after ICU admission). Anything not listed has not "
        "come back - which is not the same as a normal value.",
        "",
    ]
    if not by_panel:
        lines += [_lab_line(entry) for entry in analytes]
        return "\n".join(lines)
    buckets: dict[str, list[dict]] = {}
    for entry in analytes:
        buckets.setdefault(lab_panel(entry["analyte"]), []).append(entry)
    for panel in LAB_PANEL_ORDER:
        if panel not in buckets:
            continue
        lines.append(f"*{panel}*")
        lines += [_lab_line(entry) for entry in buckets[panel]]
        lines.append("")
    return "\n".join(lines).rstrip()

def render_microbiology_all(payload: dict) -> str:
    specimens = payload.get("specimens") or []
    if not specimens:
        return (
            "**Microbiology**\n\nNo specimen was sent up to this moment. Nothing "
            "was cultured yet - this is not a negative culture."
        )
    lines = [
        "**Microbiology**",
        "",
        f"{len(specimens)} specimen(s) sent up to this moment. Times are when the "
        "specimen was taken; each shows what the laboratory had reported by now.",
        "",
    ]
    for specimen in specimens:
        header = f"- {specimen['site']} taken {specimen['taken_when']}:"
        stage = specimen.get("stage")
        if specimen.get("no_growth"):
            lines.append(
                header + " final report, nothing grew. That is a real negative culture, "
                "not missing paperwork."
            )
            continue
        if stage == "pending":
            lines.append(header + " result pending.")
            continue
        if stage == "positive_flag":
            lines.append(header + " positive - the laboratory has called; organism and "
                                  "sensitivities to follow.")
            continue
        if stage == "organism":
            header += " organism identified, sensitivities pending."
        lines.append(header)
        for organism in specimen["organisms"]:
            lines.append(f"    {organism['organism']}")
            sensitivities = organism.get("sensitivities") or []
            if sensitivities:
                lines.append(
                    "      "
                    + ", ".join(
                        f"{s['antibiotic']} {s['interpretation'] or '?'}" for s in sensitivities
                    )
                )
    return "\n".join(lines)


def render_imaging(result: dict) -> str:
    lines = ["**Imaging**", ""]
    performed = result.get("performed") or []
    if performed:
        lines.append("Studies recorded as done up to this moment:")
        lines += [f"- {entry['study']} ({entry['when']})" for entry in performed]
        lines.append("")
    reports = result.get("reports") or []
    if reports:
        lines.append(f"{len(reports)} report(s) up to this moment:")
        lines.append("")
        for note in reports:
            title = note.get("description") or note.get("category") or "Report"
            text = _format_note(note["text"])
            lines.append(f"#### {title} - {note['when']}")
            lines.append(text.strip())
            lines.append("")
        lines += _pending_reports(result)
        return "\n".join(lines).rstrip()
    pending = _pending_reports(result)
    if pending:
        return "\n".join(lines + pending).rstrip()
    lines.append(
        result.get("reason")
        or "No imaging report falls up to this moment. The study may "
           "not have been done, or may not have been reported yet at this point."
    )
    return "\n".join(lines)


def _pending_reports(result: dict) -> list[str]:
    """Studies done whose report had not come back - known to have happened, not what they showed."""
    pending = result.get("pending") or []
    if not pending:
        return []
    return (["", "Done, report not back yet:"]
            + [f"- {entry.get('description') or 'Imaging study'} ({entry['when']})"
               for entry in pending])


def render_background(payload: dict) -> str:
    """Admission context and the reconstructed history, as one answer."""
    form = payload.get("admission_form") or []
    return (
        render_admission_context(payload.get("context") or {})
        + "\n\n"
        + render_past_history(payload.get("history"), admission_form=bool(form))
        + ("\n\n" + render_admission_form(form) if form else "")
    )

