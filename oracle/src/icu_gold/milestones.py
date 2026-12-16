"""The stay's turning points for the console's position strip, read off the record.

Intubation and extubation, vasopressors on and off, transfusion, cross-sectional
imaging, trips to the OR, dialysis, code-status changes, death: facts a physician
orients by, taken from the same records the timeline shows. Nothing here comes
from a model or from the endpoint definitions (Sepsis-3, KDIGO), which are
constructs, not events.

``milestones(records, horizon=...)`` sees only what it is given. The validation
console passes the records the blinded agent could read at the window edge, so a
milestone can never say more than the record on screen: an infusion counts as
stopped only when its last row says so and ``PRESSOR_GAP`` minutes have passed before
the edge. A span still running at the edge (an infusion, a ventilation run) arrives
with the edge as its end (``label_review_gui.agent_records``, 2026-10-14), so it never
reads as stopped.
"""

from __future__ import annotations

import re

#: Kinds, in the order the page's legend lists them.
KINDS = ("airway", "circulation", "imaging", "procedure", "care")

PRESSOR = re.compile(r"^IN (Norepinephrine|Phenylephrine|Vasopressin|Epinephrine|Dopamine|"
                     r"Dobutamine|Milrinone)\b")
BLOOD = {"Packed Red Blood Cells": "red cells", "OR Packed RBC Intake": "red cells",
         "Fresh Frozen Plasma": "plasma", "Platelets": "platelets",
         "OR Platelet Intake": "platelets", "Cryoprecipitate": "cryo",
         "OR Cryoprecipitate Intake": "cryo"}
#: How the strip names them: the drug, not "pressor". "Norepi off" stays true at a
#: validation edge even when a vasopressin row started before it is not stored yet.
SHORT = {"Norepinephrine": "Norepi", "Phenylephrine": "Phenyl", "Vasopressin": "Vaso",
         "Epinephrine": "Epi", "Dopamine": "Dopa", "Dobutamine": "Dobut", "Milrinone": "Milrinone"}
#: An infusion paused for less than this is the same run of it.
PRESSOR_GAP = 120
#: Transfusions within this of each other are one episode.
BLOOD_GAP = 360
#: Imaging studies within this of each other are one trip.
IMAGING_GAP = 90

#: Point procedures worth a mark: record name -> (kind, label).
POINT = {
    "PROC Intubation": ("airway", "Intubated"),
    "PROC Extubation": ("airway", "Extubated"),
    "PROC Unplanned Extubation (patient-initiated)": ("airway", "Self-extubated"),
    "PROC Unplanned Extubation (non-patient initiated)": ("airway", "Unplanned extubation"),
    "PROC Percutaneous Tracheostomy": ("airway", "Tracheostomy"),
    "PROC Respiratory Arrest": ("airway", "Respiratory arrest"),
    "PROC Cardiac Arrest": ("circulation", "Cardiac arrest"),
    "PROC IABP line": ("circulation", "IABP"),
    "PROC PA Catheter": ("circulation", "PA catheter"),
    "PROC CCO PAC": ("circulation", "PA catheter"),
    "PROC Bronchoscopy": ("procedure", "Bronchoscopy"),
    "PROC Endoscopy": ("procedure", "Endoscopy"),
    "PROC Chest Tube Placed": ("procedure", "Chest tube"),
    "PROC Thoracentesis": ("procedure", "Thoracentesis"),
    "PROC Paracentesis": ("procedure", "Paracentesis"),
    "PROC Lumbar Puncture": ("procedure", "Lumbar puncture"),
    "PROC PEG Insertion": ("procedure", "PEG"),
    "PROC Interventional Radiology": ("procedure", "Interventional radiology"),
    "PROC Angiography": ("procedure", "Angiography"),
    "PROC Family meeting held": ("care", "Family meeting"),
}
#: Procedures that run for a while: the mark goes at the start of each run.
RUNS = {"PROC Hemodialysis": "Haemodialysis", "PROC Dialysis - CRRT": "CRRT",
        "PROC Non-invasive Ventilation": "NIV"}
#: Imaging charted as a procedure; dropped when a report of the same modality
#: (which names the body part) sits within three hours.
PROC_IMAGING = {"PROC CT scan": "CT", "PROC Magnetic Resonance Imaging": "MRI",
                "PROC Ultrasound": "US", "PROC Transthoracic Echo": "Echo",
                "PROC Trans Esophageal Echo": "TEE"}
REGIONS = (("C-SPINE", "C-spine"), ("L-SPINE", "L-spine"), ("T-SPINE", "T-spine"),
           ("HEAD", "head"), ("BRAIN", "head"), ("NECK", "neck"), ("SINUS", "sinuses"),
           ("CHEST", "chest"), ("ABD", "abdomen"), ("PELVIS", "pelvis"),
           ("LIVER", "liver"), ("GALLBLADDER", "liver"), ("RENAL", "kidneys"),
           ("KIDNEY", "kidneys"), ("CAROTID", "carotids"), ("LOWER EXT", "leg veins"),
           ("UP EXT", "arm veins"), ("EXT VEINS", "veins"))
CODE = {"full code": "Full code", "dnr (do not resuscitate)": "DNR", "dnr / dni": "DNR/DNI",
        "dni (do not intubate)": "DNI", "comfort measures only": "Comfort care",
        "cpr not indicated": "CPR not indicated"}


def _mark(at, kind, label, detail, record_id):
    return {"at_min": round(at, 1), "kind": kind, "label": label, "detail": detail,
            "record": record_id}


def _clock(minutes):
    sign = "-" if minutes < 0 else ""
    m = abs(int(round(minutes)))
    return f"{sign}{m // 60}:{m % 60:02d}"


def imaging_label(description):
    """``CT HEAD W/O CONTRAST`` -> ``CT head``; None for plain films and addenda."""
    d = " " + (description or "").upper() + " "
    modality = ("CTA" if re.search(r"[ (]CTA[ )]", d) else "CT" if re.search(r"[ (]CT[ )]", d)
                else "MRI" if re.search(r"[ (](MR|MRI|MRA|MRV|MRCP)[ )]", d)
                else "US" if re.search(r" US |ULTRASOUND|DUPLEX|VEINS|CAROTID SERIES", d)
                else None)
    if not modality:
        return None
    region = next((name for key, name in REGIONS if key in d), None)
    return f"{modality} {region}" if region else modality


def _runs(segments, gap):
    """Merge (start, end, record) segments closer than ``gap`` into runs."""
    runs = []
    for start, end, rec in sorted(segments, key=lambda s: s[0]):
        if runs and start <= runs[-1]["end"] + gap:
            runs[-1]["end"] = max(runs[-1]["end"], end)
            runs[-1]["records"].append(rec)
        else:
            runs.append({"start": start, "end": end, "records": [rec]})
    return runs


def milestones(records, horizon=None, death_min=None):
    """Turning points of the stay, oldest first.

    ``horizon``: the last minute the caller's view reaches (the window edge in
    validation; None for the whole stay). ``death_min``: when the patient died,
    for a hindsight view only.
    """
    timed = [r for r in records if r.get("t") is not None and not r.get("date_only")]
    end_of_view = horizon if horizon is not None else max((r["t"] for r in timed), default=0)
    out = []

    # --- airway: invasive ventilation runs, and the point procedures -------------
    vent = [r for r in timed if r["name"] == "PROC Invasive Ventilation"]
    points = [r for r in timed if r["name"] in POINT]
    vent_runs = _runs([(r["t"], (r.get("extra") or {}).get("end", r["t"]), r) for r in vent], 60)
    # A ventilation row is stored when the run ends, so at a validation edge a
    # patient on the ventilator has none yet; the charted ventilator mode says so.
    # Only there: over the whole stay the rows are complete, and a mode charted
    # without one is as often CPAP by mask as a tube.
    charted = [(r["t"], r["t"], r) for r in timed if horizon is not None
               and r["name"] == "Ventilator mode"
               and str(r.get("value") or "").strip() not in ("", "Standby")]
    for run in _runs(charted, 360):
        covered = any(v["start"] - 120 <= run["start"] <= v["end"] + 120 for v in vent_runs)
        intubated = any(p["name"] == "PROC Intubation" and abs(p["t"] - run["start"]) <= 120
                        for p in points)
        if not covered and not intubated:
            out.append(_mark(max(run["start"], 0), "airway", "On ventilator",
                             f"ventilator mode {run['records'][0].get('value')} charted",
                             run["records"][0]["id"]))
    for run in vent_runs:
        if run["start"] <= 15:
            out.append(_mark(max(run["start"], 0), "airway", "Ventilated",
                             "on invasive ventilation from ICU admission", run["records"][0]["id"]))
        elif not any(p["name"] == "PROC Intubation" and abs(p["t"] - run["start"]) <= 90
                     for p in points):
            out.append(_mark(run["start"], "airway", "Intubated",
                             "invasive ventilation started", run["records"][0]["id"]))
        ended = run["end"]
        extubated = any("Extubation" in p["name"] and abs(p["t"] - ended) <= 90 for p in points)
        closing = death_min is not None and ended >= death_min - 60
        if not extubated and not closing and ended < end_of_view - 30:
            out.append(_mark(ended, "airway", "Off ventilator",
                             f"invasive ventilation {_clock(run['start'])}–{_clock(ended)}",
                             run["records"][-1]["id"]))
    for p in points:
        if p["t"] >= 0:
            kind, label = POINT[p["name"]]
            out.append(_mark(p["t"], kind, label, p["name"][5:], p["id"]))
    for name, label in RUNS.items():
        segs = [(r["t"], (r.get("extra") or {}).get("end", r["t"]), r)
                for r in timed if r["name"] == name]
        for run in _runs(segs, 120):
            if run["start"] >= 0:
                out.append(_mark(run["start"], "airway" if label == "NIV" else "procedure",
                                 label, f"{name[5:]} from {_clock(run['start'])}",
                                 run["records"][0]["id"]))

    # --- circulation: vasopressor runs, transfusion episodes ---------------------
    segs = []
    for r in timed:
        m = PRESSOR.match(r["name"])
        if m:
            segs.append((r["t"], (r.get("extra") or {}).get("end", r["t"]), r))
    for run in _runs(segs, PRESSOR_GAP):
        drugs = sorted({PRESSOR.match(r["name"]).group(1).lower() for r in run["records"]})
        start = max(run["start"], 0)
        first = PRESSOR.match(run["records"][0]["name"]).group(1)
        out.append(_mark(start, "circulation", f"{SHORT[first]} on",
                         ", ".join(drugs) + (" (running at ICU admission)" if run["start"] < 0
                                             else ""), run["records"][0]["id"]))
        closing = death_min is not None and run["end"] >= death_min - 60
        # "Changed" hands over to a row not stored yet: the drug is still running
        last = {}
        for r in sorted(run["records"], key=lambda r: r["t"]):
            last[PRESSOR.match(r["name"]).group(1)] = r
        stopped = all((r.get("extra") or {}).get("status") != "Changed" for r in last.values())
        if stopped and run["end"] + PRESSOR_GAP <= end_of_view and not closing:
            final = max(last, key=lambda d: (last[d].get("extra") or {}).get("end", last[d]["t"]))
            out.append(_mark(run["end"], "circulation", f"{SHORT[final]} off",
                             f"{', '.join(drugs)} {_clock(start)}–{_clock(run['end'])}",
                             run["records"][-1]["id"]))
    blood = [(r["t"], r["t"], r) for r in timed if r["t"] >= 0
             and r.get("group") == "drug" and r["name"][3:] in BLOOD]
    for run in _runs(blood, BLOOD_GAP):
        count = {}
        for r in run["records"]:
            what = BLOOD[r["name"][3:]]
            count[what] = count.get(what, 0) + 1
        out.append(_mark(run["start"], "circulation", "Transfusion",
                         ", ".join(f"{k} ×{v}" for k, v in count.items()),
                         run["records"][0]["id"]))

    # --- imaging: reports name the body part; procedures fill the gaps -----------
    studies = []
    for r in timed:
        if r.get("type") == "note" and str(r.get("name", "")).strip() == "Radiology":
            label = imaging_label(r.get("description"))
            if label:
                studies.append((r["t"], r["t"], {**r, "_label": label}))
    for r in timed:
        modality = PROC_IMAGING.get(r["name"])
        if modality and not any(s[2]["_label"].split()[0].startswith(modality[:2])
                                and abs(s[0] - r["t"]) <= 180 for s in studies):
            studies.append((r["t"], r["t"], {**r, "_label": modality}))
    for run in _runs([s for s in studies if s[0] >= 0], IMAGING_GAP):
        labels = list(dict.fromkeys(r["_label"] for r in run["records"]))
        short = labels[0] + (f" +{len(labels) - 1}" if len(labels) > 1 else "")
        out.append(_mark(run["start"], "imaging", short, ", ".join(labels),
                         run["records"][0]["id"]))

    # --- procedure: trips to the OR -------------------------------------------
    sent = sorted((r for r in timed if r["name"] == "PROC OR Sent" and r["t"] >= 0),
                  key=lambda r: r["t"])
    back = sorted((r for r in timed if r["name"] == "PROC OR Received"), key=lambda r: r["t"])
    for r in sent:
        ret = next((b for b in back if r["t"] < b["t"] <= r["t"] + 1440), None)
        out.append(_mark(r["t"], "procedure", "To OR",
                         f"back at {_clock(ret['t'])}" if ret else "sent to the OR", r["id"]))

    # --- care: code status changes, death -------------------------------------
    previous, code = None, []
    for r in sorted((r for r in timed if r["name"] == "Code Status"), key=lambda r: r["t"]):
        value = CODE.get(str(r.get("value") or "").strip().lower(), str(r.get("value") or "").strip())
        if value and value != previous and (previous is not None or value != "Full code"):
            # e.g. DNR, then DNR/DNI 20 minutes later: one decision, charted twice - keep where it settled
            was = previous
            if code and r["t"] - code[-1]["at_min"] <= 60:
                was = code.pop()["detail"].partition("(was ")[2].rstrip(")") or None
            code.append(_mark(max(r["t"], 0), "care", value,
                              f"code status {value}" + (f" (was {was})" if was else ""), r["id"]))
        previous = value or previous
    out += code
    if death_min is not None:
        # rows charted after death (a terminal extubation filed late) say nothing new
        out = [m for m in out if m["at_min"] <= death_min]
        out.append(_mark(death_min, "care", "Died", "death in the ICU", None))

    if horizon is not None:
        out = [m for m in out if m["at_min"] <= horizon]
    # the same mark twice within the hour (an intubation charted by two routes)
    out.sort(key=lambda m: (m["at_min"], KINDS.index(m["kind"])))
    kept = []
    for m in out:
        if not any(k["label"] == m["label"] and m["at_min"] - k["at_min"] <= 60 for k in kept):
            kept.append(m)
    return kept
