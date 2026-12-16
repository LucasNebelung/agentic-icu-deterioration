"""One vocabulary for what a record *is*, shared by the console and the timeline.

The review console groups records so the timeline can carry a consistent icon
per kind of finding: a physician scanning a stay should be able to tell a
ventilator change from a culture result without reading either. Grouping by
``D_ITEMS`` category would be the obvious route, but that column is NULL for
almost every CareVue row, so the rules below work off the concept name that
``extract.py`` already resolved.

Also here: the candidate problem list offered under the free-text problem field.
Suggestions only - a reference annotation needs the clinician's own words, so
the field stays free text and the list is a shortcut, never a closed set.
"""

from __future__ import annotations

#: group -> (label, icon key). Icon keys are drawn in the page; the label is
#: what appears on a timeline row and in the filter chips.
GROUPS = {
    "note": ("Clinical note", "note"),
    "lab": ("Laboratory", "lab"),
    "culture": ("Microbiology", "culture"),
    "drug": ("Infusion or drug", "drug"),
    "airway": ("Ventilation and airway", "lungs"),
    "procedure": ("Procedure", "procedure"),
    "neuro": ("Neurology and sedation", "brain"),
    "exam": ("Examination", "exam"),
    "output": ("Fluid output", "output"),
    "vital": ("Vital signs", "pulse"),
    "other": ("Other charting", "other"),
}
#: Reading order inside a half hour: the flowsheet first (vitals, ventilation,
#: neurology, examination, fluids), then drugs, results and procedures, and the
#: long narrative notes last so they do not push the numbers off screen.
GROUP_ORDER = ("vital", "airway", "neuro", "exam", "output", "drug", "lab",
               "culture", "procedure", "other", "note")

VITAL_NAMES = frozenset({
    "Heart rate", "Respiratory rate", "Oxygen saturation", "Temperature",
    "Temperature Site", "Central venous pressure", "Cardiac output",
    "Systolic blood pressure (arterial)", "Diastolic blood pressure (arterial)",
    "Mean arterial pressure (arterial)",
    "Systolic blood pressure (non-invasive)",
    "Diastolic blood pressure (non-invasive)",
    "Mean arterial pressure (non-invasive)",
    "ART BP Systolic", "ART BP Diastolic", "ART BP mean",
    "Pulmonary Artery Pressure systolic", "Pulmonary Artery Pressure diastolic",
    "Pulmonary Artery Pressure mean",
    # Bedside (fingerstick) glucose is charted with the vitals, not drawn as a lab.
    "Blood glucose",
    # The monitor's rhythm is read with the vitals and drawn on the Record tab's
    # vital-signs rows (2026-09-24), not filed under the cardiac examination.
    "Heart rhythm", "Ectopy Type 1", "Ectopy Frequency 1", "Ectopy Type 2",
    "Ectopy Frequency 2",
})
#: First match wins, so specific patterns precede general ones.
NAME_RULES = (
    ("airway", ("ventilator", "vent ", "tidal volume", "peep", "fio2", "airway",
                "o2 delivery", "oxygen flow", "inspiratory", "expirat", "plateau",
                "mean airway", "minute volume", "psv", "ett ", "humid", "apnea",
                "flow pattern", "flow rate", "flow sensitivity", "intubat",
                "respiratory rate (set)", "respiratory rate (spontaneous)",
                "slope", "paw", "vti", "fspn", "spont vt", "spont rr", "niv",
                "inspired gas", "cuff pressure", "cuff volume", "sbt", "rsbi")),
    ("neuro", ("intra cranial", "intracranial", "cerebral perfusion",
               "gcs", "riker", "rass", "sedation", "level of conscious",
               "orientation", "pupil", "strength", "movement", "speech",
               "behavior", "seizure", "follows commands", "reflex", "sensation",
               "communication", "response to stimuli", "neuro", "daily wake up",
               "pain", "richmond", "delirium", "response", "pronator",
               "facial droop", "cam-icu")),
    ("exam", ("lung sounds", "respiratory pattern", "respiratory effort", "cough",
              "bowel", "abdominal", "pulse ", "pulses", "edema", "urine appearance",
              "urine color", "oral cavity", "skin", "stool", "flatus", "nares",
              "gi #", "chest tube", "ct #", "angio", "crepitus", "dressing",
              "heart rhythm", "ectopy", "abi ", "capillary", "iabp", "balloon",
              "ballon", "impella", "pacer", "pacemaker", "temporary atrial",
              "temporary vent", "assisted systole", "augmented diastole", "baedp",
              "unassisted", "paedp", "le temp", "ue temp", "le color", "ue color",
              "graft/flap", "guaiac", "sputum", "pa line")),
)
SOURCE_GROUP = {"LABEVENTS": "lab", "MICROBIOLOGY": "culture",
                "INPUTEVENTS": "drug", "PROCEDUREEVENTS": "procedure",
                "OUTPUTEVENTS": "output", "NOTEEVENTS": "note"}


def group_for(name: str, source: str, kind: str) -> str:
    """``kind`` is the console's own 'note'/'measurement' split."""
    if kind == "note":
        return "note"
    table = (source or "").split(":")[0]
    if table in SOURCE_GROUP:
        return SOURCE_GROUP[table]
    if name in VITAL_NAMES:
        return "vital"
    low = (name or "").casefold()
    for group, patterns in NAME_RULES:
        if any(pattern in low for pattern in patterns):
            return group
    return "other"


# ---------------------------------------------------------------------------
# Where each finding sits on its line
# ---------------------------------------------------------------------------
# The timeline used to print a group's records in charting-id order, so PEEP led
# one half hour and came tenth in the next, and two charting times were merged
# into one line under the first time. Each record now carries a fixed place:
# a *panel* (one line per charting time and panel - blood gas, chemistry; cardiac,
# respiratory exam) and a rank inside it, the order a clinician reads a
# flowsheet in. ``combo`` joins parts that are one reading (systolic/diastolic/
# mean, GCS E/V/M, four lung fields). ``muted`` panels (ventilator alarm limits,
# equipment) print small, after the numbers that matter.
#
# Names are matched case-insensitively: exact, ``prefix*`` or ``*suffix``.
# Anything unlisted goes to the group's catch-all panel, alphabetically, so a
# new item is still shown - just last.

def _p(key, label, *entries, muted=False):
    return (key, label, muted, entries)


_BP = lambda kind, short, s, d, m: (((s,), short, f"{kind}.s"), ((d,), short, f"{kind}.d"),
                                    ((m,), short, f"{kind}.m"))

LAYOUT = {
    "vital": (
        _p("vitals", "",
           (("heart rate",), "HR", None),
           *_BP("abp", "ABP", "systolic blood pressure (arterial)",
                "diastolic blood pressure (arterial)", "mean arterial pressure (arterial)"),
           *_BP("abp", "ABP", "art bp systolic", "art bp diastolic", "art bp mean"),
           *_BP("nbp", "NBP", "systolic blood pressure (non-invasive)",
                "diastolic blood pressure (non-invasive)",
                "mean arterial pressure (non-invasive)"),
           (("oxygen saturation",), "SpO2", None),
           (("respiratory rate",), "RR", None),
           (("temperature",), "Temp", "temp.v"),
           (("temperature site",), "Temp", "temp.site"),
           (("central venous pressure",), "CVP", None),
           *_BP("pap", "PAP", "pulmonary artery pressure systolic",
                "pulmonary artery pressure diastolic", "pulmonary artery pressure mean"),
           (("cardiac output",), "CO", None),
           (("blood glucose",), "Glucose", None),
           (("heart rhythm",), "Rhythm", None),
           (("ectopy type 1",), "Ectopy", None),
           (("ectopy frequency 1",), "Ectopy freq", None),
           (("ectopy type 2",), "Ectopy 2", None),
           (("ectopy frequency 2",), "Ectopy 2 freq", None)),
    ),
    "airway": (
        _p("settings", "Settings",
           (("o2 delivery device",), "O2", None),
           (("oxygen flow", "flow rate (l/min)"), "O2 flow", None),
           (("niv mask",), "NIV mask", None),
           (("ventilator mode",), "Mode", None),
           (("fio2",), "FiO2", None),
           (("peep",), "PEEP", None),
           (("psv level",), "PS", None),
           (("tidal volume (set)",), "Vt set", None),
           (("respiratory rate (set)",), "RR set", None),
           (("inspiratory time",), "Ti", None),
           (("inspiratory ratio",), "I:E", "ie.i"),
           (("expiratory ratio",), "I:E", "ie.e")),
        _p("measured", "Measured",
           (("tidal volume (observed)",), "Vt", None),
           (("tidal volume (spontaneous)", "spont vt"), "Vt spont", None),
           (("respiratory rate (spontaneous)", "respiratory rate (total)", "spont rr"),
            "RR spont", None),
           (("minute volume",), "MV", None),
           (("peak inspiratory pressure",), "Ppeak", None),
           (("plateau pressure",), "Pplat", None),
           (("mean airway pressure",), "Pmean", None),
           (("cuff pressure",), "Cuff", None)),
        _p("weaning", "Weaning",
           (("sbt started",), "SBT started", None),
           (("sbt successfully completed",), "SBT completed", None),
           (("sbt deferred",), "SBT deferred", None), (("rsbi deferred",), "RSBI deferred", None)),
        _p("alarms", "Alarm limits",
           (("paw high",), None, None), (("vti high",), None, None),
           (("fspn high",), None, None), (("apnea interval",), None, None),
           muted=True),
        _p("equipment", "Equipment",
           (("airway type",), None, None),
           (("ett size (id)",), "ETT", None),
           (("ett mark (cm)",), "ETT mark", None),
           (("ett mark (location)",), "ETT mark at", None),
           (("known difficult intubation",), "Difficult airway", None),
           (("ventilator type",), None, None),
           (("humidification",), None, None),
           (("flow pattern",), None, None), (("flow rate (variable/fixed)",), None, None),
           (("flow sensitivity",), None, None), (("slope",), None, None),
           (("ventilator tank*",), None, None),
           (("cuff volume*",), None, None), (("inspired gas temp*",), None, None),
           muted=True),
    ),
    "neuro": (
        # Intracranial pressure leads: the neurological number no other line carries.
        _p("icp", "ICP / drain",
           (("intra cranial pressure",), "ICP", None),
           (("intra cranial pressure #2",), "ICP 2", None),
           (("cerebral perfusion pressure",), "CPP", None),
           (("neuro drain #1 level",), "Drain level", None),
           (("neuro drain #1 status",), "Drain", None),
           (("neuro drain #1 drainage",), "Drainage", None),
           (("neuro drain #1 type",), "Drain type", None),
           (("neuro drain #1 landmark",), "Landmark", None),
           (("neuro drain*",), None, None)),
        _p("consciousness", "",
           (("gcs eye opening",), "GCS", "gcs.e"),
           (("gcs verbal response",), "GCS", "gcs.v"),
           (("gcs motor response",), "GCS", "gcs.m"),
           (("richmond-ras scale",), "RASS", None),
           (("riker-sas scale",), "SAS", None),
           (("goal richmond-ras scale",), "RASS goal", None),
           (("level of consciousness",), "LOC", None),
           (("orientation",), None, None),
           (("orientation to*",), None, None),
           (("follows commands",), None, None),
           (("speech",), None, None), (("communication",), None, None),
           (("behavior",), None, None),
           (("response to stimuli*",), "Response", None),
           (("response",), "Response", None),
           (("cam-icu*",), "CAM-ICU", None),
           (("delirium assessment",), "Delirium", None),
           (("daily wake up",), "Wake-up", None),
           (("daily wake up deferred",), "Wake-up deferred", None)),
        _p("motor", "Motor / sensory",
           (("spontaneous movement",), None, None),
           (("ru strength/movement",), "RU", None), (("lu strength/movement",), "LU", None),
           (("rl strength/movement",), "RL", None), (("ll strength/movement",), "LL", None),
           (("strength r arm",), None, None), (("strength l arm",), None, None),
           (("strength r leg",), None, None), (("strength l leg",), None, None),
           (("rue sensation",), None, None), (("lue sensation",), None, None),
           (("rle sensation",), None, None), (("lle sensation",), None, None),
           (("pronator drift*",), None, None), (("facial droop",), None, None),
           (("neuro symptoms",), None, None)),
        _p("pupils", "Pupils / reflexes",
           (("pupil size right",), "Pupils", "pupil.sr"),
           (("pupil response right",), "Pupils", "pupil.rr"),
           (("pupil size left",), "Pupils", "pupil.sl"),
           (("pupil response left",), "Pupils", "pupil.rl"),
           (("gag reflex",), "Gag", None), (("cough reflex",), "Cough", None),
           (("corneal reflex right",), "Corneal R", None),
           (("corneal reflex left",), "Corneal L", None)),
        _p("pain", "Pain",
           (("pain present", "currently experiencing pain"), "Present", None),
           (("pain level",), "Level", None),
           (("pain level response",), "Level (response)", None),
           (("pain level acceptable",), "Acceptable", None),
           (("pain location",), "Location", None), (("pain type",), "Type", None),
           (("pain cause",), "Cause", None),
           (("pain assessment method",), "Method", None),
           (("pain management",), "Management", None),
           (("unable to assess pain",), "Unable to assess", None),
           (("baseline pain level",), "Baseline", None)),
    ),
    "exam": (
        _p("cardiac", "Cardiac",
           (("radial pulse r",), None, None), (("radial pulse l",), None, None),
           (("dorsal pedpulse r",), None, None), (("dorsal pedpulse l",), None, None),
           (("posttib. pulses r",), None, None), (("posttib. pulses l",), None, None),
           (("capillary refill r",), None, None), (("capillary refill l",), None, None),
           (("*ue temp", "*le temp"), None, None), (("*ue color", "*le color"), None, None)),
        _p("devices", "Pacer / IABP",
           (("temporary pacemaker*",), None, None), (("temporary atrial*",), None, None),
           (("temporary ventricular*", "temporary venticular*"), None, None),
           (("intra aortic ballon pump setting",), "IABP setting", None),
           (("iabp mean",), None, None), (("augmented diastole",), None, None),
           (("assisted systole",), None, None), (("unassisted systole",), None, None),
           (("baedp",), None, None), (("paedp",), None, None)),
        _p("resp", "Respiratory",
           (("respiratory pattern",), "Pattern", None),
           (("respiratory effort",), "Effort", None),
           (("rul lung sounds",), "Lung sounds", "lung.rul"),
           (("rll lung sounds",), "Lung sounds", "lung.rll"),
           (("lul lung sounds",), "Lung sounds", "lung.lul"),
           (("lll lung sounds",), "Lung sounds", "lung.lll"),
           (("cough type",), None, None), (("cough effort",), None, None),
           (("sputum*",), None, None)),
        _p("gi", "GI",
           (("abdominal assessment",), "Abdomen", None),
           (("bowel sounds",), None, None), (("flatus",), None, None),
           (("stool color",), None, None), (("stool consistency",), None, None),
           (("gi #1 tube type",), "Tube", None),
           (("gi #1 intub site",), "Tube site", None),
           (("gi #1 tube status",), "Tube status", None),
           (("gi #1 tube place check",), "Placement", None),
           (("gi #1 tube place method",), "Placement by", None),
           (("gi #1 tube drainage",), "Tube drainage", None),
           (("gi #1*", "gi #2*"), None, None), (("gi guaiac*",), "Guaiac", None),
           (("oral cavity",), None, None), (("nares r",), None, None), (("nares l",), None, None)),
        _p("gu", "Urine",
           (("urine color",), "Colour", None), (("urine appearance",), "Appearance", None)),
        _p("sites", "Drains / sites",
           (("chest tube site*",), None, None), (("ct #1*",), None, None),
           (("ct #2*",), None, None), (("angio site*",), None, None),
           (("graft/flap*",), None, None), (("pa line*",), None, None)),
    ),
    "output": (
        _p("out", "",
           (("out foley",), None, None), (("out void",), None, None),
           (("out condom cath",), None, None), (("out chest tube*",), None, None),
           (("*pleural*",), None, None)),
    ),
    "other": (
        _p("admin", "",
           (("code status",), None, None), (("health care proxy",), None, None),
           (("is the spokesperson the health care proxy",), None, None),
           (("service",), None, None), (("weight",), None, None), (("height",), None, None),
           (("diet type",), None, None), (("special diet",), None, None),
           (("urine source",), None, None), (("gu catheter size",), None, None)),
    ),
    "lab": (
        # The sample's conditions (PEEP, FiO2, temperature...) are part of the
        # blood-gas report, not results of their own: they print after the
        # results as "sample: PEEP 5 ...", never as a lab line of their own.
        _p("gas", "Blood gas",
           (("specimen type*",), None, "lead"),
           (("ph (blood)",), "pH", None), (("pco2 (blood)",), "pCO2", None),
           (("po2 (blood)",), "pO2", None), (("base excess (blood)",), "BE", None),
           (("calculated total co2 (blood)",), "tCO2", None),
           (("oxygen saturation (blood)",), "SaO2", None),
           (("lactate (blood)",), "Lactate", None),
           (("free calcium (blood)",), "iCa", None),
           (("potassium, whole blood (blood)",), "K (WB)", None),
           (("sodium, whole blood (blood)",), "Na (WB)", None),
           (("chloride, whole blood (blood)",), "Cl (WB)", None),
           (("hematocrit, calculated (blood)",), "Hct (calc)", None),
           (("alveolar-arterial gradient (blood)",), "A-a", None),
           (("oxygen (blood)",), "FiO2", "aside"), (("peep (blood)",), "PEEP", "aside"),
           (("o2 flow (blood)",), "O2 flow", "aside"), (("tidal volume (blood)",), "Vt", "aside"),
           (("ventilator (blood)",), "vent", "aside"), (("intubated (blood)",), None, "aside"),
           (("required o2 (blood)",), "required O2", "aside"),
           (("temperature (blood)",), "temp", "aside")),
        _p("chem", "Chemistry",
           (("sodium (blood)",), "Na", None), (("potassium (blood)",), "K", None),
           (("chloride (blood)",), "Cl", None), (("bicarbonate (blood)",), "HCO3", None),
           (("anion gap (blood)",), "AG", None), (("urea nitrogen (blood)",), "BUN", None),
           (("creatinine (blood)",), "Creat", None),
           (("estimated gfr*",), "eGFR", None),
           (("glucose (blood)",), "Glucose", None),
           (("calcium, total (blood)",), "Ca", None), (("magnesium (blood)",), "Mg", None),
           (("phosphate (blood)",), "Phos", None)),
        _p("cbc", "Blood count",
           (("hemoglobin (blood)",), "Hb", None), (("hematocrit (blood)",), "Hct", None),
           (("white blood cells (blood)",), "WBC", None),
           (("platelet count (blood)",), "Plt", None),
           (("red blood cells (blood)",), "RBC", None), (("mcv (blood)",), "MCV", None),
           (("mch (blood)",), "MCH", None), (("mchc (blood)",), "MCHC", None),
           (("rdw (blood)",), "RDW", None),
           (("neutrophils (blood)",), None, None), (("bands (blood)",), None, None),
           (("lymphocytes (blood)",), None, None), (("monocytes (blood)",), None, None),
           (("eosinophils (blood)",), None, None), (("basophils (blood)",), None, None),
           (("atypical lymphocytes (blood)",), None, None),
           (("metamyelocytes (blood)",), None, None), (("myelocytes (blood)",), None, None),
           (("reticulocyte*",), None, None)),
        _p("coag", "Coagulation",
           (("inr(pt) (blood)",), "INR", None), (("pt (blood)",), "PT", None),
           (("ptt (blood)",), "PTT", None), (("fibrinogen*",), "Fibrinogen", None),
           (("fibrin degradation*",), "FDP", None), (("thrombin (blood)",), None, None)),
        _p("liver", "Liver / pancreas",
           (("alanine aminotransferase*",), "ALT", None),
           (("asparate aminotransferase*", "aspartate aminotransferase*"), "AST", None),
           (("alkaline phosphatase (blood)",), "AP", None),
           (("bilirubin, total (blood)",), "Bili", None),
           (("bilirubin, direct (blood)",), "Bili direct", None),
           (("bilirubin, indirect (blood)",), "Bili indirect", None),
           (("albumin (blood)",), "Albumin", None), (("lipase (blood)",), None, None),
           (("amylase (blood)",), None, None), (("lactate dehydrogenase*",), "LDH", None)),
        _p("cardiac", "Cardiac",
           (("troponin t (blood)",), "TnT", None),
           (("creatine kinase (ck) (blood)",), "CK", None),
           (("creatine kinase, mb*",), "CK-MB", None),
           (("ck-mb index (blood)",), "CK-MB index", None),
           (("ntprobnp (blood)",), "NT-proBNP", None)),
        _p("urine", "Urine", (("*(urine)", "*(urine)*"), None, None)),
    ),
}
#: Where an unlisted name goes: an existing panel, or a trailing one of its own.
CATCH_ALL = {"vital": "vitals", "output": "out", "other": "admin",
             "airway": ("more", "Other"), "neuro": ("more", "Other"),
             "exam": ("more", "Other"), "lab": ("more", "Other labs")}


def _match(pattern: str, name: str) -> bool:
    if pattern.startswith("*") and pattern.endswith("*") and len(pattern) > 2:
        return pattern[1:-1] in name
    if pattern.startswith("*"):
        return name.endswith(pattern[1:])
    if pattern.endswith("*"):
        return name.startswith(pattern[:-1])
    return name == pattern


def panels(group: str) -> list[dict]:
    """The panels of a group in reading order: key, label, muted."""
    out = [{"key": k, "label": label, "muted": muted}
           for k, label, muted, _ in LAYOUT.get(group, ())]
    rest = CATCH_ALL.get(group)
    if isinstance(rest, tuple):
        out.append({"key": rest[0], "label": rest[1], "muted": False})
    if not out:
        out.append({"key": "", "label": "", "muted": False})
    return out


def layout_for(group: str, name: str) -> dict:
    """Panel, rank within it, short label and combo for one record.

    Compact keys, because this rides on every record: ``p`` panel key, ``pr``
    panel rank, ``r`` rank in the panel (999 = unlisted, sort by name), and
    ``s``/``c`` only when set.
    """
    low = (name or "").casefold()
    for pr, (key, _label, _muted, entries) in enumerate(LAYOUT.get(group, ())):
        # Exact names first: "pain level" must not be taken by a later prefix.
        for r, (names, short, combo) in enumerate(entries):
            if any(_match(n, low) for n in names):
                out = {"p": key, "pr": pr, "r": r}
                if short:
                    out["s"] = short
                if combo:
                    out["c"] = combo
                return out
    table = panels(group)
    rest = CATCH_ALL.get(group)
    key = rest[0] if isinstance(rest, tuple) else (rest or table[-1]["key"])
    return {"p": key, "pr": next(i for i, t in enumerate(table) if t["key"] == key),
            "r": 999}


#: Candidate problems, offered as suggestions under the free-text field.
#: Grouped by the four assessment domains of RealICU section 1A plus the two
#: the paper's own examples reach for (infection, bleeding), because a problem
#: list restricted to four domains would refuse septic shock a name.
PROBLEM_SUGGESTIONS = {
    "Respiratory": (
        "acute hypoxaemic respiratory failure",
        "acute hypercapnic respiratory failure",
        "ARDS",
        "pulmonary oedema",
        "pneumonia",
        "atelectasis",
        "pleural effusion",
        "failure to wean from ventilation",
        "upper airway compromise",
        "pulmonary embolism",
    ),
    "Haemodynamic": (
        "septic shock",
        "cardiogenic shock",
        "hypovolaemic shock",
        "haemorrhagic shock",
        "vasoplegia",
        "undifferentiated hypotension",
        "new atrial fibrillation",
        "ventricular arrhythmia",
        "myocardial ischaemia",
        "cardiac arrest",
        "right ventricular failure",
        "cardiac tamponade",
    ),
    "Renal and metabolic": (
        "acute kidney injury",
        "oliguria",
        "metabolic acidosis",
        "lactic acidosis",
        "hyperkalaemia",
        "hyponatraemia",
        "hyperglycaemia",
        "fluid overload",
        "hepatic dysfunction",
        "electrolyte derangement requiring replacement",
    ),
    "Neurological": (
        "reduced consciousness",
        "delirium",
        "agitation",
        "seizure",
        "new focal deficit",
        "raised intracranial pressure",
        "inadequate analgesia",
        "over-sedation",
    ),
    "Infection": (
        "sepsis",
        "suspected infection under investigation",
        "ventilator-associated pneumonia",
        "catheter-related bloodstream infection",
        "intra-abdominal infection",
        "urinary tract infection",
        "fever of unknown source",
    ),
    "Bleeding and haematological": (
        "active bleeding",
        "acute blood loss anaemia",
        "coagulopathy",
        "thrombocytopenia",
        "transfusion requirement",
        "venous thromboembolism",
    ),
    "Other": (
        "surgical complication",
        "pressure injury risk",
        "malnutrition",
        "end-of-life care decision pending",
    ),
}
