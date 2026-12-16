"""RespiratorySupport on synthetic stays (2026-12-07): the status, the course and the time lock.

    .venv-wfdb/bin/python tools/test_respiratory_support.py

2026-12-07: whether it is intubation, NIV or something else matters most, and so does the course (spontaneous
-> NIV -> intubation). The status comes from the ventilation episodes first (an invasive episode running = invasive
ventilation, never a ventilator value or a device alone), then the airway events, then the latest O2 delivery device
that still stands. An episode still running shows no end and no duration; nothing charted or stored after the cutoff
shows. Synthetic rows only, no patient data.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

PORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PORT / "src"))
import mimic_fetch as fetch  # noqa: E402
import mimic_render as render  # noqa: E402
from mimic_clock import tasked_clock  # noqa: E402

INTIME = pd.Timestamp("2100-01-01 00:00:00")
FAILURES: list[str] = []


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def at(hours: float) -> pd.Timestamp:
    return INTIME + pd.Timedelta(minutes=round(hours * 60))


def chart(itemid: int, hours: float, value, stored_after_min: float = 5) -> dict:
    number = pd.to_numeric(value, errors="coerce")
    return {"itemid": itemid, "charttime": at(hours), "storetime": at(hours) + pd.Timedelta(minutes=stored_after_min),
            "value": str(value), "valuenum": number, "valueuom": None, "error": 0}


def proc(itemid: int, start_h: float, end_h: float = None, stored: float = None) -> dict:
    start = at(start_h)
    end = at(end_h) if end_h is not None else start + pd.Timedelta(minutes=1)
    return {"itemid": itemid, "starttime": start, "endtime": end,
            "storetime": at(stored) if stored is not None else end + pd.Timedelta(minutes=1),
            "statusdescription": "FinishedRunning", "cancelreason": 0}


def run(t_hours: float, charts=(), procedures=(), dbsource="metavision"):
    stay = SimpleNamespace(chart=pd.DataFrame(list(charts), columns=["itemid", "charttime", "storetime", "value",
                                                                     "valuenum", "valueuom", "error"]),
                           procedure_mv=pd.DataFrame(list(procedures), columns=[
                               "itemid", "starttime", "endtime", "storetime", "statusdescription", "cancelreason"]),
                           dbsource=dbsource, intime=INTIME)
    clock = tasked_clock(1, INTIME, int(round(t_hours * 60)), mode="realistic", grace=0)
    support = fetch.fetch_respiratory_support(stay, clock)
    return support, render.render_respiratory_support(support, source_system=dbsource), clock


DEVICE, FLOW, FIO2, PEEP, MODE, ETT_LOC = 226732, 223834, 223835, 220339, 223849, 223838
INV, NIV, INTUB, EXTUB, SELF_EXTUB, PERC_TRACH = 225792, 225794, 224385, 227194, 225468, 225448

# 1. spontaneous -> high flow -> NIV -> intubation, invasive ventilation running at t
escalation = [chart(DEVICE, 1, "Nasal cannula"), chart(FLOW, 1, 3), chart(DEVICE, 5, "High flow nasal cannula"),
              chart(FLOW, 5, 40), chart(FIO2, 5, 60), chart(DEVICE, 8 + 5 / 60, "Bipap mask"), chart(PEEP, 8 + 10 / 60, 8),
              chart(DEVICE, 11, "Endotracheal tube"), chart(PEEP, 11, 10), chart(MODE, 11, "CMV/ASSIST/AutoFlow"),
              chart(FIO2, 11, 50)]
escalation_proc = [proc(NIV, 8, 10.5), proc(INTUB, 10 + 40 / 60), proc(INV, 10.75, 60)]
s, text, _ = run(20, escalation, escalation_proc)
print("1. escalation, invasive ventilation running")
expect("status invasive ventilation", s["status"] == "invasive ventilation", s["status"])
expect("since its start, time so far, airway from the device",
       "**Invasive ventilation** since 10:45 (9 h 15 min so far), via an endotracheal tube (Endotracheal tube charted "
       "at 11:00)." in text, text.splitlines()[2])
expect("settings of this episode only (PEEP 10, not the NIV's 8)", "  - PEEP: 10 cmH2O (11:00)" in text
       and "PEEP: 8" not in text)
for line in ("- 1:00  conventional oxygen (Nasal cannula)", "- 5:00  high-flow nasal cannula",
             "- 8:00  non-invasive ventilation started (Bipap mask)",
             "- 10:30  non-invasive ventilation ended, after 2 h 30 min", "- 10:40  intubated",
             "- 10:45  invasive ventilation started"):
    expect(f"course: {line.strip('- ')}", line in text.splitlines())
expect("a running episode shows no end", "60:00" not in text
       and not __import__("re").search(r"(?<!non-)invasive ventilation ended", text))
expect("devices inside an episode are not course lines", "Bipap mask)" not in text.split("8:00")[0]
       and "Endotracheal tube)" not in text)

# 2. the same patient after extubation, on a face tent
s, text, _ = run(62, escalation + [chart(DEVICE, 60.5, "Face tent"), chart(FIO2, 61, 40)],
                 escalation_proc + [proc(EXTUB, 60)])
print("2. extubated, conventional oxygen")
expect("status spontaneous, conventional oxygen", (s["status"], s["level"]) == ("spontaneous breathing",
                                                                                   "conventional oxygen"))
expect("headline with device, FiO2 since the level began and age",
       "**Not intubated, breathing spontaneously with conventional oxygen**: Face tent, FiO2 40 % (61:00); device "
       "charted at 60:30, 1 h 30 min ago." in text, text.splitlines()[2])
expect("ventilator settings are the ended episode's, not current",
       "- Last ventilator settings, during the invasive ventilation that ended at 60:00 (not current):" in text)
expect("course: end and extubation in one minute", "- 60:00  invasive ventilation ended, after 49 h 15 min; extubated"
       in text.splitlines())
expect("course: the device after the episode", "- 60:30  conventional oxygen (Face tent)" in text.splitlines())

# 3. re-intubation
s, text, _ = run(72, escalation + [chart(DEVICE, 60.5, "Face tent")],
                 escalation_proc + [proc(EXTUB, 60), proc(INTUB, 70), proc(INV, 70 + 5 / 60, 90)])
print("3. re-intubation")
expect("status invasive ventilation again", s["status"] == "invasive ventilation")
expect("airway from the intubation", "via an endotracheal tube (intubated at 70:00)." in text)
expect("course: re-intubated with the time since the extubation",
       "- 70:00  re-intubated, 10 h after the extubation at 60:00" in text.splitlines())

# 4. tracheostomy, off the ventilator
s, text, _ = run(205, [chart(DEVICE, 1, "Endotracheal tube"), chart(DEVICE, 201, "Trach mask "),
                       chart(DEVICE, 201, "Aerosol-cool"), chart(FIO2, 201, 35)],
                 [proc(INV, 0, 200), proc(PERC_TRACH, 120)])
print("4. tracheostomy breathing on its own")
expect("status spontaneous through a tracheostomy", (s["status"], s["level"]) == ("spontaneous breathing",
                                                                                   "tracheostomy"))
expect("'Trach mask' is not invasive ventilation", "Invasive ventilation**" not in text)
expect("headline names the tracheostomy and the device",
       "**Tracheostomy, breathing spontaneously**, no ventilation episode running (tracheostomy (percutaneous) at "
       "120:00): Trach mask; Aerosol-cool, FiO2 35 % (201:00)" in text, text.splitlines()[2])
expect("course: tracheostomy event and the level after the episode",
       "- 120:00  tracheostomy (percutaneous)" in text.splitlines()
       and "- 201:00  tracheostomy, no ventilation episode running (Trach mask; Aerosol-cool)" in text.splitlines())

# 5. an intubation with no episode
s, text, _ = run(5, [chart(DEVICE, 2 + 10 / 60, "Endotracheal tube")], [proc(INTUB, 2)])
print("5. intubation, no ventilation episode")
expect("status airway unclear (intubation)", (s["status"], s["reason"]) == ("airway unclear", "intubation"))
expect("says so", "**Airway unclear**: intubated at 2:00, 3 h ago, and no extubation is charted since, but no "
       "ventilation episode is running." in text)

# 6. the episode ended without an extubation, a tube charted after it
s, text, _ = run(12, [chart(DEVICE, 10.5, "Endotracheal tube")], [proc(INV, 0, 10)])
print("6. tube charted after the episode ended")
expect("status airway unclear (tube)", (s["status"], s["reason"]) == ("airway unclear", "tube"))
expect("names the ended episode", "(the last invasive ventilation ended at 10:00)" in text)

# 7. an NIV mask with no NIV episode
s, text, _ = run(4, [chart(DEVICE, 3, "Bipap mask"), chart(PEEP, 3, 5), chart(FIO2, 3, 40)])
print("7. NIV mask without an episode")
expect("status NIV mask without episode", s["status"] == "NIV mask without episode")
expect("its settings are charted outside an episode",
       "- Ventilator settings charted outside any ventilation episode (latest of each):" in text
       and "  - PEEP: 5 cmH2O (3:00)" in text)

# 8. room air; 9. nothing; 10. CareVue
s, text, _ = run(2, [chart(DEVICE, 1, "None")])
print("8-10. room air, nothing, CareVue")
expect("room air", "**Not intubated, breathing spontaneously on room air**" in text)
s, text, _ = run(1)
expect("nothing charted", s["status"] == "not documented" and "Nothing charted up to this moment" in text)
s, text, _ = run(2, [chart(467, 1, "Ventilator"), chart(506, 1, 5)], dbsource="carevue")
expect("CareVue ventilator: kind not recorded", (s["status"], s["reason"]) == ("ventilator, kind not recorded",
                                                                                 "device"))
expect("CareVue settings say the era records no kind", "invasive or non-invasive is not recorded in this era" in text)

# 11. time lock: nothing charted or stored after t, no end of a running episode
s, text, clock = run(10, [chart(DEVICE, 1, "Endotracheal tube"), chart(DEVICE, 9 + 55 / 60, "Nasal cannula", 25),
                          chart(PEEP, 9.5, 12, 45)],
                     [proc(INV, 1, 30), proc(EXTUB, 30, stored=30.1), proc(PERC_TRACH, 9 + 50 / 60, stored=10.5)])
print("11. time lock")
expect("invasive ventilation running", s["status"] == "invasive ventilation")
times = [int(h) * 60 + int(m) for h, m in __import__("re").findall(r"\b(\d+):(\d\d)\b", text)]
expect("no time after t printed", max(times) <= 600, str(max(times)))
expect("a device stored after t is not read", "Nasal cannula" not in text)
expect("a setting stored after t is not read", "PEEP: 12" not in text)
expect("an event stored after t is not read", "tracheostomy" not in text)
audit = clock.audit()
expect("clock audit: no violation, no late entry", not audit["violations"] and not audit["late_entry_accesses"])

# 12. a tube ruled out by a later device, no extubation charted
s, text, _ = run(10, [chart(DEVICE, 9, "Nasal cannula")], [proc(INTUB, 2), proc(INV, 2, 8)])
print("12. no extubation charted, a nasal cannula after the episode")
expect("status spontaneous", (s["status"], s["level"]) == ("spontaneous breathing", "conventional oxygen"))
expect("the missing extubation is said", "No extubation is charted after the intubation at 2:00" in text)

# 13. a nasal cannula charted a minute before the episode's end, no extubation charted; or long before it
s, text, _ = run(16, [chart(DEVICE, 2, "Endotracheal tube"), chart(DEVICE, 8 + 59 / 60, "Nasal cannula")],
                 [proc(INV, 1, 9)])
print("13. a device charted just before the episode ended")
expect("it is what the patient was extubated to", (s["status"], s["level"]) == ("spontaneous breathing",
                                                                                 "conventional oxygen"))
s, text, _ = run(16, [chart(DEVICE, 0.5, "Nasal cannula")], [proc(INV, 1, 9)])
expect("one charted before the episode no longer stands", (s["status"], s["reason"]) == ("airway unclear",
                                                                                          "episode ended"))

# 14. invasive ventilation again with no intubation charted: named once, after the extubation it follows
s, text, _ = run(45, [], [proc(INV, 0, 10), proc(EXTUB, 10), proc(INV, 20, 30), proc(INV, 40, 60)])
print("14. invasive ventilation again, no intubation charted")
expect("the first restart names the extubation",
       "- 20:00  invasive ventilation started, 10 h after the extubation at 10:00 (no intubation charted)"
       in text.splitlines())
expect("the next one does not reach back past an episode", "- 40:00  invasive ventilation started" in text.splitlines())

print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILED: {FAILURES}")
sys.exit(1 if FAILURES else 0)
