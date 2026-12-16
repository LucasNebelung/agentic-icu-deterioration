"""The fresh review of 2026-12-07 on synthetic stays: what it found misleading in the agent's text, fixed.

    .venv-wfdb/bin/python tools/test_review_fixes.py

A reviewer without the project's history read the agent's tools for pitfalls (2026-12-07). The
fixes checked here:

1. Notes and reports are printed as written. The old pass made every "Words: text" line a section header, merged
   sections of the same name across a note, dropped repeated lines and lines starting "Dr." or "cc:", and cut clock
   times; a nurse's problem-by-problem note came out scrambled.
2. FluidBalance no longer prints "In the last hour: 0 mL" when the hour's urine entry is not charted or stored yet.
3. Vitals writes an intubated patient's coma scale as at the bedside, "11T (E4 VT M6 ...)", not "11 (E4 V1 M6)", and
   the flowsheet's verbal column "1T".
4. NursingAssessment says nothing about an assessment written after this moment.
5. CurrentTherapy counts a running infusion from the start of its run, across rate changes and new bags, and says
   how each earlier row ended ("changed", "finished", "stopped") instead of "stopped" for all.
6-8. The decisions of the same evening: the planner reads the agent's instructions (system prompt), arm B says why
   its call can differ from the probabilities shown, and Background calls this admission's orders what they are.

Synthetic rows only, no patient data.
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


def at(minutes: float) -> pd.Timestamp:
    return INTIME + pd.Timedelta(minutes=minutes)


def clock_at(minutes: int):
    return tasked_clock(1, INTIME, minutes, mode="realistic", grace=0)


CHART_COLUMNS = ["itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "error"]


def chart(itemid: int, minute: float, value, stored_after: float = 5) -> dict:
    return {"itemid": itemid, "charttime": at(minute), "storetime": at(minute + stored_after), "value": str(value),
            "valuenum": pd.to_numeric(str(value).split()[0], errors="coerce"), "valueuom": None, "error": 0}


def stay_with(charts=(), outputs=()):
    return SimpleNamespace(
        chart=pd.DataFrame(list(charts), columns=CHART_COLUMNS),
        output=pd.DataFrame(list(outputs), columns=["itemid", "charttime", "storetime", "value", "valueuom"]),
        input_mv=None, input_cv=None, dictionaries={}, intime=INTIME, dbsource="metavision")


# 1. a nurse's note, problem by problem
NOTE = """Nursing Progress Note
Hypotension (not Shock)
Assessment:
MAP 55-60, HR 110s.
Action:
Levophed started at 14:30 for MAP < 60.
Dr. [**Last Name (STitle) 123**] notified of low UO, 500 cc bolus ordered.
Response:
MAP improved to 65-70.
Plan:
Continue to monitor.
Respiratory failure, acute (not ARDS)
Assessment:
ABG 7.28/55/62 on 50 %.
Action:
Increased PEEP to 10.
Response:
No improvement.
Plan:
Continue to monitor.
[**2100-1-1**] 08:00 AM
CC: hypotension worsened, MAP 50s
______________________________________________________________________
"""
text = render._format_note(NOTE)
print("1. a note as written")
order = ["Hypotension (not Shock)", "MAP 55-60", "Levophed started at 14:30 for MAP < 60.", "Dr. [Last Name (STitle) 123]",
         "MAP improved to 65-70.", "Respiratory failure, acute", "ABG 7.28/55/62", "No improvement."]
positions = [text.find(piece) for piece in order]
expect("every piece present, in the order written", all(p >= 0 for p in positions) and positions == sorted(positions),
       str(positions))
expect("the second problem's Plan kept (a line said twice stays)", text.count("Continue to monitor.") == 2)
expect("no bold section headers, no merged sections", "**" not in text and text.count("Assessment:") == 2)
expect("a date-and-time line and a 'CC:' line kept", "[2100-1-1] 08:00 AM" in text and "CC: hypotension" in text)
expect("de-identification markers flattened, rule line dropped", "[**" not in text and "____" not in text)
report = render._format_note("FINAL REPORT\nINDICATION: fever.\n\n\n\nFINDINGS: no consolidation. Clip # [Clip Number "
                             "(Radiology) 123]\n____________\nIMPRESSION: clear lungs.")
expect("a report: clip number gone, empty lines closed up, the rest as written",
       report == "FINAL REPORT\nINDICATION: fever.\n\nFINDINGS: no consolidation.\nIMPRESSION: clear lungs.", repr(report))

# 2. urine, hourly entries stored 20 minutes after charting; the window ends at 10:00 (600 min)
FOLEY = 226559
hourly = [{"itemid": FOLEY, "charttime": at(m), "storetime": at(m + 20), "value": 60, "valueuom": "mL"}
          for m in range(55, 600, 60)]                      # 0:55, 1:55, ... 9:55
balance = fetch.fetch_fluid_balance(stay_with(outputs=hourly), clock_at(600))
out = render.render_fluid_balance(balance)
print("2. urine in the last hour")
expect("no '0 mL' for an hour whose entry is not stored yet", "In the last hour: 0 mL" not in out, out)
expect("says no entry yet, with the latest entry and its time",
       "- In the last hour: no entry yet. The latest, 60 mL, was charted 8 h 55 min after ICU admission. A missing "
       "hourly entry is not 0 mL." in out, [ln for ln in out.splitlines() if "last hour" in ln])
balance = fetch.fetch_fluid_balance(stay_with(outputs=hourly), clock_at(615))   # 9:55 stored at 10:15
expect("an entry stored in time counts", "- In the last hour: 60 mL" in render.render_fluid_balance(balance))
edge = [{"itemid": FOLEY, "charttime": at(540), "storetime": at(545), "value": 40, "valueuom": "mL"}]
balance = fetch.fetch_fluid_balance(stay_with(outputs=edge), clock_at(600))     # charted exactly 60 min before
expect("an entry exactly at the start of the hour counts", "- In the last hour: 40 mL"
       in render.render_fluid_balance(balance))

# 3. the coma scale of an intubated patient (MetaVision items 220739 / 223900 / 223901)
E, V, M = 220739, 223900, 223901
gcs = [chart(E, 60, "4 Spontaneously"), chart(V, 60, "5 Oriented"), chart(M, 60, "6 Obeys Commands"),
       chart(E, 240, "4 Spontaneously"), chart(V, 240, "1 No Response-ETT"), chart(M, 240, "6 Obeys Commands")]
for row in gcs:                                             # MetaVision stores the text, the score in valuenum
    row["value"] = row["value"].split(" ", 1)[1]
stay = stay_with(charts=gcs)
summary = render.render_vitals(fetch.fetch_vital_sign_results(stay, clock_at(300)))
series = render.render_vital_series(fetch.fetch_vital_series(stay, clock_at(300), 15))
print("3. coma scale with an artificial airway")
expect("11T (E4 VT M6) with what was charted",
       "Glasgow Coma Scale: 11T (E4 VT M6; verbal not testable, charted as 'No Response-ETT')" in summary, summary)
expect("flowsheet: 1T in the verbal column, explained in the header",
       "GCS V 1T = verbal response not testable" in series and any(
           ln.startswith("+4:00") and " 1T " in f" {ln} " for ln in series.splitlines()), series)
expect("before intubation the verbal score as charted", any(ln.startswith("+1:00") and " 5 " in f" {ln} "
                                                            for ln in series.splitlines()))
summary_before = render.render_vitals(fetch.fetch_vital_sign_results(stay, clock_at(120)))
expect("without an airway the usual total", "Glasgow Coma Scale: 15 (E4 V5 M6)" in summary_before, summary_before)

# 4. nothing charted by t, an assessment after it
later = stay_with(charts=[chart(220045, 600, 88)])
assessment = fetch.fetch_nursing_assessment(later, clock_at(300))
text = render.render_nursing_assessment(assessment)
print("4. an assessment written after this moment")
expect("not mentioned", "after this moment" not in text and "exists" not in text, text)

# 5. a norepinephrine run across a rate change, and across a new bag at the same rate
NE = 221906
D_ITEMS = pd.DataFrame([{"itemid": NE, "label": "Norepinephrine", "dbsource": "metavision", "unitname": None,
                         "category": "Medications", "param_type": "Solution"}])
INPUT_COLUMNS = ["itemid", "starttime", "endtime", "storetime", "amount", "amountuom", "rate", "rateuom", "orderid",
                 "linkorderid", "statusdescription", "cancelreason", "originalamount", "patientweight"]


def infusion(start, end, rate, link, status):
    return {"itemid": NE, "starttime": at(start), "endtime": at(end), "storetime": at(start + 5),
            "amount": rate * 80 * (end - start) / 1000, "amountuom": "mg", "rate": rate, "rateuom": "mcg/kg/min",
            "orderid": link * 10 + start, "linkorderid": link, "statusdescription": status, "cancelreason": 0,
            "originalamount": 8, "patientweight": 80}


def therapy(rows, minute):
    stay = stay_with()
    stay.input_mv = pd.DataFrame(rows, columns=INPUT_COLUMNS)
    stay.prescription = pd.DataFrame()
    stay.dictionaries = {"d_items": D_ITEMS}
    return render.render_current_therapy(fetch.fetch_current_therapy(stay, clock_at(minute)))


print("5. an infusion across a rate change and a new bag")
text = therapy([infusion(60, 590, 0.08, 1, "Changed"), infusion(590, 2000, 0.12, 1, "FinishedRunning")], 600)
expect("running since the start of the run, the rate change in the trend",
       "Norepinephrine at 0.12 mcg/kg/min, up from 0.08 mcg/kg/min at 9 h 50 min after ICU admission (running since "
       "1 h after ICU admission, for 9 h)" in text, text)
expect("the earlier rate 'changed', not 'stopped'",
       "(given 1 h after ICU admission, changed 9 h 50 min after ICU admission)" in text and "stopped" not in text)
text = therapy([infusion(60, 300, 0.08, 1, "FinishedRunning"), infusion(300, 2000, 0.08, 2, "FinishedRunning")], 600)
expect("a new bag at the same rate: one run, the new bag as the last change",
       "(running since 1 h after ICU admission, for 9 h, last change 5 h after ICU admission)" in text
       and "finished 5 h after ICU admission" in text, text)
text = therapy([infusion(60, 300, 0.08, 1, "Stopped"), infusion(400, 2000, 0.05, 2, "FinishedRunning")], 600)
expect("restarted after a gap: a new run, the first one 'stopped'",
       "(running since 6 h 40 min after ICU admission, for 3 h 20 min)" in text
       and "stopped 5 h after ICU admission" in text, text)

# 6. The four decisions of 2026-12-07 (presence penalty: tools/test_llm_retry.py)
import mimic_assistants  # noqa: E402
import mimic_vitals_model as vitals_model  # noqa: E402

print("6. the planner reads the agent's instructions")
plan_input = mimic_assistants.format_conversation([
    {"role": "system", "content": "1A: rate each of the four domains - respiratory, cardiovascular, renal, neuro."},
    {"role": "user", "content": "Handover."},
    {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "Labs", "arguments": "{}"}}]},
    {"role": "tool", "name": "Labs", "content": "lactate 3.1"},
    {"role": "system", "content": "Finish now."}])
expect("the system prompt first, as the agent's instructions",
       plan_input.startswith("[the agent's instructions]\n1A: rate each of the four domains"), plan_input[:120])
expect("a later system message where it stands", plan_input.endswith("[instruction to the agent]\nFinish now."))

print("7. arm B says why the call can differ from the probabilities")
model = {**vitals_model.card(), "name": "LightGBM deterioration model"}
reading = vitals_model.render({"p": {"det": 0.30, "stable": 0.52, "imp": 0.18}, "model": model,
                               "call": "deteriorating", "history": [], "signals": []}, 600)
expect("the call rule follows the call", "Its call for this half hour: **deteriorating**. The call is the class it "
       "scores highest before calibration: it was trained with the deteriorating half hours weighted about twice as "
       "high as the others, so it may call deteriorating where the probabilities above make another class more likely."
       in reading, reading)
expect("no rule without a weighted call rule on the card", vitals_model.call_rule_text({"call_rule": "argmax"}) == "")

print("8. Background: this admission's orders, not a past history")
text = render.render_past_history({"service": "MED", "medications": [
    {"drug": "Insulin", "route": "SC", "offset": -600, "when": "10 h before ICU admission"}]})
expect("titled as this admission's orders, not a home list",
       "**Hospital service and medication orders of this admission**" in text
       and "not what the patient took at home" in text and "Past medical history" not in text, text)
expect("the service as the latest", "- Hospital service: MED (the latest by this moment)" in text)
many = [{"drug": f"Drug{i}", "route": "PO", "offset": -60, "when": "1 h before"} for i in range(15)]
text = render.render_past_history({"service": None, "medications": many})
expect("a cut group says how many more", "and 3 more (every order is in CurrentTherapy)" in text,
       [ln for ln in text.splitlines() if "more" in ln])

print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILED: ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
