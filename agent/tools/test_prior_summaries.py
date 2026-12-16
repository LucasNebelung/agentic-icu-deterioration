"""Notes on synthetic stays (2026-12-07): earlier-admission discharge summaries, and every note printed whole.

    .venv-wfdb/bin/python tools/test_prior_summaries.py

2026-12-07: the agent may read the discharge summaries of earlier admissions if they belong safely to an
earlier admission, and no note is cut any more. The stay loader selects the summaries as the Oracle does
(mimic_source.MimicStay.prior_summaries); mimic_fetch.fetch_prior_summaries serves one only if its date lies before
the day this admission began and the end of that date before the cutoff. This admission's own summary is never
served. Synthetic rows only, no patient data.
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

ADMIT = pd.Timestamp("2100-01-10 08:00:00")       # this hospital admission
INTIME = pd.Timestamp("2100-01-10 14:00:00")      # this ICU admission, t = 0
FAILURES: list[str] = []
COLUMNS = ["row_id", "subject_id", "hadm_id", "chartdate", "charttime", "storetime", "category", "description",
           "cgid", "iserror", "text"]


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def note(row_id, category, text, hours=None, date=None, description="Report", stored_after_min=10):
    charted = INTIME + pd.Timedelta(minutes=round(hours * 60)) if hours is not None else None
    return {"row_id": row_id, "subject_id": 1, "hadm_id": 10, "category": category, "description": description,
            "chartdate": (charted.normalize() if charted is not None else pd.Timestamp(date)),
            "charttime": charted,
            "storetime": charted + pd.Timedelta(minutes=stored_after_min) if charted is not None else None,
            "cgid": None, "iserror": None, "text": text}


def summary(row_id, dated, discharged, admitted, text, description="Report", hadm_id=5):
    return {**note(row_id, "Discharge summary", text, date=dated, description=description), "hadm_id": hadm_id,
            "prior_admittime": pd.Timestamp(admitted), "prior_dischtime": pd.Timestamp(discharged),
            "current_admittime": ADMIT}


def stay_with(notes, prior):
    frame = pd.DataFrame(notes, columns=COLUMNS)
    extra = ["prior_admittime", "prior_dischtime", "current_admittime"]
    return SimpleNamespace(note=frame, prior_summaries=pd.DataFrame(prior, columns=COLUMNS + extra),
                           intime=INTIME, absent_tables=(), empty_tables=())


def notes_at(stay, t_hours, contains=None):
    clock = tasked_clock(1, INTIME, int(round(t_hours * 60)), mode="realistic", grace=0)
    result = fetch.fetch_free_text(stay, clock, contains, None)
    return result, render.render_notes(result), clock


LONG = "Assessment and Plan: " + " ".join(f"problem {i} stable, continue current management." for i in range(400))
CURRENT = [note(1, "Physician ", "Intensivist Note\nHPI: synthetic.\n" + LONG, hours=2, description="Intensivist Note"),
           note(2, "Nursing", "Nursing Progress Note\nAssessment: synthetic nursing finding.", hours=3,
                description="Nursing Progress Note"),
           note(3, "Discharge summary", "Brief Hospital Course: this-admission-summary-secret.", date="2100-01-10")]
EARLIER = [summary(11, "2099-12-09", "2099-12-09 12:00", "2099-12-01 10:00",
                   "Admission Date: [**2099-12-1**] Discharge Date: [**2099-12-9**]\n"
                   "Brief Hospital Course: earlier-admission pneumonia, treated. " + "x " * 4000),
           summary(12, "2099-12-12", "2099-12-09 12:00", "2099-12-01 10:00",
                   "Addendum: earlier-admission culture result final.", description="Addendum")]

# 1. two earlier summaries (report and addendum), dated before this admission, and this admission's notes
stay = stay_with(CURRENT, EARLIER)
result, text, clock = notes_at(stay, 6)
print("1. earlier summaries next to this admission's notes")
served = [n for n in result["notes"] if n.get("prior_admission")]
expect("both earlier summaries served", [n["text"][:9] for n in served] == ["Addendum:", "Admission"],
       str([n["text"][:9] for n in served]))
expect("they come after this admission's notes (newest first)",
       [bool(n.get("prior_admission")) for n in result["notes"]] == [False, False, True, True])
expect("titled as an earlier admission's, with how long ago it ended",
       "#### Addendum to the discharge summary of an earlier hospital admission - that admission ended 32 days "
       "before this ICU admission" in text
       and "#### Discharge summary of an earlier hospital admission - that admission ended 32 days before this ICU "
           "admission" in text, [ln for ln in text.splitlines() if ln.startswith("####")])
expect("this admission's own summary never served", "this-admission-summary-secret" not in text)
expect("printed whole: the long physician note and the long summary",
       "problem 399 stable" in text and text.count("x x x") > 0 and "truncated" not in text
       and len(render._format_note(EARLIER[0]["text"])) > 6000)
audit = clock.audit()
expect("clock: no violation, no late entry", not audit["violations"] and not audit["late_entry_accesses"])
expect("clock: the summaries recorded as context, dated before this admission",
       [a["offset_minutes"] < -24 * 60 for a in audit["accesses"]
        if a["item"] == "Discharge summary (earlier admission)" and a["kind"] == "context"] == [True, True])

# 2. contains: the earlier summary matches, this admission's notes do not
result, text, _ = notes_at(stay, 6, contains="pneumonia")
print("2. contains")
expect("a word only in the earlier summary returns only it",
       [n.get("prior_admission", False) for n in result["notes"]] == [True], text[:200])
result, text, _ = notes_at(stay, 6, contains="nursing finding")
expect("a word only in this admission's notes returns no earlier summary",
       not any(n.get("prior_admission") for n in result["notes"]))

# 3. not safely before this admission: not served
print("3. not safely an earlier admission's")
same_day = summary(13, "2100-01-10", "2100-01-10 06:00", "2100-01-05 10:00", "Brief Hospital Course: same-day.")
later_discharge = summary(14, "2100-01-09", "2100-01-11 06:00", "2100-01-05 10:00", "Brief Hospital Course: overlap.")
began_later = summary(15, "2100-01-09", "2100-01-10 07:00", "2100-01-10 09:00", "Brief Hospital Course: odd.")
for name, row in (("dated on the day this admission began", same_day),
                  ("its admission discharged after this ICU admission", later_discharge),
                  ("its admission began after this one", began_later)):
    result, text, _ = notes_at(stay_with(CURRENT, [row]), 30)
    expect(name, not any(n.get("prior_admission") for n in result["notes"]), text[-200:])
expect("this admission's own summary, its day long over, still never served",
       "this-admission-summary-secret" not in text and "Discharge summary" not in text)

# 4. a stay with no note of its own yet still shows the earlier summaries
result, text, _ = notes_at(stay_with([], EARLIER), 0.5)
print("4. no note of this admission yet")
expect("earlier summaries shown", sum(bool(n.get("prior_admission")) for n in result["notes"]) == 2
       and "No notes in the record" not in text)
result, text, _ = notes_at(stay_with([], []), 0.5)
expect("no note at all: the usual sentence", "No notes in the record for this patient up to this moment." in text)

# 5. imaging reports are printed whole too
print("5. imaging")
long_report = "FINAL REPORT\nFINDINGS: " + " ".join(f"finding {i} unremarkable." for i in range(900))
img = render.render_imaging({"available": True, "reports": [{"category": "Radiology", "description": "CHEST (PA & LAT)",
                                                             "when": "1 h after ICU admission", "text": long_report}],
                             "pending": [], "performed": []})
expect("a report over 6,000 characters printed whole", "finding 899 unremarkable" in img and "truncated" not in img)

print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILED: ' + ', '.join(FAILURES)}")
sys.exit(1 if FAILURES else 0)
