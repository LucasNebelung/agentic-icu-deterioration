"""
The tools offered to the agent: eight reading tools, ``Plan``, ``Finish``, and in arm B ``DeteriorationModel``.

One action space serves the agent and the physician console: the console builds its palette by introspecting these
models, so a tool added here appears there on the next restart and the two cannot drift.

The tools read, they do not request: each returns everything its source holds at the window's end (the time
boundary already withholds the rest), with earlier values included, so there is no analyte, site or study to name
first and an empty answer means that nothing was recorded. The agent states no reason with a call, as the
physician does not either.

The docstrings and field descriptions are what the agent reads (``pydantic_function_tool``) and what the console
shows. Since status-v20 (2026-12-03) they say what a tool returns and how to read
it, and nothing else: no development history, no notes for programmers, no hint which arm a tool belongs to.
``Vitals`` has no settings: its view is fixed, as the Oracle's is. Notes for programmers belong in comments.

Twelve reading tools became eight on 2026-12-08, so that what an agent sees depends less on which tools it
happens to pick (MedGemma 2 read a median of 7 of the 12 in the validation runs of 2026-12-07, roughly in list order):
``RespiratorySupport`` went into ``Vitals``, ``UrineChemistry`` and ``Microbiology`` into ``Labs``, and
``NursingAssessment`` and ``Notes`` became ``NursingAssessmentAndNotes``: the notes newest first, at the top of its
answer, then the nurses' examination, and no word filter
``contains`` (Qwen4 had used it in 105 of 112 Notes calls, so it mostly read only the notes that
matched its words). The text of each part is unchanged; only the grouping is new, so the Oracle is untouched.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------


class Background(BaseModel):
    """Read who the patient is and how they came to the ICU: demographics, the route into hospital, the
    referral, the time in hospital before the ICU, the hospital service and this admission's medication orders by
    drug class, then the admission history as the nurses charted it (past conditions, smoking and alcohol,
    living situation). The narrative history is in `NursingAssessmentAndNotes`; what runs now is in `CurrentTherapy`.
    """


# --------------------------------------------------------------------------
# Reading the chart
# --------------------------------------------------------------------------


class Vitals(BaseModel):
    """Read the vital signs and the respiratory support: the charted values, the bedside monitor, then the
    ventilation or oxygen.

    The charted values (heart rate, arterial and non-invasive blood pressure, respiratory rate, oxygen
    saturation, temperature, Glasgow Coma Scale) come as the latest value with median, range and count,
    then as a table with one point per 15 minutes. The monitor part has one line per half hour of the stay
    so far (heart rate, blood pressure, CVP, SpO2, respiratory rate: median, range and the minutes outside
    the normal limits), each followed by an ECG line (last charted rhythm, irregular rhythm, ectopic beats,
    largest ST deviation), then every minute of the last two and a half hours. If there is no monitor record,
    the output says so: a gap in the recording, not a normal trace.

    Then the respiratory support at this moment and its course: invasive ventilation (since when, through which
    airway) or non-invasive ventilation if an episode is running, otherwise the oxygen device with its flow and FiO2,
    then every ventilation episode, intubation, extubation, tracheostomy and change in the level of support so far,
    each with its time. The settings shown are those of the running episode, or the last ones of an episode that has
    ended, marked as not current; where the record leaves the airway unclear, it says what is charted. Below, every
    ventilator and oxygen value charted in this stay so far as a table, then every other respiratory entry (ventilator
    mode, inspiratory time, cuff pressure, inhaled drugs, weaning screens) and the ventilator set-points, alarm limits
    and equipment, each when it was first charted and whenever it changed.
    """


class NursingAssessmentAndNotes(BaseModel):
    """Read every free-text note, newest first, then the bedside examination charted by the nurses.

    The notes: every free-text note available by now, in full and newest first: this stay's physician and nursing
    notes, ECG and respiratory notes and consults, then the discharge summaries of up to two earlier hospital
    admissions. Imaging and echo reports are in `Imaging`. The discharge summary of this admission is never shown.

    The examination: consciousness and orientation, pupils, pulses and capillary refill, skin, breath sounds, cough
    and secretions, bowel sounds, lines and their sites, pain, sedation and delirium scores, restraint, and every
    other nursing entry: motor function and reflexes, tubes and drains, weight and height, code status, monitor
    settings and alarm limits. The latest assessment in full, then every earlier finding when it was first charted
    and whenever it changed.
    """


class FluidBalance(BaseModel):
    """Read urine output and the recorded intake and output totals, then every output entry with its time
    (urine, drains, stool, blood loss).
    """


class Procedures(BaseModel):
    """List lines, tubes and bedside procedures, each with whether it is still in place or when it was
    removed.
    """


class CurrentTherapy(BaseModel):
    """List what is running now, everything given before in this stay, and every medication order so far.

    Infusions show their start, rate and how the rate changed; a running infusion has no end. Orders carry
    a date but no time and appear once their day is over.
    """


class Labs(BaseModel):
    """Read every laboratory result reported by now: blood, then urine, then microbiology.

    Each blood analyte with its latest value and every result before it, each with its draw time. A result
    appears once the laboratory reported it and is timed by when the sample was drawn. An analyte that is not
    listed had no result by now; that is not a normal value. Then the urine chemistry and microscopy.

    Then every specimen sent for microbiology during this admission, as far as the laboratory had reported it
    by now: pending, a positive blood culture before its organism is known, with the organism, then with its
    sensitivities. "No growth" appears only with the final report. The time is when the specimen was taken.
    """


class Imaging(BaseModel):
    """Read the radiology and echo reports available by now, newest first. A study whose report was not
    back yet is listed as performed, without a result.
    """


# --------------------------------------------------------------------------
# Control
# --------------------------------------------------------------------------


class Plan(BaseModel):
    """Plan the next steps: which tools to read next, and an interim assessment, from everything so far.
    Reads nothing from the record.
    """

    current_understanding: str = Field(
        ..., description="What the case looks like given everything known so far."
    )


# A placeholder: run_mimic swaps it for the status answer (status_assessment.FinishStatus, offered under the same
# name), and the physician console draws its questions a) and b) instead. MIRA's forecast fields left with the
# forecasting task on 2026-11-25; the docstring is the one the agent reads.
class Finish(BaseModel):
    """Deliver the assessment and close."""


# --------------------------------------------------------------------------
# Decision support (arm B)
# --------------------------------------------------------------------------


class DeteriorationModel(BaseModel):
    """Read the deterioration model's assessment of the half hour that has just ended.

    A LightGBM model trained on other patients' hindsight labels for the same question (improving, stable or
    deteriorating per half hour), using the bedside monitor and its ECG analysis, the charted temperature, oxygen
    and ventilator values and the vasopressor dose, without laboratory results or other medication. It returns its
    probabilities, its call for this half hour and the three before, the signals that moved it most, and how well it
    did on patients it never saw.
    """


#: Tool models offered during a normal run, in the order they are registered.
AGENT_TOOLS = [
    Background,
    NursingAssessmentAndNotes,
    Vitals,
    FluidBalance,
    Procedures,
    CurrentTherapy,
    Labs,
    Imaging,
    Finish,
]

#: ``Plan`` is excluded when the planner itself is being prompted, so that it
#: cannot recommend calling itself (as in MIRA).
PLANNING_TOOLS = list(AGENT_TOOLS)

#: The evaluation's two arms. A: the eight reading tools. B: since status-v22 the agent's arm B has arm A's eight
#: reading tools and the deterioration model's reading with the handoff (run_mimic.model_shown), not a tool.
#: ``tools_for_arm("B")`` - the model as a tool, listed first - is what the physician console offers in arm B (its
#: arm mode is unused since 2026-12-07: physicians check the Oracle only); the agent's runs take arm A's list.
ARMS = ("A", "B")


def tools_for_arm(arm: str) -> list:
    """The tool models of one arm, ``Finish`` last; in arm B ``DeteriorationModel`` comes first."""
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}: use one of {ARMS}")
    if arm == "A":
        return list(AGENT_TOOLS)
    # The physician console's arm B. The agent's arm B, as a tool: last before Finish, MedGemma 2 read it in 30 of 60
    # arm-B validation runs (2026-12-07); first in the list (status-v21, 2026-12-08), in 36 of 60, mostly as one of
    # its last reads, and followed its call in 33 of 36 of those. Since status-v22 the agent's arm B is given the
    # reading with the handoff (run_mimic.model_shown, 2026-12-08).
    return [DeteriorationModel, *AGENT_TOOLS]
