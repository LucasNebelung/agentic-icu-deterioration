"""
The oracle question, asked prospectively.

``oracle`` produces the reference labels for this thesis: for every
30-minute window of an ICU stay, a direction - ``improving``, ``stable`` or
``deteriorating`` (``insufficient_data`` out of use since prompt v6) - across four organ-system domains
and then synthesised into one. It produces them as a *teacher*, with the whole
stay in view. This module asks the same question of an agent that has the
record only up to the moment it is standing at.

**What the labels mean is not defined here.** Both questions - 1A, the
direction per domain, and 1B, the active problems - are defined once, in
``oracle/src/icu_gold/label_definitions.py``, and imported: section 1A of the
RealICU prompt verbatim, and ICU Gold's own paragraph on reporting the four
domains. The Oracle's prompt is built from that module, the physician console
shows it, and this agent receives it - the same words, from the same file.

Version 1 of this module (2026-09-20) embedded its own copy of 1A and added a
section of guidance the Oracle never saw ("deteriorating is not a synonym for
severely ill ... the derivative, not the level"). Because the Oracle is known
to report severity as direction, that alone could produce a student-Oracle
disagreement, so it was removed (2026-09-22). What remains here describes the
agent's *situation* - which window, that the record stops at its edge, how to
use the tools - and nothing about what a label means.

One sentence is new relative to the Oracle and has to be: 1A says "relative to
the provided context", and for the Oracle that context includes the future.
The agent is told that for it, the context ends at the window edge. That
sentence is the blinding.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, create_model

#: Bumped whenever anything the agent is told changes. Recorded in every run.
#: v6 (2026-09-24): the agent starts from the facts the physician is shown at the top
#: of every case - age and sex, ICU, the discharge letter's Chief Complaint, the
#: admission diagnosis, time in hospital before the ICU - in its handover, and
#: Background carries the Chief Complaint too. The question is unchanged. Bumped so
#: runs made before it count as stale (run_status_batch archives and reruns them).
#: v7 (2026-09-24): the Notes tool returns each note once - its latest save the boundary
#: admits - newest first. Before, every save of a note took a slot of the 5-note limit
#: and the oldest notes came first (6 of 9 study runs that read notes got duplicates).
#: v8 (2026-09-24): Notes and Imaging return every note and report up to the edge, not the
#: latest 5 and 6 - the physician's chart shows them all. At the 26 draft-study half hours
#: the limits had hidden up to 9 notes and 6 reports. Arm B (the ML vitals model) is recorded
#: separately, in metadata.arm; arm A is unchanged apart from the two tools.
#: v9 (2026-09-29): times as hours:minutes after ICU admission, never as a count of
#: minutes (+630 is hard to read). The window is named as 10:30-11:00 and the agent is
#: told to write every time that way. Also: ANSWER_SET no longer claims the hindsight annotator
#: goes without insufficient_data (it may, since Oracle prompt v7), and the handover no longer
#: offers "not judgeable from this record", which contradicted the three-answer rule.
#: v10 (2026-10-01): 1C time-critical intervention (yes/no) and 1D up to three
#: recommended actions, the same definitions the Oracle reads (label_definitions; only the
#: hindsight rule differs), answered in StatusVerdict.time_critical / recommended_actions.
#: v11 (2026-10-06): the record's clock sentence says the reading time (MIRA's
#: "relative to this moment - the instant of ICU admission" is false once the agent takes
#: over later), and the answer is short (after an external review).
#: v12 (2026-10-14, a review, leakage): results appear when they came back, not
#: when the sample was taken - labs, cultures (staged) and radiology reports after their
#: MIMIC-IV turnaround (``mimic_availability``); orders once their dated day is over;
#: infusions, lines and ventilation from their start, their end only once reached; and
#: CurrentTherapy lists what runs now and what stopped in the last 6 hours instead of every
#: row since admission as "running". See the planning note PLAN_AVAILABILITY.md.
#: v13 (2026-10-15): lab results on the record's clock - LABEVENTS ran 60 min early for most of
#: the year (``mimic_availability.lab_clock_shift``), so in summer every lab moved an hour later.
#: v14 (2026-10-16): a lab result MetaVision copied into the ICU chart appears at its real result
#: time (the copy's storetime, ``mimic_availability.lab_result_times``), the median only for the rest.
#: v15 (2026-10-30, after the canary test): a running infusion shows its rate in the unit it
#: is dosed by, how the rate got there (up/down from, max in 6 h), how long it has run and - a fluid
#: only - its volume so far; CurrentTherapy opens with the vasopressor load in norepinephrine
#: equivalents (Kotani 2023); lines say how long they have been in. Same view as the console.
#: v16 (2026-11-19): 1C and 1D are gone. The frozen Oracle (prompt v7, protocol oracle_freeze_v1)
#: answers 1A and 1B only, so the agent is asked exactly that. Prompt,
#: Plan instruction and Finish schema lose the time-critical question and the recommended actions; the
#: rest is v15 word for word.
#: v17 (2026-11-27): arm B's model tool is called ``DeteriorationModel`` instead of ``VitalsModel``,
#: because it reads labs and medication too, not only vital signs. Arm A and every other word are v16.
#: v18 (2026-11-27, information parity with the Oracle): `Vitals` shows the monitor as half-hour lines with an
#: ECG line and the last hour minute by minute (icu_gold.monitor_view, the same words the Oracle reads) instead of
#: 5-minute bins and the on-request ECG table; its only monitor setting is hours_back. The handover gives the ICU
#: admission clock time; every source reaches back 48 h before the unit door (was 24 h), as the Oracle's labs do.
#: v19 (2026-12-02, prompt review): the empty-result paragraph keeps only "nothing charted by this moment"
#: (the CareVue and no-notes reasons cannot occur in this MetaVision cohort with notes); Style no longer mentions
#: speaking to a patient; the Plan instruction names 1A and 1B and drops the "someone on the line" item and "any
#: conversation", since nobody is on the line in the B.Sc. agent.
#: v20 (2026-12-03): the tool descriptions say what a
#: tool returns and how to read it, without development notes or the arm hint; the closing tool is offered as
#: ``Finish`` (was FinishStatus), the name the prompt uses; Vitals has no settings and always shows the monitor for
#: the stay so far (the routine loses its sentence on hours_back). The agent's own calls run without thinking, the
#: planning call with it; a run ends after at most 30 tool calls.
#: Same day, before any v20 run (so that the agent reads every input of the LightGBM model's four calls): Vitals prints
#: the minutes of the last two and a half hours (was one hour), RespiratorySupport a table of every ventilator and
#: oxygen value of the last 26 hours, CurrentTherapy the vasopressors of the last eight hours (others six).
#: Later the same day (parity with the Oracle up to the window end): CurrentTherapy lists the whole stay so far
#: and every medication order; NursingAssessment adds every earlier finding when first charted and whenever it changed
#: (plus the endotracheal tube items); Vitals prints every reading of a quarter hour (a/b) instead of the median.
#: 2026-12-06, before any v20 run (so that the agent prints the chart entries the frozen Oracle v9 reads and it did
#: not; agent/checks/oracle_text_parity): NursingAssessment adds every other unmapped item of the Oracle's chart
#: categories (neurological, pain/sedation, GI/GU, cardiovascular, vital-sign details, general with weight and
#: height, settings and alarm limits in a group of their own); RespiratorySupport the ventilator table of the stay so
#: far (was 26 h), the ventilator mode's changes and every other respiratory entry, set-points, alarm limits and
#: equipment apart; FluidBalance every output entry; Labs every earlier result with its draw time (was the last five
#: values); Background the nurses' admission history. Notes and Imaging no longer take a report without a store time
#: (two radiology reports of one study, the ECG tracings of one day) for a save of another and drop it. The tool
#: descriptions say so. Nothing else changed.
#: The same evening, display only (no data access changed): a checkbox prints yes / no instead of 1 / 0, a label
#: without MetaVision's build marker ("Safety Measures_U_1"), temperatures to one decimal (37.4444 degC from a
#: Fahrenheit chart), rates and amounts to three significant digits; Background drops "Charted in metavision" (every
#: stay of the cohort is); CurrentTherapy's closing line says it lists the whole stay (it still spoke of six and eight
#: hours); an admission without any note reads like a stay without a note yet (the old sentence spoke of the whole
#: admission, its future included, and called the absence real, which MIMIC-III's gaps in notes make untrue).
#: 2026-12-07, arm B only (the model's answer, which differs between the arms by design): its trust line names the
#: model's blind spot, a deterioration that is only neurological (AUROC 0.47 in cross-validation on its training
#: patients; mimic_vitals_model.BLIND_SPOT).
#: 2026-12-07, before any v20 run (action-space walk-through: whether it is intubation, NIV or something else
#: matters most, and so does the course): RespiratorySupport's status comes from the ventilation episodes MetaVision records
#: (invasive ventilation only while an Invasive Ventilation episode runs; until then any ventilator value ever charted,
#: a "Trach mask" or an intubation without an extubation said "intubated and mechanically ventilated", 149 of 360
#: agent windows against 59 with invasive ventilation running), a "None" device reads as room air, ventilator settings
#: of an ended episode are said to be its last ones, and a new "Course so far" lists the episodes, intubations,
#: extubations (unplanned named), tracheostomy and the changes in the level of support. The tool description says so.
#: Same records as before (the Oracle reads them raw); a multi-select chart item is no longer reprinted unchanged.
#: 2026-12-07, before any v20 run: Notes and Imaging print every note and report whole (each
#: was cut at 6,000 characters), and Notes adds, after this admission's notes, the discharge summaries of up to two
#: earlier admissions, the two the Oracle reads (mimic_fetch.fetch_prior_summaries; only if dated before this
#: admission began). The Notes description says so. The same evening (parity with the Oracle, which reads
#: back to the hospital admission): every source of the admission is read back to its start (mimic_clock
#: WHOLE_ADMISSION_MINUTES; was 48 h before the unit door), laboratory results still from 48 h before it, as the
#: Oracle's; this adds ward-day radiology reports, medication orders, cultures and services for the ~1 in 5 patients
#: who were in hospital longer than two days before the ICU.
#: Later that evening, from a fresh review of the tools, still before any v20
#: run: notes and reports as written (the old formatter merged same-named sections across a note), no "In the last
#: hour: 0 mL" for an hour whose urine entry is not charted or stored yet, an intubated patient's coma scale as
#: "11T (E4 VT M6 ...)", a running infusion counted from the start of its run with each earlier row's real end status
#: ("changed", not "stopped"), every antibiotic sensitivity (was 12), no word about an assessment written after this
#: moment; the system prompt says that Labs reaches back 48 h before ICU admission and that a chemistry from four hours
#: before admission "is to be expected" (was "is normal"). The four decisions on that review (2026-12-07):
#: the planner reads the agent's instructions, the system prompt, before the conversation
#: (mimic_assistants.format_conversation; it never saw the 1A/1B definitions or the four domains); the Qwen calls
#: without thinking, Finish among them, go without the model card's presence penalty of 1.5 (llm_compat.VLLM_PROFILES);
#: arm B's reading says why its call can differ from the probabilities shown (mimic_vitals_model.call_rule_text); and
#: Background calls this admission's medication orders what they are, not "Past medical history (reconstructed)".
#: 2026-12-07 evening, arm B only, before any arm-B v20 run (the LightGBM model reads no laboratory values and
#: no drug classes, against behaviour imitation; the vasopressor dose and the respiratory support stay; 75af538): the
#: DeteriorationModel description names its inputs (the bedside monitor and its ECG analysis, the charted temperature,
#: oxygen and ventilator values and the vasopressor dose, without laboratory results or other medication; was "the
#: charted vital signs, laboratory results and medication"), and the trust line's blind spot adds the renal and
#: metabolic state (mimic_vitals_model.BLIND_SPOT, keyed by the new model's study). Arm A is unchanged.
#: v21 (2026-12-08, after the validation runs of 2026-12-07): eight reading tools instead of twelve
#: (RespiratorySupport in Vitals; UrineChemistry and Microbiology in Labs; NursingAssessment and Notes as
#: NursingAssessmentAndNotes, the notes newest first at its top and without the word filter; mimic_tools); the record inventory
#: in the opening names the tool for urine, microbiology and notes; arm B lists DeteriorationModel first (bc6083e), and
#: its reading shown with the handoff (MIRA_ARM_B_PUSH, 2026-12-07) is gone. The text of each part is unchanged.
#: Finish: the top-level ``uncertainty`` merged into status.what_would_change_this ("what remains unresolved - ...");
#: a refused Finish names where a misplaced field was written, and the fourth faulty Finish (or the last forced one)
#: is recorded as written (mimic_assistants).
#: v22 (2026-12-08, after the v21 validation runs of MedGemma 2):
#: arm B is given the deterioration model's reading with the handoff (run_mimic.model_shown: the tool's description,
#: then its text word for word) and has arm A's eight reading tools; as a tool listed first (v21) MedGemma 2 read it in
#: 36 of 60 arm-B runs. Arm A is unchanged.
STATUS_PROMPT_VERSION = "status-v22-1ab"
#: The antimicrobial pilot variant (MIRA_STATUS_VARIANT=antimicrobial, 2026-11-06) left on
#: 2026-11-25 for a separate project (MIMIC-IV).
assert not os.environ.get("MIRA_STATUS_VARIANT", "").strip(), \
    f"MIRA_STATUS_VARIANT is gone (2026-11-25): the B.Sc. agent has one prompt, {STATUS_PROMPT_VERSION}"
#: The sections the agent answers: 1A and 1B, like the frozen Oracle.
SECTIONS = "1A and 1B"

#: The boundary a status run reads behind. run_status_batch starts every run in this mode,
#: run_mimic defaults a status run's grace to this, and the physician console builds its
#: clock from both (``mimic_clock.tasked_clock``), so the two read the same record.
STATUS_MODE = "realistic"
STATUS_GRACE = 0

ICU_GOLD_SRC = Path(__file__).resolve().parents[2] / "oracle" / "src"
if str(ICU_GOLD_SRC) not in sys.path:
    sys.path.insert(0, str(ICU_GOLD_SRC))
try:
    from icu_gold import label_definitions as defs  # noqa: E402
except ImportError as exc:  # pragma: no cover - a missing sibling is fatal, on purpose
    raise ImportError(
        f"The label definitions live in {ICU_GOLD_SRC}/icu_gold/label_definitions.py "
        "and nowhere else. A status run without them would be asking a different "
        "question, so it does not start.") from exc

REALICU_1A = defs.REALICU_1A
REALICU_1A_1B = defs.REALICU_1A_1B
DOMAIN_REPORTING = defs.DOMAIN_REPORTING
EXTENSIONS = defs.EXTENSIONS
STATUSES = defs.STATUSES
#: Every arm answers three directions, no escape (2026-09-23): the physician, the
#: Oracle (prompt v6) and this agent. Section 1A still defines insufficient_data; the
#: shared ANSWER_SET paragraph takes it out of use for all three, so the instructions stay
#: byte-identical between the Oracle and the agent.
Status = Literal[defs.PHYSICIAN_STATUSES]
assert tuple(Status.__args__) == tuple(defs.PHYSICIAN_STATUSES)
assert set(defs.PHYSICIAN_STATUSES) < set(defs.STATUSES)


def verify_upstream() -> dict:
    """The provenance block recorded in the run metadata."""
    return {**defs.provenance(), "status_prompt_version": STATUS_PROMPT_VERSION,
            "single_source": "oracle/src/icu_gold/label_definitions.py"}


# --------------------------------------------------------------------------
# The answer. Field descriptions are structural only: the meaning of each
# label is in the prompt, from the single source, and nowhere else.
# --------------------------------------------------------------------------


class DomainStatus(BaseModel):
    label: Status = Field(..., description="improving, stable or deteriorating, as defined in "
                                           "section 1A. insufficient_data is not an option here.")
    rationale: str = Field(..., description="One sentence, at most about 25 words, naming "
                                            "the findings.")


def _domain_field(key: str):
    measures = defs.DOMAIN_MEASURES[key]
    return Field(..., description=f"{measures['name']}: {measures['measures']}")


class DomainPanel(BaseModel):
    """The four domains of section 1A."""

    hemodynamic: DomainStatus = _domain_field("hemodynamic")
    respiratory: DomainStatus = _domain_field("respiratory")
    renal_metabolic: DomainStatus = _domain_field("renal_metabolic")
    neurological: DomainStatus = _domain_field("neurological")


class Problem(BaseModel):
    """One 1B problem, in the Oracle's fields minus its evidence-id lists.

    The Oracle cites record ids and sorts them into available vs hindsight; the
    agent reads rendered text and has no ids, and its record has no hindsight
    to sort. Everything else is the Oracle's schema, enums from the one source.
    """

    problem_key: str = Field(..., description="Short snake_case key for this problem.")
    problem_name: str = Field(..., description="The problem, in clinical words.")
    domain: Literal[defs.PROBLEM_DOMAINS] = Field(..., description="Indexing category.")
    state: Literal[defs.PROBLEM_STATES] = Field(..., description="active or emerging.")
    change: Literal[defs.PROBLEM_CHANGES] = Field(..., description="Against the earlier trajectory.")
    rationale: str = Field(..., description="One sentence: the trajectory evidence it is tied to.")


class StatusVerdict(BaseModel):
    """Domains first, then the synthesis, then the problems - the Oracle's
    window order, and the order a model writes JSON in."""

    domain_status: DomainPanel = Field(..., description="The four 1A domains, each labelled.")
    patient_status: DomainStatus = Field(..., description="The single overall 1A label.")
    acute_problems_assessable: bool = Field(
        ..., description="false when an empty list would only reflect inadequate evidence.")
    acute_problems: list[Problem] = Field(..., description="The 1B problem list.")
    key_evidence: str = Field(
        ..., description="The two or three findings the overall label rests on, with their "
                         "times and source, in one or two sentences.")
    what_would_change_this: str = Field(
        ..., description="One sentence: what remains unresolved - what is not in the record at this "
                         "moment that would change the label.")


# The status answer. Offered to the agent under the name ``Finish`` (status_finish_model); its docstring and field
# descriptions are what the agent reads, so notes for programmers stay in comments like this one.
class FinishStatus(BaseModel):
    """Deliver the assessment and close."""

    clinical_picture: str = Field(..., description="Two sentences on the patient now.")
    status: StatusVerdict = Field(..., description=f"The section {SECTIONS} assessment.")
    most_informative_missing_data: str = Field(
        ..., description="One sentence: the single piece of evidence that would most change "
                         "the assessment, and whether this record could hold it.")
    # ``uncertainty`` ("One sentence: what remains unresolved.") was merged into status.what_would_change_this on
    # 2026-12-08 (decided 2026-12-07): MedGemma 2 wrote the two look-alike sentences at each other's level and
    # looped on the refusal. Neither field is scored.


def status_finish_model(base: Optional[type[BaseModel]] = None) -> type[BaseModel]:
    """The closing tool for a status run, named ``Finish`` as the prompt calls it (``base`` accepted for a uniform
    call). Until status-v19 the agent saw it as ``FinishStatus`` while the prompt said "call `Finish`"."""
    return create_model("Finish", __base__=FinishStatus, __doc__=FinishStatus.__doc__)


# --------------------------------------------------------------------------
# The prompt: the definitions from the single source, plus the situation.
# --------------------------------------------------------------------------


def _hours(minutes: int) -> str:
    hours, mins = divmod(int(minutes), 60)
    if hours and mins:
        return f"{hours} h {mins} min"
    return f"{hours} h" if hours else f"{mins} min"


def arrival_note(cutoff_minutes: int) -> str:
    """Replaces "a patient has just been admitted", which stops being true."""
    if cutoff_minutes <= 0:
        return "A patient has just been admitted."
    return (f"A patient has been in the unit for {_hours(cutoff_minutes)} and "
            f"you have just taken over their care.")


def clock_note(cutoff_minutes: int) -> str:
    """The record's clock, said once: from ICU admission, read at the window's end."""
    return (f"Every entry is timed from ICU admission (0:00); you are reading the record at "
            f"{clock_hm(cutoff_minutes)} after admission.")


STATUS_TASK_STATEMENT = (
    "Your task is not to forecast and not to restate the diagnosis. It is the "
    f"assessment defined in sections {SECTIONS} below, for one 30-minute window."
)


def clock_hm(minutes: int) -> str:
    """Minutes after ICU admission as hours:minutes - 630 is "10:30", -44 is "-0:44"."""
    sign, m = ("-" if minutes < 0 else ""), abs(int(minutes))
    return f"{sign}{m // 60}:{m % 60:02d}"


def status_task_sections(start_minutes: int, end_minutes: int) -> str:
    """The task-specific half of the system prompt for a status run."""
    extensions = "\n\n".join(EXTENSIONS)
    # v16: the agent answers 1A and 1B, like the v7 Oracle
    return f"""# The assessment

{REALICU_1A_1B}

{extensions}

# The window

Your assessment is about the half hour from {clock_hm(start_minutes)} to \
{clock_hm(end_minutes)} after ICU admission (hours:minutes), assessed at its end. \
Everything the tools show you is the record as it stood at {clock_hm(end_minutes)}, so \
"the provided context" and "the full trajectory" above mean this patient's recorded \
course up to then. Write every time in your answer the same way, as hours:minutes after \
ICU admission (for example {clock_hm(end_minutes - 15)}), never as a count of minutes.

# Length

A physician reads your answer beside the record, so keep it short. Every rationale is one
sentence of at most about 25 words that names the findings it rests on; the overall
rationale at most two sentences. A 1B problem is one line, its
rationale one sentence. No restating of the definitions, no lists of what was checked
and found normal.

# How to work

1. Read the inventory at the end of the handover, then call `Plan`.
2. Use the reading tools.
3. Call `Plan` again once results are in.
4. Call `Finish`."""


STATUS_COMPLETION_PROMPT = (
    "You must complete your assessment within this round. Call `Finish`."
)


STATUS_ROUTINE_PROMPT = """
You are the reasoning step for an agent making the section 1A and 1B assessment \
of an intensive care patient for one 30-minute window. Given the handover and the \
tool results so far, decide what to do next.

# Consider

1. For each of the four 1A domains, what the evidence so far shows.
2. Which evidence is missing because nobody has looked yet, which because this \
patient's record does not hold it, and which because the record stops at the \
window edge. Only the first is fixed by a tool call.
3. Which active problems or emerging risks (section 1B) the evidence supports.
4. Which single further piece of evidence would most change the assessment.

# Produce

A numbered list of next actions. For each, name the tool - one of those listed \
under "The tools that exist" below, and no other. They read everything their \
domain holds at this moment.

Then an interim reading: a provisional 1A label for each domain, with the \
evidence behind it, a provisional overall label and a provisional 1B \
problem list. Every label is improving, stable or deteriorating - \
never insufficient_data.

# Rules

- Do not repeat an action already carried out. Check the history first.
- Cover all four domains.
"""


# --------------------------------------------------------------------------
# The Oracle's label, for the comparison after a run
# --------------------------------------------------------------------------


#: Where oracle keeps its hindsight labels. Read AFTER a run, never during
#: one: the agent's ToolContext has no path to this directory, and nothing in
#: ``run_case`` opens it. Same arrangement as ``stay.gt`` - the comparison is
#: attached to the output, not to the run.
ICU_GOLD_RUNS = Path(__file__).resolve().parents[2] / "oracle" / "runs"


#: The official label sets (protocol/sampling_v1.json, roles of 2026-11-20). A window takes its label from these
#: first, in this order, whatever teacher other runs had (otherwise the full-grid labels of official_v1_test
#: would stand in for the test agent set on 21 of the 300 test agent windows). A retest set never stands
#: in for its main set. Since 2026-12-06 the v2 sets (Oracle v9, protocol/oracle_freeze_v2.json; same patients,
#: aliases and windows as the v1 sets, which now rank as development runs).
OFFICIAL_LABEL_RUNS = ("official_v2_test_agent", "official_v2_val", "official_v2_train")


def label_rank(run_name: str, current_teacher: bool) -> tuple:
    """Which run's label a window takes when several hold it: lowest first, ties by run name."""
    if run_name in OFFICIAL_LABEL_RUNS:
        return (0, OFFICIAL_LABEL_RUNS.index(run_name))
    if run_name.endswith("_retest"):
        return (3, 0)
    return (1 if current_teacher else 2, 0)


def _current_teacher() -> dict:
    """``icu_gold.catalogue.current_spec()`` without importing ``contract``, whose
    jsonschema this venv does not carry: the two constants, read from the source."""
    import ast

    tree = ast.parse((ICU_GOLD_SRC / "icu_gold" / "contract.py").read_text())
    values = {t.id: ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) for t in node.targets
              if isinstance(t, ast.Name) and t.id in ("PROMPT_VERSION", "CURRENT_TEACHER")}
    return {"prompt_version": values["PROMPT_VERSION"], **values["CURRENT_TEACHER"]}


def oracle_record(stay_id: int, cutoff: int, window_minutes: int) -> dict | None:
    """The teacher's label for the same window, for the paired comparison.

    Searches the oracle run directories for an annotation of this stay and
    returns the window whose end is the prediction time. Several runs can hold
    the same stay (a study copies its patients; the monitor test relabelled one;
    the official sets overlap development runs), so the official sets win
    (:data:`OFFICIAL_LABEL_RUNS`), then the current teacher's labels
    (``icu_gold.catalogue.current_spec``), then the first run by name; a retest set
    comes last (:func:`label_rank`). Returns ``None`` rather than raising: a stay
    oracle has never annotated is a perfectly good status run, it just has
    nothing to be compared against.
    """
    from icu_gold import catalogue

    window_id = f"w{cutoff:05d}"
    spec = _current_teacher()
    found = []
    for manifest_path in sorted(ICU_GOLD_RUNS.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for patient in manifest.get("patients", []):
            if patient.get("icustay_id") != stay_id:
                continue
            folder = manifest_path.parent / patient["alias"]
            annotation = folder / "annotation_resolved.json"
            if not annotation.exists():
                continue
            windows = json.loads(annotation.read_text()).get("windows", [])
            match = next((w for w in windows if w["window_id"] == window_id), None)
            if match is None:
                continue
            run = {}
            if (folder / "annotation_run.json").exists():
                run = json.loads((folder / "annotation_run.json").read_text())
            prompt = (run.get("prompt_provenance") or {}).get("prompt_version") or (
                manifest.get("prompt_provenance") or {}).get("prompt_version")
            teacher = catalogue._teacher(run)
            found.append((label_rank(manifest_path.parent.name, catalogue.is_current(prompt, teacher, spec)), {
                "source_run": manifest_path.parent.name,
                "alias": patient["alias"],
                "window_id": window_id,
                "window_start_min": cutoff - window_minutes,
                "window_end_min": cutoff,
                "prompt_version": prompt,
                "teacher": teacher,
                "annotation_settings": manifest.get("annotation_settings"),
                "patient_status": match["patient_status"],
                "domain_status": match["domain_status"],
                "acute_problems": match.get("acute_problems"),
                "uncertainties": match.get("uncertainties"),
                # 1C/1D: only runs of the Oracle's actions variant have them
                "time_critical": match.get("time_critical"),
                "recommended_actions": match.get("recommended_actions"),
            }))
    # sorted() is stable: among equals the first run by name stays first
    return sorted(found, key=lambda f: f[0])[0][1] if found else None
