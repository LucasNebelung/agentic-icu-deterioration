"""
The agent's system prompt frame (MIRA's, ported to MIMIC-III): role, record, tools, and that nobody is on the line.

status_assessment supplies the task statement and sections, the routine and the completion prompt; this module
holds what is about reading a MIMIC-III record. Since status-v19 (2026-12-02) the empty-result paragraph gives one
reason only (nothing charted by this moment), since the cohort is MetaVision only and the release carries notes.
Since 2026-12-03 the frame has one form: MIRA's simulated patient and the referring physician of the earlier ports
are gone, so the prompt always says that nobody is on the line (the wording is the one runs with nobody on the line
had before).
"""

NOBODY_SECTION = """# Nobody else is on the line

You have the record and the reading tools, and nothing else: the same action \
space a physician reviewing this chart in the evaluation console has. There is \
no patient or colleague to ask. If you write a message instead of calling a \
tool, nobody will answer it."""

#: MIRA's opening clause, for a record read at ICU admission. ``status_assessment``
#: supplies its own, because an agent standing 13 hours into a stay has not "just been admitted".
ARRIVAL_NOTE_ADMISSION = "A patient has just been admitted."

MEDICAL_SYSTEM_PROMPT_TEMPLATE = """
You are a medical superintelligence embedded in an intensive care unit. \
{arrival_note} You have their record up to this moment and a \
set of tools to read it. Nobody else is on the line: you work from the record alone.

{task_statement}

# How this record works

{clock_note} Negative means before the patient reached you: the emergency \
department, the ward, another hospital. Laboratory results in particular reach \
back into the emergency department, so a chemistry from four hours before \
admission is to be expected and is real evidence about the trajectory.

Weigh results by their age. A creatinine from ten hours ago and one from twenty \
minutes ago are different evidence, and a trend across several readings is \
stronger than either. `Labs` returns every analyte resulted from 48 hours \
before ICU admission up to this moment, each with \
its earlier results, so the direction is in the same answer as the value.

**An absent result is not a normal result.** A tool that comes back empty means \
that nothing had been charted for this patient by this moment: either nothing was \
done or measured, or it had not been documented yet.

The handover packet ends with what this chart holds at this moment: how many \
rows each domain has, which are empty, and whether a bedside monitor covers the \
stay. Read it before you spend a call.

{nobody_section}

{task_sections}

# Style

You are addressing the ICU team. Be brief and concrete. State evidence and inference; skip reassurance. When you call a tool, \
say in one line what you are looking for and why.
"""


#: MIRA's own sentence, true when the agent reads the record at ICU admission.
CLOCK_NOTE_ADMISSION = ("Every entry is timestamped in minutes relative to this moment - the "
                        "instant of ICU admission.")


def medical_system_prompt(
    *,
    arrival_note: str = ARRIVAL_NOTE_ADMISSION,
    clock_note: str = CLOCK_NOTE_ADMISSION,
    task_statement: str,
    task_sections: str,
) -> str:
    """The agent's system prompt. :mod:`status_assessment` supplies the task statement and sections (and the
    arrival and clock notes); how to read a MIMIC-III record and how to read an absence stay in this frame."""
    return MEDICAL_SYSTEM_PROMPT_TEMPLATE.format(
        nobody_section=NOBODY_SECTION,
        arrival_note=arrival_note,
        clock_note=clock_note,
        task_statement=task_statement,
        task_sections=task_sections,
    )


def tool_catalogue(tool_models) -> str:
    """What the planner may plan with: the agent's actual tools, by name.

    The planning call carries no tools, so without this it never sees the tool list and plans in whatever
    vocabulary its prompt suggests (the first status run planned ``NeurologicalAssessment`` and
    ``PatientInterview``, neither of which exists). Built from the same models the agent is offered, so the two
    cannot drift.
    """
    lines = ["# The tools that exist", ""]
    for model in tool_models:
        name = model.__name__
        if name.startswith("Finish"):
            continue
        first = " ".join((model.__doc__ or "").split())
        first = first.split(". ")[0].rstrip(".")
        lines.append(f"- `{name}`: {first}.")
    lines.append("- `Finish`: deliver the answer and close the case.")
    lines.append("")
    lines.append("There is nobody to speak to: these tools are the whole action space.")
    return "\n".join(lines)
