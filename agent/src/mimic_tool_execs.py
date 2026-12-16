"""
Tool executors: what each of the agent's tools runs.

Each executor takes the arguments the model produced plus a
:class:`ToolContext`, retrieves through :mod:`mimic_fetch` (or
:mod:`mimic_waveforms`) and returns the text the agent sees, rendered by
:mod:`mimic_render`.

The context deliberately does not carry ``MimicStay.gt``: ground truth reaches
evaluation through the source object, never through a tool.  Executors are
``async`` and gather their per-item work concurrently, matching MIRA's shape so
the surrounding run loop is unchanged across all three ports.

Reworked 2026-09-16 with the tool contract: every executor now reads a whole
domain, so none of them takes a list of things to ask for.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import math
import sys
from pathlib import Path

import pandas as pd

import mimic_fetch as fetch
import mimic_render as render
import mimic_waveforms as waveforms
from mimic_clock import StayClock
from mimic_source import MimicStay

# The monitor view is shared with the Oracle and the LightGBM parity features (information parity, 2026-11-27):
# one minute table per stay (icu_gold.monitor_data), one condensation and wording (icu_gold.monitor_view).
_ICU_GOLD_SRC = Path(__file__).resolve().parents[2] / "oracle" / "src"
if str(_ICU_GOLD_SRC) not in sys.path:
    sys.path.insert(0, str(_ICU_GOLD_SRC))
from icu_gold import monitor_data, monitor_view  # noqa: E402


@dataclass
class ToolContext:
    """Everything an executor may touch for one case."""

    stay: MimicStay
    clock: StayClock
    tool_log: list[dict] = field(default_factory=list)

    def log(self, tool: str, arguments: Any, output: str,
            data: Optional[dict] = None) -> None:
        """Record one call.

        ``data`` is the structured payload the text was rendered from, for a
        consumer that draws rather than reads - the physician console charts
        ``Vitals`` from it. It is the same fetch, not a second one, so the chart
        and the agent's text cannot disagree and the audit counts each row once.
        """
        entry = {
            "tool": tool,
            "arguments": arguments,
            "output": output,
            "n_accesses_after": len(self.clock.access_log),
        }
        if data is not None:
            entry["data"] = data
        self.tool_log.append(entry)


# --------------------------------------------------------------------------
# Orientation
# --------------------------------------------------------------------------


async def get_background(ctx: ToolContext, **kwargs) -> str:
    result = await asyncio.to_thread(fetch.fetch_background, ctx.stay, ctx.clock)
    out = render.render_background(result)
    ctx.log("Background", kwargs, out)
    return out


# --------------------------------------------------------------------------
# Reading the chart
# --------------------------------------------------------------------------

#: The monitor is read at one-minute resolution: its whole value is the
#: resolution the roughly-hourly flowsheet lacks, so it is served as the series
#: it was recorded as rather than as a summary of it (2026-09-16).
MONITOR_EVERY_MINUTES = 1

#: How many monitor points the *text* rendering may carry. The renderer spends
#: them on the last hour first and thins what is older, so the text stays
#: readable while the chart keeps every minute through ``data``.
MONITOR_TEXT_POINTS = 96

#: Monitor payload keys worth handing to a display. The rest (sibling records,
#: record start offsets) describe the file, not the patient.
_MONITOR_DISPLAY_KEYS = ("available", "reason", "record", "native_period_seconds",
                         "every_minutes", "grid", "series", "source")


def monitor_text(stay, clock: StayClock, hours_back: Optional[int] = None) -> tuple[str, Optional[dict]]:
    """The bedside monitor as the agent reads it at ``clock.context_cutoff`` (t): half-hour lines and the ECG line
    for the stay so far, from the first monitored half hour, then every minute of the last hour - only minutes m < t,
    the same words the Oracle's payload carries for these half hours (icu_gold.monitor_view).

    Since 2026-12-03 the agent's Vitals always shows the stay so far, as the Oracle sees the whole stay;
    ``hours_back`` is left for checks and features that want a shorter view."""
    t = int(math.floor(clock.context_cutoff))
    minutes = monitor_data.load_minutes(stay.icustay_id)
    if minutes is None or minutes.empty or not (minutes.index < t).any():
        clock.record("MonitorView", "monitor minute table", None, "denied")
        return ("**Bedside monitor**\n\nNo bedside monitor record for this stay up to this moment. That is a gap in "
                "the recording, not a statement that the monitor showed nothing."), None
    seen = minutes[minutes.index < t]
    vit = seen[[c for c in monitor_data.VITALS if c in seen]].notna().any(axis=1)
    first = int(vit[vit].index.min()) if vit.any() else t - 30
    start = (first // 30) * 30 if hours_back is None else max(t - int(hours_back) * 60, (first // 30) * 30)
    chart = fetch._drop_errors(stay.chart)
    rhythm = None
    if chart is not None and not chart.empty:
        rows = chart[chart["itemid"].astype("Int64") == monitor_data.RHYTHM_ITEMID]
        if not rows.empty:
            rhythm = monitor_data.rhythm_rows(clock.clip(rows, "charttime", scope="result", store_col="storetime"),
                                              clock.intime)
    view = monitor_view.build(seen, start, t, rhythm=rhythm, raw_ends=[t],
                              admission_clock=pd.Timestamp(clock.intime).strftime("%H:%M"), rhythm_cutoff=t)
    text = monitor_view.render(view, raw_end=t)
    if start > (first // 30) * 30:
        text += f"\n\n(Half hours before {monitor_view.clock(start)} are not shown.)"
    clock.record("MonitorView", "monitor minute table", t - 1, "context")
    data = {"version": monitor_view.VERSION, "start": start, "end": t,
            "half_hours": view.half_hours.to_dict("records"), "ecg": view.ecg.to_dict("records")}
    return "**Bedside monitor**\n\n" + text, data


#: The flowsheet trajectory's resolution: one point per 15 minutes keeps nearly every charted reading.
FLOWSHEET_EVERY_MINUTES = 15


async def get_vitals(ctx: ToolContext, **kwargs) -> str:
    """Latest values, flowsheet trajectory and the monitor's half-hour view, in one call.

    Since status-v18 (2026-11-27, information parity) the monitor part is icu_gold.monitor_view - the words the
    Oracle reads for the same half hours - instead of the 5-minute bins and the on-request ECG table. The old minute
    series is still fetched for the console's chart (``data["monitor"]``); the agent's text no longer contains it.
    Since status-v20 (2026-12-03) the view is fixed: no parameters, the monitor for the stay so far and the flowsheet
    at 15 minutes, as the Oracle's view has no settings either. Arguments a caller still sends are logged, not used.
    Since status-v21 (2026-12-08) the respiratory support follows (:func:`respiratory_support_text`).
    """
    every = FLOWSHEET_EVERY_MINUTES
    summary = await asyncio.to_thread(fetch.fetch_vital_sign_results, ctx.stay, ctx.clock)
    series = await asyncio.to_thread(fetch.fetch_vital_series, ctx.stay, ctx.clock, every)
    monitor = await asyncio.to_thread(
        waveforms.fetch_waveform_series, ctx.stay, ctx.clock, MONITOR_EVERY_MINUTES, None, True
    )
    view_text, view_data = await asyncio.to_thread(monitor_text, ctx.stay, ctx.clock)
    # since 2026-12-08 the respiratory support follows (it was the tool RespiratorySupport): SpO2 and respiratory
    # rate are read with the FiO2 and the ventilator beside them, and MedGemma 2 had read that tool in half its runs
    respiratory = await respiratory_support_text(ctx)
    out = "\n\n".join([render.render_vitals(summary), render.render_vital_series(series), view_text, respiratory])
    ctx.log(
        "Vitals",
        kwargs,
        out,
        data={
            "kind": "vitals",
            "cutoff_minutes": ctx.clock.context_cutoff,
            "summary": summary,
            "flowsheet": series,
            "monitor": {k: monitor[k] for k in _MONITOR_DISPLAY_KEYS if k in monitor},
            "monitor_view": view_data,
        },
    )
    return out


async def get_nursing_assessment_and_notes(ctx: ToolContext, **kwargs) -> str:
    """Every free-text note, newest first, then the nurses' bedside examination (since status-v21, 2026-12-08: the
    tools Notes and NursingAssessment; Notes' word filter is
    gone)."""
    notes = await notes_text(ctx)
    result = await asyncio.to_thread(fetch.fetch_nursing_assessment, ctx.stay, ctx.clock)
    out = notes + "\n\n" + render.render_nursing_assessment(result)
    ctx.log("NursingAssessmentAndNotes", kwargs, out)
    return out


async def respiratory_support_text(ctx: ToolContext) -> str:
    """The respiratory support, as ``Vitals`` ends (until 2026-12-08 the tool RespiratorySupport). The clock records
    its reads under the source's own name, "RespiratorySupport"."""
    result = await asyncio.to_thread(fetch.fetch_respiratory_support, ctx.stay, ctx.clock)
    # 2026-12-03: below the summary, every ventilator and oxygen value of the last 26 h (information parity: the
    # LightGBM model reads their 24-hour course for its call and the three before); since 2026-12-06 of the stay so
    # far, then the other Respiratory chart items the Oracle reads (set-points, alarm limits and equipment apart)
    table = await asyncio.to_thread(fetch.fetch_ventilator_table, ctx.stay, ctx.clock)
    entries = await asyncio.to_thread(fetch.fetch_respiratory_entries, ctx.stay, ctx.clock)
    other = render.render_respiratory_entries(entries)
    return (render.render_respiratory_support(result, source_system=ctx.stay.dbsource)
            + "\n\n" + render.render_ventilator_table(table) + ("\n\n" + other if other else ""))


async def get_fluid_balance(ctx: ToolContext, **kwargs) -> str:
    result = await asyncio.to_thread(fetch.fetch_fluid_balance, ctx.stay, ctx.clock)
    out = render.render_fluid_balance(result)
    ctx.log("FluidBalance", kwargs, out)
    return out


async def get_current_therapy(ctx: ToolContext, **kwargs) -> str:
    result = await asyncio.to_thread(fetch.fetch_current_therapy, ctx.stay, ctx.clock)
    out = render.render_current_therapy(result)
    ctx.log("CurrentTherapy", kwargs, out)
    return out


async def get_procedures(ctx: ToolContext, **kwargs) -> str:
    result = await asyncio.to_thread(fetch.fetch_procedures_performed, ctx.stay, ctx.clock)
    out = render.render_procedures(result, source_system=ctx.stay.dbsource)
    ctx.log("Procedures", kwargs, out)
    return out


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


async def get_labs(ctx: ToolContext, **kwargs) -> str:
    """Blood, then urine, then microbiology (since status-v21, 2026-12-08: the tools Labs, UrineChemistry and
    Microbiology, read in 95, 5 and 18 % of MedGemma 2's validation runs). Each part keeps its own text and its own
    availability rule; the clock records each read under its source's name."""
    blood = await asyncio.to_thread(fetch.fetch_labs, ctx.stay, ctx.clock)
    urine = await asyncio.to_thread(fetch.fetch_urine_chemistry, ctx.stay, ctx.clock)
    micro = await asyncio.to_thread(fetch.fetch_microbiology_all, ctx.stay, ctx.clock)
    out = "\n\n".join([render.render_lab_panel(blood, title="Laboratory"), render.render_urinalysis(urine),
                        render.render_microbiology_all(micro)])
    ctx.log("Labs", kwargs, out)
    return out


async def get_imaging(ctx: ToolContext, **kwargs) -> str:
    # Every report the boundary admits: at the 26 draft-study half hours a limit
    # of 6 had hidden up to 6 reports (at most ~12,000 characters in all).
    result = await asyncio.to_thread(fetch.fetch_imaging, ctx.stay, ctx.clock, None)
    out = render.render_imaging(result)
    ctx.log("Imaging", kwargs, out)
    return out


async def notes_text(ctx: ToolContext) -> str:
    """Every free-text note, in full and newest first, as ``NursingAssessmentAndNotes`` begins (until 2026-12-08 the
    tool Notes): this admission's notes, then the earlier admissions' summaries (fetch_free_text's order). A limit of
    5 had hidden up to 9 notes (at most ~40,000 characters in all at the draft-study half hours); there is none."""
    result = await asyncio.to_thread(fetch.fetch_free_text, ctx.stay, ctx.clock, None, None)
    return render.render_notes(result, newest_first=True)


# --------------------------------------------------------------------------
# Decision support (arm B)
# --------------------------------------------------------------------------


async def get_deterioration_model(ctx: ToolContext, **kwargs) -> str:
    import mimic_vitals_model as vitals_model

    result = await asyncio.to_thread(vitals_model.assessment, ctx.stay.icustay_id,
                                     ctx.clock.context_cutoff)
    # The model reads the record up to the edge of the half hour; one access at it.
    ctx.clock.record("DeteriorationModel", "deterioration model", ctx.clock.context_cutoff,
                     "context" if result else "denied")
    out = vitals_model.render(result, ctx.clock.context_cutoff)
    ctx.log("DeteriorationModel", kwargs, out, data={"kind": "deterioration_model", **(result or {})})
    return out


# --------------------------------------------------------------------------
# Control
# --------------------------------------------------------------------------


async def finish(ctx: ToolContext, **kwargs) -> str:
    ctx.log("Finish", kwargs, kwargs.get("clinical_picture", ""))
    return kwargs.get("clinical_picture", "")


#: Tool name -> executor.  Mirrors MIRA's ``func_name_to_func``.
TOOL_EXECUTORS: dict[str, Callable] = {
    "Background": get_background,
    "NursingAssessmentAndNotes": get_nursing_assessment_and_notes,
    "Vitals": get_vitals,
    "FluidBalance": get_fluid_balance,
    "Procedures": get_procedures,
    "CurrentTherapy": get_current_therapy,
    "Labs": get_labs,
    "Imaging": get_imaging,
    "DeteriorationModel": get_deterioration_model,
    "Finish": finish,
}
