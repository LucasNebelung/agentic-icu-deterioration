"""
The information boundary for a MIMIC-III case.

The boundary is a property of the *data*, not a request in a prompt: every row is placed on one timeline, its
admissibility decided by comparing times, and every decision logged, so that "did the agent see the future?" is
answerable from the run artefacts.

``t = 0`` is ``ICUSTAYS.intime`` for the stay; an offset is ``(timestamp - intime)`` in minutes. Negative offsets are
the emergency department, the ward or another hospital. ``context_cutoff``, ``result_horizon``, ``assessment_grace``
and ``lookback`` describe the window; the status task fixes them (``tasked_clock``: the window end is the cutoff, no
result horizon, no grace).

Two timestamps
--------------
Most charted rows carry two stamps:

    charttime   when the observation is asserted to have been made
    storetime   when the row was actually entered into the record

A row is admissible at cutoff ``T`` only if

    charttime <= T                      the observation had been made, and
    storetime <= T + assessment_grace   it had reached the record in time

The first alone would let in a value timestamped 10:00 but entered at 16:00, which nobody at the bedside at 10:05
could have read. Measured on the MIMIC-III demo (758,355 charted rows carrying both stamps):

    storetime - charttime      p25    p50    p75    p90    p99
                             1 min  14 min 49 min 98 min 310 min

    19.6% of rows are entered more than an hour after their charttime
     1.9% more than four hours after it
    12.6% carry a storetime *earlier* than their charttime

The last row is not a data error. Flowsheet entries are routinely filed against a rounded clock hour, so a value
entered at 07:52 is charted as 08:00. Such a row was knowable before its nominal observation time, and the honest
reading of "when did this become available" is therefore ``max(charttime, storetime)``. :func:`known_at` implements
that.

Three classes of row
--------------------
``EVENT``       the timestamp is when the thing happened.  Strict clock.
                chart events, laboratory results, infusions, intake/output,
                cultures, medication administrations.

``ASSESSMENT``  the row describes the state at arrival but was filed afterwards.
                Admissible within ``assessment_grace`` of the cutoff, and only if
                ``charttime <= T``.

``GROUND_TRUTH``the treating team's conclusions and the outcome.  Never served.
                discharge diagnoses (ICD), DRG codes, discharge disposition,
                death time, callout and discharge summaries.

Three sources are where MIMIC-III is *weaker* than the ICU flowsheet: ``LABEVENTS``
and ``MICROBIOLOGYEVENTS`` carry the time the specimen was *taken*, radiology reports
the time of the *study* - none of them when the result came back (MIMIC-III docs:
"the time of the fluid acquisition, not the time that the values were made available
to the clinical staff"). Those rows go through :meth:`StayClock.clip_delayed` with a
delay measured on MIMIC-IV (``mimic_availability``). Rows that are spans - an
infusion, a line - carry a ``storetime`` from when they were closed, not opened, and go
through :meth:`StayClock.clip_spans`.

The modes ``strict``/``realistic``/``permissive`` set default horizons for clocks built without ``tasked_clock``;
the status task's runs and the physician console use ``realistic`` with the horizon and grace set to zero.

Nothing in this module reads data.  It decides which timestamps are admissible
and records every decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import pandas as pd

BoundaryMode = Literal["strict", "realistic", "permissive"]

#: Minutes past ``context_cutoff`` from which an ordered result may be drawn (``tasked_clock`` sets it to 0).
HORIZONS: dict[str, int] = {
    "strict": 0,
    "realistic": 360,
    "permissive": 1440,
}

#: Minutes past ``context_cutoff`` in which an admission assessment may have
#: been *stored* and still count as describing the arrival state.
ASSESSMENT_GRACE: dict[str, int] = {
    "strict": 60,
    "realistic": 240,
    "permissive": 720,
}

#: Default staleness bound for pre-cutoff values, in minutes.
DEFAULT_LOOKBACK = 1440

#: A MetaVision span row this short is a single event, not something that runs
#: (``StayClock.clip_spans``).
SINGLE_ENTRY_MINUTES = 1


# --------------------------------------------------------------------------
# Timestamp -> offset
# --------------------------------------------------------------------------


def to_offset(
    stamps: pd.Series | pd.Timestamp | None, intime: pd.Timestamp
) -> pd.Series | Optional[float]:
    """Minutes from ICU admission.

    Accepts a Series or a single timestamp.  ``NaT`` maps to ``NaN``: an event
    that cannot be placed on the timeline cannot be shown to be pre-cutoff, and
    the safe reading of an unplaceable event is to withhold it.
    """
    if stamps is None:
        return None
    if isinstance(stamps, pd.Series):
        parsed = pd.to_datetime(stamps, errors="coerce")
        return (parsed - intime).dt.total_seconds() / 60.0
    parsed = pd.to_datetime(stamps, errors="coerce")
    if pd.isna(parsed):
        return None
    return (parsed - intime).total_seconds() / 60.0


def known_at(chart_offset: Optional[float], store_offset: Optional[float]) -> Optional[float]:
    """When a row became available to someone standing at the bedside.

    The later of the two stamps.  A value observed at 10:00 and entered at 16:00
    was not available at 10:05; a value entered at 07:52 against a rounded
    charttime of 08:00 was available at 07:52.  ``max`` is right in both
    directions, and 12.6% of MIMIC-III chart rows are the second case.
    """
    values = [v for v in (chart_offset, store_offset) if v is not None and not pd.isna(v)]
    return max(values) if values else None


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------


@dataclass
class AccessRecord:
    """One admissibility decision, for the post-hoc leakage audit.

    ``store_offset`` lets the audit distinguish "the agent saw a future event" from "the agent saw a past event
    that had not yet been written down".
    """

    tool: str
    item: str
    offset: Optional[int]
    kind: Literal["context", "assessment", "result", "denied"]
    store_offset: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "item": self.item,
            "offset_minutes": self.offset,
            "store_offset_minutes": self.store_offset,
            "kind": self.kind,
        }


@dataclass
class StayClock:
    """The admissible-offset window for one ICU stay, plus its audit trail.

    ``intime`` is the anchor that turns a (date-shifted) wall-clock timestamp into an offset in minutes.
    """

    icustay_id: int
    intime: pd.Timestamp
    mode: BoundaryMode = "realistic"
    context_cutoff: int = 0
    lookback: int = DEFAULT_LOOKBACK
    result_horizon: Optional[int] = None
    assessment_grace: Optional[int] = None
    #: Enforce ``storetime`` as well as ``charttime`` wherever a store stamp exists. On in every run; off gives the
    #: charttime-only boundary, which no run uses any more (the run options for it left on 2026-12-03).
    enforce_storetime: bool = True
    access_log: list[AccessRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.mode not in HORIZONS:
            raise ValueError(f"mode must be one of {sorted(HORIZONS)}, got {self.mode!r}")
        self.intime = pd.to_datetime(self.intime)
        if pd.isna(self.intime):
            raise ValueError("intime is required: it is the zero of the timeline")
        if self.result_horizon is None:
            self.result_horizon = HORIZONS[self.mode]
        if self.assessment_grace is None:
            self.assessment_grace = ASSESSMENT_GRACE[self.mode]
        for name in ("result_horizon", "assessment_grace", "lookback"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    # -- window bounds ----------------------------------------------------

    @property
    def context_window(self) -> tuple[int, int]:
        """Offsets counting as known at handover: recent pre-admission data."""
        return (self.context_cutoff - self.lookback, self.context_cutoff)

    @property
    def assessment_window(self) -> tuple[int, int]:
        """Offsets an admission assessment may have been *observed* at.

        Ends at the cutoff, not at the cutoff plus the grace. The docstring here
        used to say "stored" while the code applied the bound to ``charttime``,
        and the two are different claims: a value *typed up* at T+45 describes
        the patient before T and is admissible, a value *observed* at T+45 is a
        future observation and is not.

        Widening the charttime window is not needed to admit a late-recorded admission assessment: MIMIC-III has
        ``storetime``, so the allowance belongs there and only there - see :meth:`clip`, which applies
        ``assessment_grace`` to the store stamp. Applying it in both places
        spent the allowance twice and served 26 post-cutoff rows across 26 of 40
        benchmark cases, at up to T+60 min.
        """
        return (self.context_cutoff - self.lookback, self.context_cutoff)

    @property
    def result_window(self) -> tuple[int, int]:
        """Offsets an ordered result may resolve in, turnaround included."""
        return (
            self.context_cutoff - self.lookback,
            self.context_cutoff + self.result_horizon,
        )

    # -- timestamp helpers -------------------------------------------------

    def offset(self, stamp) -> Optional[float]:
        """Minutes from ICU admission for a single timestamp."""
        return to_offset(stamp, self.intime)

    def offsets(self, stamps: pd.Series) -> pd.Series:
        return to_offset(stamps, self.intime)

    def wall_clock(self, offset: float) -> pd.Timestamp:
        """The inverse: an offset back to a date-shifted timestamp.

        Needed by the waveform channel, whose records are addressed by absolute
        time rather than by anything MIMIC-III-relative.
        """
        return self.intime + pd.Timedelta(minutes=float(offset))

    # -- predicates -------------------------------------------------------

    def allows_context(self, offset: Optional[float]) -> bool:
        return self._between(offset, self.context_window)

    def allows_assessment(self, offset: Optional[float]) -> bool:
        return self._between(offset, self.assessment_window)

    def allows_result(self, offset: Optional[float]) -> bool:
        return self._between(offset, self.result_window)

    @staticmethod
    def _between(offset: Optional[float], window: tuple[int, int]) -> bool:
        if offset is None or pd.isna(offset):
            return False
        lo, hi = window
        return lo <= offset <= hi

    # -- frame filtering --------------------------------------------------

    def clip(
        self,
        frame: pd.DataFrame,
        time_col: str,
        scope: Literal["context", "assessment", "result"] = "result",
        store_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Rows of ``frame`` admissible in the given scope.

        Adds two columns the caller can rely on: ``_offset`` (minutes from ICU
        admission, from ``time_col``) and ``_store_offset`` (from ``store_col``,
        or ``NaN`` where the table has no store stamp).

        The rule applied, in full:

        * ``time_col`` must fall inside the scope's window. This is the only rule where no store stamp exists
          (laboratory results, microbiology).
        * where ``store_col`` exists and ``enforce_storetime`` is on, the row
          must additionally have been *stored* by the end of the assessment
          window.  Under ``strict`` that collapses to "stored by the cutoff".

        Rows with an unparseable ``time_col`` are dropped.
        """
        if frame is None or frame.empty:
            return pd.DataFrame() if frame is None else frame.copy()
        if time_col not in frame.columns:
            raise KeyError(f"{time_col!r} not in frame columns {list(frame.columns)}")

        out = frame.copy()
        out["_offset"] = self.offsets(out[time_col])
        if store_col and store_col in out.columns:
            out["_store_offset"] = self.offsets(out[store_col])
        else:
            out["_store_offset"] = pd.NA

        lo, hi = {
            "context": self.context_window,
            "assessment": self.assessment_window,
            "result": self.result_window,
        }[scope]
        admissible = out["_offset"].between(lo, hi)

        if self.enforce_storetime and store_col and store_col in frame.columns:
            store = pd.to_numeric(out["_store_offset"], errors="coerce")
            # A missing store stamp is not evidence of late entry; judge those
            # rows on charttime alone rather than dropping them.
            stored_in_time = store.isna() | (store <= self.context_cutoff + self.assessment_grace)
            admissible &= stored_in_time

        return out[admissible].copy()

    def clip_spans(
        self,
        frame: pd.DataFrame,
        start_col: str,
        end_col: str,
        store_col: Optional[str] = None,
        scope: Literal["context", "assessment", "result"] = "result",
    ) -> pd.DataFrame:
        """Rows of a table whose rows are spans: an infusion, a line, a ventilation.

        MetaVision stores such a row when it is *closed* - ``storetime`` is a median of
        about a minute after ``endtime``, one to two and a half days after a line went
        in. :meth:`clip` would therefore withhold everything still running or in place
        (2026-10-14, 708 test windows: something in place hidden in 702, ventilation in
        239, an arterial line or central line in 420). A span is admitted from its start
        instead - the documented assumption that it was entered when it began - and the
        caller must not show its end, duration or total while ``_running`` is True.

        A row of :data:`SINGLE_ENTRY_MINUTES` or less is a single entry - MetaVision
        gives a chest film, an ECG, an extubation or a bolus a one-minute row - and
        keeps the storetime rule of :meth:`clip`. Adds ``_end_offset``, ``_span`` and
        ``_running``.
        """
        if frame is None or frame.empty:
            return pd.DataFrame() if frame is None else frame.copy()
        out = frame.copy()
        out["_offset"] = self.offsets(out[start_col])
        out["_end_offset"] = (self.offsets(out[end_col]) if end_col in out.columns
                              else pd.Series(float("nan"), index=out.index))
        has_store = bool(store_col) and store_col in out.columns
        out["_store_offset"] = self.offsets(out[store_col]) if has_store else pd.NA
        lo, hi = {
            "context": self.context_window,
            "assessment": self.assessment_window,
            "result": self.result_window,
        }[scope]
        span = ((out["_end_offset"] - out["_offset"]) > SINGLE_ENTRY_MINUTES).fillna(False)
        admissible = out["_offset"].between(lo, hi)
        if self.enforce_storetime and has_store:
            store = pd.to_numeric(out["_store_offset"], errors="coerce")
            stored = store.isna() | (store <= self.context_cutoff + self.assessment_grace)
            admissible &= span | stored
        out["_span"] = span
        out["_running"] = span & (out["_end_offset"] > self.context_cutoff)
        return out[admissible].copy()

    def clip_delayed(
        self,
        frame: pd.DataFrame,
        time_col: str,
        delay_minutes,
        scope: Literal["context", "assessment", "result"] = "result",
    ) -> pd.DataFrame:
        """Rows whose result had come back: ``time_col + delay`` inside the window.

        For the sources whose only timestamp is the draw, specimen or study
        (``mimic_availability``). Adds ``_offset`` (the draw, which is what a report
        prints) and ``_available_offset``.
        """
        if frame is None or frame.empty:
            return pd.DataFrame() if frame is None else frame.copy()
        out = frame.copy()
        out["_offset"] = self.offsets(out[time_col])
        out["_store_offset"] = pd.NA
        out["_available_offset"] = out["_offset"] + delay_minutes
        lo, hi = {
            "context": self.context_window,
            "assessment": self.assessment_window,
            "result": self.result_window,
        }[scope]
        admissible = (out["_offset"] >= lo) & (out["_available_offset"] <= hi)
        return out[admissible.fillna(False)].copy()

    # -- derived views ----------------------------------------------------

    def context_only(self) -> "StayClock":
        """A view with no forward horizon, sharing the audit log.

        The handover packet needs it: the referring physician describes the
        patient as they are being wheeled up, so the horizon that lets an
        *ordered* result resolve does not apply to what they say.
        """
        clone = StayClock(
            icustay_id=self.icustay_id,
            intime=self.intime,
            mode=self.mode,
            context_cutoff=self.context_cutoff,
            lookback=self.lookback,
            result_horizon=0,
            assessment_grace=self.assessment_grace,
            enforce_storetime=self.enforce_storetime,
        )
        clone.access_log = self.access_log
        return clone

    # -- audit ------------------------------------------------------------

    def record(
        self,
        tool: str,
        item: str,
        offset: Optional[float],
        kind: Literal["context", "assessment", "result", "denied"],
        store_offset: Optional[float] = None,
    ) -> None:
        def _int(value):
            return None if value is None or pd.isna(value) else int(value)

        self.access_log.append(
            AccessRecord(
                tool=tool,
                item=str(item),
                offset=_int(offset),
                kind=kind,
                store_offset=_int(store_offset),
            )
        )

    @property
    def store_bound(self) -> int:
        """The latest storetime :meth:`clip` will admit.

        A single bound rather than one per access class, because that is what
        ``clip`` enforces: a row is judged late on when it *reached the record*,
        and that question does not change according to which window its
        charttime fell in.  Comparing against ``upper_bound(kind)`` instead
        reported 261 false late entries over 129 stays - every one of them an
        admission assessment whose charttime was pre-cutoff (so ``kind`` was
        ``context``, bound 0) but whose storetime was legitimately inside the
        grace window.
        """
        return self.context_cutoff + (self.assessment_grace or 0)

    def upper_bound(self, kind: str) -> int:
        """The latest offset a given access class may legitimately reach."""
        if kind == "assessment":
            return self.assessment_window[1]
        if kind == "context":
            return self.context_cutoff
        return self.result_window[1]

    def audit(self) -> dict:
        """Everything needed to verify after the fact that no future data was served.

        Two distinctions matter: ``denied`` records carry the offset of the row that was
        *refused* and are not violations (counting them would flag the boundary
        for working), and a value older than ``lookback`` is stale rather than
        leaked (a drug started three days ago and still running is legitimately
        part of a handover).

        ``late_entry_accesses`` are rows whose charttime was inside the window but whose storetime was not. With
        ``enforce_storetime`` on, as in every run, this list is empty by construction; a non-empty list in a run
        output is a boundary failure.
        """
        offsets = [r.offset for r in self.access_log if r.offset is not None]
        return {
            "icustay_id": self.icustay_id,
            "intime": str(self.intime),
            "mode": self.mode,
            "context_cutoff": self.context_cutoff,
            "lookback": self.lookback,
            "result_horizon": self.result_horizon,
            "assessment_grace": self.assessment_grace,
            "enforce_storetime": self.enforce_storetime,
            "context_window": list(self.context_window),
            "assessment_window": list(self.assessment_window),
            "result_window": list(self.result_window),
            "n_accesses": len(self.access_log),
            "max_offset_served": max(offsets) if offsets else None,
            "violations": [
                r.to_dict()
                for r in self.access_log
                if r.offset is not None
                and r.kind != "denied"
                and r.offset > self.upper_bound(r.kind)
            ],
            "late_entry_accesses": [
                r.to_dict()
                for r in self.access_log
                if r.kind != "denied"
                and r.store_offset is not None
                and r.store_offset > self.store_bound
            ],
            "stale_accesses": [
                r.to_dict()
                for r in self.access_log
                if r.offset is not None
                and r.offset < self.context_cutoff - self.lookback
            ],
            "accesses": [r.to_dict() for r in self.access_log],
        }

    def describe(self) -> str:
        lo, hi = self.result_window
        store = "charttime+storetime" if self.enforce_storetime else "charttime only"
        return (
            f"boundary={self.mode} | t=0 is ICU admission ({self.intime}) | "
            f"known at handover: up to {format_span(self.context_cutoff)} after "
            f"admission (looking back {'over the whole admission' if self.lookback >= WHOLE_ADMISSION_MINUTES else format_span(self.lookback)}) | ordered results "
            f"resolve within {format_span(self.result_horizon)} | admission assessment "
            f"stored within {format_span(self.assessment_grace)} | admissible window "
            f"{format_span(lo)} to {format_span(hi)} | "
            f"enforced on {store}"
        )


# --------------------------------------------------------------------------
# Selection helpers
# --------------------------------------------------------------------------


def earliest_admissible(
    frame: pd.DataFrame,
    time_col: str,
    clock: StayClock,
    store_col: Optional[str] = None,
) -> Optional[pd.Series]:
    """The value a clinician ordering now would get back first.

    Preference order: a result that already existed at handover (offset <= cutoff) is what the team hands over,
    so the most recent of those wins.  Only if there is none
    does an ordered assay resolve forward, and then the *earliest* result inside
    the horizon is taken - never a later, more informative one.

    The returned Series carries ``_offset`` and ``_store_offset``.
    """
    if frame is None or frame.empty:
        return None
    working = frame.copy()
    working["_offset"] = clock.offsets(working[time_col])
    if store_col and store_col in working.columns:
        working["_store_offset"] = clock.offsets(working[store_col])
    else:
        working["_store_offset"] = pd.NA
    working = working.dropna(subset=["_offset"])
    if working.empty:
        return None

    if clock.enforce_storetime and store_col and store_col in frame.columns:
        store = pd.to_numeric(working["_store_offset"], errors="coerce")
        limit = clock.context_cutoff + clock.assessment_grace
        working = working[store.isna() | (store <= limit)]
        if working.empty:
            return None

    lo_ctx, hi_ctx = clock.context_window
    prior = working[working["_offset"].between(lo_ctx, hi_ctx)]
    if not prior.empty:
        return prior.sort_values("_offset", ascending=False).iloc[0]

    _, hi_res = clock.result_window
    ahead = working[(working["_offset"] > hi_ctx) & (working["_offset"] <= hi_res)]
    if not ahead.empty:
        return ahead.sort_values("_offset", ascending=True).iloc[0]

    return None


def format_span(minutes: Optional[float]) -> str:
    """A duration a person reads without doing arithmetic: "4 h", "3 h 54 min".

    2026-09-16: a reader should not have to convert 240 min in their head.
    """
    if minutes is None or pd.isna(minutes):
        return "unknown"
    minutes = int(round(minutes))
    sign = "-" if minutes < 0 else ""
    hours, rest = divmod(abs(minutes), 60)
    if hours and rest:
        return f"{sign}{hours} h {rest} min"
    if hours:
        return f"{sign}{hours} h"
    return f"{sign}{rest} min"


def format_offset(offset: Optional[float]) -> str:
    """Render an offset the way a handover would say it aloud."""
    if offset is None or pd.isna(offset):
        return "time unknown"
    offset = int(offset)
    hours, minutes = divmod(abs(offset), 60)
    parts = []
    if hours:
        parts.append(f"{hours} h")
    if minutes or not hours:
        parts.append(f"{minutes} min")
    span = " ".join(parts)
    if offset < 0:
        return f"{span} before ICU admission"
    if offset == 0:
        return "at ICU admission"
    return f"{span} after ICU admission"


#: Minutes before ICU admission a tasked run may reach back for, on top of the
#: task window itself. Covers the emergency-department stay, which is where the
#: only note many patients have at t=4 h was written.
#: 48 h since status-v18 (2026-11-27, information parity): the Oracle's labs reach back 48 h before the unit door.
#: Since 2026-12-07 the floor of laboratory results (mimic_fetch._lab_rows) and of the monitor record search
#: (mimic_waveforms) only; every other source is read for the whole admission (``WHOLE_ADMISSION_MINUTES``).
PRE_ICU_LOOKBACK_MINUTES = 2880

#: The tasked clock's lookback since 2026-12-07: no floor (about 19 years). The agent reads the record back to
#: the hospital admission, like the Oracle, which reads notes, medication orders, cultures and services of the whole
#: admission and only its labs from 48 h before the unit door. Every frame a tool reads belongs to this admission or
#: this ICU stay (mimic_source.MimicStay), so no floor means back to the start of the admission. Until then 48 h
#: held for every source: 4 of 20 validation patients lost 240 records the Oracle reads (201 orders, 24 ECG,
#: radiology and echo reports, 9 services, 6 cultures).
WHOLE_ADMISSION_MINUTES = 10 ** 7


def tasked_clock(icustay_id: int, intime, cutoff: int, *, mode: str, grace: int,
                 enforce_storetime: bool = True) -> "StayClock":
    """The boundary a tasked or status run reads behind (see ``run_mimic.run_case``):
    the window end is the prediction time, a result that resolves after it is a
    future observation, and the record reaches back to the start of the hospital admission (since 2026-12-07; labs
    to 48 h before the unit, mimic_fetch._lab_rows).
    The physician console builds its clock here too, so both read the same record.
    """
    return StayClock(icustay_id=icustay_id, intime=intime, mode=mode,
                     context_cutoff=cutoff, enforce_storetime=enforce_storetime,
                     result_horizon=0, assessment_grace=grace,
                     lookback=cutoff + WHOLE_ADMISSION_MINUTES)
