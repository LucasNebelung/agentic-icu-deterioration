"""
The handover packet: what the agent is told before it reads anything.

Each run opens with it, as a clinician taking over a patient would be told: who the patient is, why they came in,
how long they were in hospital before the ICU, the clock time of ICU admission, and what the chart holds at this
moment. Nobody is on the line in this agent: it reads the record through its tools and talks to no one.
The simulated patient and the referring emergency physician of the earlier ports, and the chart-derived check of
whether the patient could give a history, were removed on 2026-12-03.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

import config
import mimic_fetch as fetch
import mimic_waveforms as waveforms
from mimic_clock import StayClock, format_span

# --------------------------------------------------------------------------
# The packet
# --------------------------------------------------------------------------


@dataclass
class HandoffPacket:
    """What the intensivist is told before doing anything.

    Thin on purpose: demographics, where the patient came from, why they are
    coming, how they look right now, and what is already running.  History, examination, laboratory results, cultures and imaging
    are *not* in it - the receiving physician reads those, which is what keeps
    the task agentic rather than a single-shot summary of a pre-assembled
    packet.

    What the packet does carry, since 2026-09-16, is the *inventory*: how many
    rows each domain holds at this moment, which domains are empty, and whether
    a bedside monitor covers this stay.  It is in the initial
    information because knowing that a chart holds forty laboratory results and
    four notes is orientation, not evidence - it costs a call to learn and
    changes which call is worth making.
    """

    icustay_id: int
    age: Optional[int]
    age_masked: bool
    sex: Optional[str]
    care_unit: Optional[str]
    admit_source: Optional[str]
    referral_reason: Optional[str]
    pre_icu_minutes: Optional[int]
    ed_minutes: Optional[int]
    source_system: Optional[str]
    vitals: dict = field(default_factory=dict)
    therapy: dict = field(default_factory=dict)
    #: ``fetch_chart_overview``: rows per domain, structural gaps, analytes.
    inventory: dict = field(default_factory=dict)
    #: ``waveforms.waveform_availability``, or empty when the channel is off.
    monitor: dict = field(default_factory=dict)
    boundary: str = ""
    #: Minutes from ICU admission at which this packet was cut. Zero is a
    #: handover at the unit door; anything else is a bedside review some hours
    #: in, and calling that a handover misdescribes the whole packet - the
    #: "observations at handover" would be four hours of trajectory.
    cutoff_minutes: int = 0
    #: The discharge letter's Chief Complaint (``fetch.chief_complaint``) - the
    #: only line of the letter the agent reads.
    chief_complaint: Optional[str] = None
    #: ICU admission as clock time of day (hh:mm); MIMIC shifts dates but keeps the time of day. Since status-v18
    #: (2026-11-27, information parity): the Oracle's payload and the LightGBM time-of-day features have it too.
    admission_clock: Optional[str] = None

    def summary_line(self) -> str:
        if self.age is None:
            who = f"patient of unknown age ({self.sex or 'sex not recorded'})"
        elif self.age_masked:
            who = f"patient over 89 ({self.sex or 'sex not recorded'})"
        else:
            who = f"{self.age}-year-old {self.sex or 'patient'}"
        return f"{who} arriving in the {self.care_unit or 'ICU'} from {self.admit_source or 'the hospital'}"

    def _moment(self) -> str:
        """How to name the moment this packet describes."""
        if not self.cutoff_minutes:
            return "at ICU admission"
        hours, minutes = divmod(int(self.cutoff_minutes), 60)
        span = f"{hours} h" + (f" {minutes} min" if minutes else "")
        return f"{span} into this ICU stay"

    def _patient_lines(self) -> list[str]:
        """Who the patient is and why they came in.

        Back in the text since 2026-09-24: the physician is shown these
        facts at the top of every case - the ICU Gold validation card, the chips
        on the human console's case card - so the agent must start from them
        too, not only find them if it happens to call Background. Same fields,
        same words as the card.
        """
        sex = {"F": "woman", "M": "man"}.get(str(self.sex or "").upper(), "patient")
        who = (sex if self.age is None else f"{sex} over 89" if self.age_masked
               else f"{self.age}-year-old {sex}")
        lines = [f"- {who[0].upper()}{who[1:]}, {self.care_unit or 'ICU'}."]
        reason = []
        if self.chief_complaint:
            reason.append(f"Admitted with: {self.chief_complaint}.")
        if self.referral_reason:
            reason.append(f"Admission diagnosis: {self.referral_reason}.")
        if reason:
            lines.append("- " + " ".join(reason))
        # Under five minutes the admission was recorded on arrival in the unit.
        if self.pre_icu_minutes is not None and self.pre_icu_minutes >= 5:
            lines.append(f"- In hospital {format_span(self.pre_icu_minutes)} before the ICU.")
        if self.admission_clock:
            lines.append(f"- ICU admission at {self.admission_clock} (clock time).")
        return lines

    def as_text(self, patient: bool = True) -> str:
        """The opening card: what moment this is, and what the chart holds.

        Trimmed to that on 2026-09-16. It used to repeat the demographics and the
        admission reason that the card already prints as chips, then list every
        observation and every running drug - the two things ``Vitals`` and
        ``CurrentTherapy`` return on one click each, in a better form. Reading
        them twice cost half a screen and made the reader scroll past the
        inventory, which is the one thing here that is not a click away.

        What stays: the moment, the patient (``patient=False`` leaves it to a
        caller that shows it itself, as the human console's chips do) and the
        inventory. The warning that a patient cannot give a history left with the
        simulated patient (2026-12-03).
        """
        at_door = not self.cutoff_minutes
        heading = ("**Handover at ICU admission**" if at_door
                   else f"**Bedside review, {self._moment()}**")
        lines = [heading, ""]
        if patient:
            lines += self._patient_lines()
        lines += self._inventory_lines()

        lines += ["", "Nothing has been worked up. Read what you need."]
        return "\n".join(lines)

    def _inventory_lines(self) -> list[str]:
        """What the chart holds at this moment, as one point.

        Named after the tool that reads each domain, so this line and the row of
        buttons under it say the same words.
        """
        inventory = self.inventory or {}
        domains = inventory.get("domains") or []
        held = [d for d in domains if d.get("rows_in_window")]
        if not held and not self.monitor:
            return []
        counts = ", ".join(f"{d['domain']} {d['rows_in_window']}" for d in held)
        empty = [d["domain"] for d in domains if not d.get("rows_in_window")]
        monitor = self.monitor or {}
        if monitor.get("available"):
            n_records = int(monitor.get("n_records") or 1)
            tail = (" A bedside monitor covers this stay; Vitals reads it."
                    if n_records == 1 else
                    f" {n_records} bedside monitor records cover this stay; Vitals reads them.")
        elif monitor:
            tail = (" No bedside monitor record covers this stay, which is a gap in "
                    "the recording rather than an absence of monitoring.")
        else:
            tail = ""
        line = f"- In the chart at this moment: {counts or 'nothing yet'}."
        if empty:
            line += f" Nothing yet in: {', '.join(empty)}."
        lines = [line + tail]
        for gap in inventory.get("structural_gaps") or []:
            lines.append(f"- {gap}")
        return lines

    def to_dict(self) -> dict:
        return {
            "icustay_id": self.icustay_id,
            "age": self.age,
            "age_masked": self.age_masked,
            "sex": self.sex,
            "care_unit": self.care_unit,
            "admit_source": self.admit_source,
            "referral_reason": self.referral_reason,
            "chief_complaint": self.chief_complaint,
            "pre_icu_minutes": self.pre_icu_minutes,
            "ed_minutes": self.ed_minutes,
            "source_system": self.source_system,
            "vitals": self.vitals,
            "therapy": self.therapy,
            "inventory": self.inventory,
            "monitor": self.monitor,
            "boundary": self.boundary,
        }


def build_handoff(stay, clock: StayClock) -> HandoffPacket:
    """Assemble the handover packet for one stay under one boundary.

    Vitals and therapy are read through ``clock.context_only()``: the handover
    describes the patient at the moment of transfer, so the forward horizon
    that lets an *ordered* result resolve does not apply here.  Without it a
    permissive run would put a blood pressure measured two hours into the ICU
    stay into the handover.
    """
    at_handover = clock.context_only()
    monitor: dict = {}
    if config.WAVEFORMS_ENABLED:
        try:
            monitor = waveforms.waveform_availability(stay, clock)
        except Exception:  # noqa: BLE001 - a network failure must not fail the packet
            monitor = {}
    return HandoffPacket(
        icustay_id=stay.icustay_id,
        age=stay.age,
        age_masked=stay.age_is_masked,
        sex=stay.sex,
        care_unit=stay.care_unit,
        admit_source=stay.admit_source,
        referral_reason=stay.referral_reason,
        pre_icu_minutes=stay.pre_icu_minutes,
        ed_minutes=stay.ed_minutes,
        source_system=stay.dbsource,
        vitals=fetch.fetch_vital_sign_results(stay, at_handover) or {},
        therapy=fetch.fetch_current_therapy(stay, at_handover),
        inventory=fetch.fetch_chart_overview(stay, clock),
        monitor=monitor,
        boundary=clock.describe(),
        cutoff_minutes=int(clock.context_cutoff),
        chief_complaint=fetch.chief_complaint(stay),
        admission_clock=pd.Timestamp(stay.intime).strftime("%H:%M") if stay.intime is not None else None,
    )
