"""
The bedside monitor channel: MIMIC-III Waveform Database Matched Subset numerics.

Why this exists
---------------
MIMIC-III's clinical database has no monitor feed: ``CHARTEVENTS`` is the
nursing flowsheet, charted roughly hourly. What happens between two entries -
a dip in blood pressure, a run of tachycardia - is only on the bedside monitor.

It is recoverable, from a separate PhysioNet database.  The **MIMIC-III
Waveform Database Matched Subset** contains, for a subset of MIMIC-III
patients, ``numerics`` records: quasi-continuous vital-sign trends recorded
straight off the bedside monitor, time-aligned to the same date shift as the
clinical database.  Alignment is therefore a plain timestamp comparison against
``ICUSTAYS.intime`` - no matching heuristic is required, and the port verifies
it per record rather than assuming it.

Three facts about the matched subset that shape this module
----------------------------------------------------------
1.  **It is open access** (ODbL), unlike the clinical database.  No credential
    is needed for the waveforms even where one is needed for the notes.

2.  **The sampling period is one second or one minute, not five.**  Records
    carry either ``fs = 1`` (one sample per second) or
    ``fs = 0.016666...`` (one per minute). There is no five-minute numerics
    product in MIMIC-III.

3.  **Coverage is partial and must be measured, not assumed.**  The subset
    covers 10,282 of MIMIC-III's ~46,000 patients.  On the demo cohort the
    measured intersection is 19 of 100 patients and 37 numerics records,
    covering 22 of the 136 ICU stays - and 16 of those records begin within 90
    minutes of a unit door, which is the case that matters for a forecast made
    at admission.  The whole set is 136 MB.  ``tools/fetch_waveforms.py``
    reproduces those numbers.

4.  **An unconnected channel reads as zero, not as missing.**  In one record
    nine of sixteen signals are unconnected and arrive as a flat 0.
    :data:`SIGNAL_VALID_RANGES` discards them, because a served arterial
    pressure of 0 mmHg is worse than a gap: it is a plausible-looking
    catastrophe that never happened.

Fetching
--------
The full subset is 2.4 TB; a single numerics record is 0.1-3 MB.  So records
are fetched individually and cached under ``MIMIC3_WFDB_DIR`` with the same
``pXX/pXXNNNN/`` layout PhysioNet uses.  Reading needs the ``wfdb`` package;
without it this module degrades to reporting that the channel is unavailable,
in the same way the note tools degrade on the demo - it never fabricates a
trend and never lets an absence read as a flat line.
"""

from __future__ import annotations

import functools
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from mimic_clock import PRE_ICU_LOOKBACK_MINUTES, StayClock
from paths import MIMIC3_WFDB_BASE_URL, MIMIC3_WFDB_DIR

#: Signal names in the numerics records, mapped onto the concept vocabulary the
#: rest of the port uses.  The monitor's names are terse and era-dependent
#: ("ABPSys" vs "ART BP Systolic"), so matching is on a normalised key.
SIGNAL_ALIASES: dict[str, str] = {
    "hr": "Heart rate",
    "pulse": "Pulse rate",
    "abpsys": "Systolic blood pressure (arterial)",
    "artbpsystolic": "Systolic blood pressure (arterial)",
    "abpdias": "Diastolic blood pressure (arterial)",
    "artbpdiastolic": "Diastolic blood pressure (arterial)",
    "abpmean": "Mean arterial pressure (arterial)",
    "artbpmean": "Mean arterial pressure (arterial)",
    "nbpsys": "Systolic blood pressure (non-invasive)",
    "nbpdias": "Diastolic blood pressure (non-invasive)",
    "nbpmean": "Mean arterial pressure (non-invasive)",
    "resp": "Respiratory rate",
    "spo2": "Oxygen saturation",
    "cvp": "Central venous pressure",
    "papsys": "Pulmonary artery systolic pressure",
    "papdias": "Pulmonary artery diastolic pressure",
    "papmean": "Pulmonary artery mean pressure",
    "pawp": "Pulmonary artery wedge pressure",
    "co": "Cardiac output",
    "temp": "Temperature",
}

#: Signals that are ECG morphology or device status rather than vital signs.
#: Serving them would bury the trend the agent is meant to read.
SIGNAL_EXCLUDE_PREFIXES = ("st", "rhythmstatus", "ectopicstatus", "ectopiccount", "pvcrate")
#: Excluded even when the ECG analysis is asked for: opaque Philips status codes with no
#: published codebook - a number nobody, human or model, can read.
SIGNAL_ALWAYS_EXCLUDED = ("rhythmstatus", "ectopicstatus")
#: The monitor's ECG analysis, in reading order (normalised-name prefixes): ST deviation
#: per lead first, then rhythm irregularity, then ectopy, then signal quality. Served since
#: 2026-09-23 - the Oracle-trained LightGBM reads these and the agent did not.
ECG_ANALYSIS_ORDER = ("st", "hrvariability", "irregularhrpercent", "pnn50percent",
                      "pvccount", "pvcrate", "pvcruncount", "pvcpaircount", "ronpt",
                      "ectopiccount", "svpbcount", "svpbruncount", "bigeminypercent",
                      "trigeminypercent", "pacedbeatpercent", "poorsignal")


def is_vital_signal(label: str) -> bool:
    """A vital sign proper (the SIGNAL_PRIORITY list), as opposed to ECG analysis."""
    return label in SIGNAL_PRIORITY

#: Physiologically possible ranges, by canonical label.
#:
#: Necessary because an unconnected monitor channel does not read as missing -
#: it reads as **zero**.  One record carries sixteen signals of which
#: nine are unconnected, and without this every one of them arrives as a
#: perfectly flat arterial pressure of 0 mmHg, a cardiac output of 0 L/min and a
#: pulmonary artery wedge pressure of 0. That is worse than missing data: it is
#: a plausible-looking catastrophe that never happened.
SIGNAL_VALID_RANGES: dict[str, tuple[float, float]] = {
    "Heart rate": (10, 300),
    "Pulse rate": (10, 300),
    "Systolic blood pressure (arterial)": (10, 300),
    "Diastolic blood pressure (arterial)": (5, 200),
    "Mean arterial pressure (arterial)": (5, 250),
    "Systolic blood pressure (non-invasive)": (10, 300),
    "Diastolic blood pressure (non-invasive)": (5, 200),
    "Mean arterial pressure (non-invasive)": (5, 250),
    "Respiratory rate": (1, 80),
    "Oxygen saturation": (20, 100),
    "Central venous pressure": (-5, 60),
    "Pulmonary artery systolic pressure": (2, 120),
    "Pulmonary artery diastolic pressure": (1, 80),
    "Pulmonary artery mean pressure": (1, 90),
    "Pulmonary artery wedge pressure": (1, 60),
    "Cardiac output": (0.5, 20),
    "Temperature": (20, 45),
}

#: Display order.  A numerics record can carry fifty channels; a table fifty
#: columns wide is unreadable, and the agent needs the four that decide a
#: forecast before it needs the pulmonary artery trace.
SIGNAL_PRIORITY: tuple[str, ...] = (
    "Heart rate",
    "Mean arterial pressure (arterial)",
    "Systolic blood pressure (arterial)",
    "Diastolic blood pressure (arterial)",
    "Mean arterial pressure (non-invasive)",
    "Systolic blood pressure (non-invasive)",
    "Diastolic blood pressure (non-invasive)",
    "Oxygen saturation",
    "Respiratory rate",
    "Pulse rate",
    "Central venous pressure",
    "Temperature",
    "Cardiac output",
)


def _normalise_signal(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def _record_dir(subject_id: int) -> str:
    padded = f"{int(subject_id):06d}"
    return f"p{padded[:2]}/p{padded}"


# --------------------------------------------------------------------------
# Record discovery
# --------------------------------------------------------------------------


@dataclass
class NumericsRecord:
    """One numerics record's header, before any samples are read."""

    name: str
    subject_id: int
    start: pd.Timestamp
    sampling_hz: float
    n_samples: int
    signals: tuple[str, ...]

    @property
    def period_seconds(self) -> float:
        return 1.0 / self.sampling_hz

    @property
    def duration_hours(self) -> float:
        return self.n_samples / self.sampling_hz / 3600.0

    @property
    def end(self) -> pd.Timestamp:
        return self.start + pd.Timedelta(hours=self.duration_hours)

    def overlap_hours(self, start: pd.Timestamp, end: pd.Timestamp) -> float:
        lo = max(self.start, pd.Timestamp(start))
        hi = min(self.end, pd.Timestamp(end))
        return max((hi - lo).total_seconds() / 3600.0, 0.0)

    def to_dict(self) -> dict:
        return {
            "record": self.name,
            "subject_id": self.subject_id,
            "start": str(self.start),
            "period_seconds": round(self.period_seconds, 3),
            "duration_hours": round(self.duration_hours, 2),
            "n_signals": len(self.signals),
            "signals": list(self.signals),
        }


def _cache_path(subject_id: int, filename: str) -> Path:
    return Path(MIMIC3_WFDB_DIR) / _record_dir(subject_id) / filename


def _read_or_fetch(subject_id: int, filename: str, timeout: int = 60) -> Optional[bytes]:
    """Local cache first, then PhysioNet.  Returns ``None`` if neither has it."""
    local = _cache_path(subject_id, filename)
    if local.exists():
        return local.read_bytes()
    url = f"{MIMIC3_WFDB_BASE_URL.rstrip('/')}/{_record_dir(subject_id)}/{filename}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(payload)
    return payload


def parse_header(text: str, subject_id: int) -> Optional[NumericsRecord]:
    """Parse a WFDB header without importing ``wfdb``.

    The header is one line of record metadata followed by one line per signal;
    parsing it here means record *discovery* - which is all that is needed to
    answer "does this stay have monitor data" - works with no extra dependency.
    Reading the samples still needs ``wfdb``.
    """
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        return None
    head = lines[0].split()
    if len(head) < 4:
        return None
    name = head[0]
    try:
        n_signals = int(head[1])
        # Sampling frequency may be written as "0.0166666666667/125" - the
        # numerics rate over the parent waveform's rate.
        sampling_hz = float(head[2].split("/")[0])
        n_samples = int(head[3])
    except ValueError:
        return None

    start = pd.NaT
    if len(head) >= 6:
        stamp = f"{head[5]} {head[4].split('.')[0]}"
        start = pd.to_datetime(stamp, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    if pd.isna(start):
        return None

    signals = []
    for line in lines[1 : n_signals + 1]:
        parts = line.split(None, 8)
        signals.append(parts[-1].strip() if parts else "")
    return NumericsRecord(
        name=name,
        subject_id=subject_id,
        start=start,
        sampling_hz=sampling_hz,
        n_samples=n_samples,
        signals=tuple(signals),
    )


@functools.lru_cache(maxsize=1)
def _mirror_numerics_index() -> dict[int, tuple[str, ...]]:
    """subject_id -> numerics record names, from the mirror's ``RECORDS-numerics``.

    A mirror filled by pulling numerics records by name has this top-level
    index but, for most patients, no per-patient ``RECORDS`` file: 4,908 of the
    5,198 local patient folders on 2026-09-15. Without it every such patient
    went to PhysioNet for its record names, and when that request failed a
    record sitting on disk was reported as missing.
    """
    path = Path(MIMIC3_WFDB_DIR) / "RECORDS-numerics"
    if not path.exists():
        return {}
    index: dict[int, list[str]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().strip("/").split("/")
        if len(parts) != 3 or not parts[1][1:].isdigit():
            continue
        index.setdefault(int(parts[1][1:]), []).append(parts[2])
    return {subject: tuple(names) for subject, names in index.items()}


def records_for_subject(subject_id: int) -> list[NumericsRecord]:
    """Every numerics record PhysioNet holds for one MIMIC-III patient.

    Record names come from the patient's own ``RECORDS`` file if it is on disk,
    else from the mirror's top-level ``RECORDS-numerics`` (authoritative: a
    patient missing from it has no numerics), and only without either index
    from PhysioNet. Numerics records are the names ending in ``n``.
    """
    index = _mirror_numerics_index()
    if _cache_path(subject_id, "RECORDS").exists() or not index:
        payload = _read_or_fetch(subject_id, "RECORDS")
        if payload is None:
            return []
        names = [line.strip() for line in payload.decode("utf-8", "replace").splitlines()]
    else:
        names = list(index.get(subject_id, ()))
    out: list[NumericsRecord] = []
    for name in names:
        if not name.endswith("n"):
            continue
        header = _read_or_fetch(subject_id, f"{name}.hea")
        if header is None:
            continue
        record = parse_header(header.decode("utf-8", "replace"), subject_id)
        if record is not None:
            out.append(record)
    return out


def records_for_stay(stay, clock: StayClock, pad_hours: float = 6.0) -> list[NumericsRecord]:
    """Records overlapping this ICU stay's admissible window.

    ``pad_hours`` extends the search back before the unit door, because the
    monitor is often already recording while the patient is in the emergency
    department or on the way up - which is precisely the pre-admission
    trajectory the flowsheet cannot give.
    """
    # Records are the patient's, not the admission's: the search keeps the 48 h floor although the clock reads the
    # whole admission since 2026-12-07, so it never reaches a record of an earlier admission.
    window_start = clock.wall_clock(max(clock.context_cutoff - clock.lookback, -PRE_ICU_LOOKBACK_MINUTES)) - pd.Timedelta(
        hours=pad_hours
    )
    window_end = clock.wall_clock(clock.result_window[1])
    return [
        record
        for record in records_for_subject(stay.subject_id)
        if record.overlap_hours(window_start, window_end) > 0
    ]


# --------------------------------------------------------------------------
# Reading samples
# --------------------------------------------------------------------------


def _wfdb():
    try:
        import wfdb  # noqa: PLC0415
    except ImportError:
        return None
    return wfdb


def fetch_waveform_series(
    stay,
    clock: StayClock,
    every_minutes: int = 5,
    signals: Optional[Iterable[str]] = None,
    include_ecg: bool = False,
) -> dict:
    """The monitor trend inside the information boundary.

    Returns the same payload shape as :func:`mimic_fetch.fetch_vital_series`, so
    the renderer and the array export treat the two channels alike and a
    downstream model can be handed either without a branch.

    The boundary is applied to the *samples*, not to the record: a record
    spanning the whole stay is truncated at the cutoff, and every served sample
    is inside the window by construction.  One access is logged per signal
    rather than per sample - logging 76,000 accesses for one tool call would
    make the audit unreadable without making it more informative.
    """
    every = max(int(every_minutes), 1)
    candidates = records_for_stay(stay, clock)
    if not candidates:
        clock.record("MonitorTrend", "waveform numerics", None, "denied")
        return {
            "available": False,
            "reason": (
                "No MIMIC-III waveform numerics record exists for this patient, "
                "or none overlaps the admissible window. The matched subset "
                "covers 10,282 of MIMIC-III's patients; most stays have no "
                "monitor record at all. This is a gap in the recording, not a "
                "statement that the monitor showed nothing."
            ),
        }

    wfdb = _wfdb()
    if wfdb is None:
        clock.record("MonitorTrend", "waveform numerics", None, "denied")
        return {
            "available": False,
            "reason": (
                "A monitor record exists for this patient "
                f"({candidates[0].name}) but the `wfdb` package is not "
                "installed, so its samples cannot be read. Install the "
                "`waveforms` extra to enable this channel."
            ),
            "records_found": [record.to_dict() for record in candidates],
        }

    # Prefer the record that covers most of the admissible window; ties go to
    # the denser sampling, because a one-second record is strictly more
    # informative than a one-minute one over the same span.
    window_start = clock.wall_clock(max(clock.context_cutoff - clock.lookback, -PRE_ICU_LOOKBACK_MINUTES))
    window_end = clock.wall_clock(clock.result_window[1])
    record = max(
        candidates,
        key=lambda r: (r.overlap_hours(window_start, window_end), r.sampling_hz),
    )

    directory = Path(MIMIC3_WFDB_DIR) / _record_dir(stay.subject_id)
    for suffix in (".hea",):
        if not (directory / f"{record.name}{suffix}").exists():
            _read_or_fetch(stay.subject_id, f"{record.name}{suffix}")
    # The .dat filename is named inside the header, not after the record.
    header_text = (directory / f"{record.name}.hea").read_text(encoding="utf-8", errors="replace")
    data_files = {
        line.split()[0] for line in header_text.splitlines()[1:] if line.strip() and not line.startswith("#")
    }
    for data_file in data_files:
        if not (directory / data_file).exists():
            if _read_or_fetch(stay.subject_id, data_file) is None:
                clock.record("MonitorTrend", record.name, None, "denied")
                return {
                    "available": False,
                    "reason": (
                        f"Monitor record {record.name} is listed for this patient "
                        "but its samples could not be fetched from PhysioNet."
                    ),
                    "records_found": [r.to_dict() for r in candidates],
                }

    try:
        read = wfdb.rdrecord(str(directory / record.name))
    except Exception as exc:  # noqa: BLE001 - surfaced, not raised
        clock.record("MonitorTrend", record.name, None, "denied")
        return {
            "available": False,
            "reason": f"Monitor record {record.name} could not be read: {exc}",
        }

    values = np.asarray(read.p_signal, dtype=float)
    names = list(read.sig_name)
    offsets = (
        (record.start - clock.intime).total_seconds() / 60.0
        + np.arange(values.shape[0]) / record.sampling_hz / 60.0
    )

    lo, hi = clock.result_window
    lo = max(lo, -PRE_ICU_LOOKBACK_MINUTES)          # the 48 h floor, as the record search (2026-12-07)
    inside = (offsets >= lo) & (offsets <= hi)
    if not inside.any():
        clock.record("MonitorTrend", record.name, None, "denied")
        return {
            "available": True,
            "record": record.name,
            "series": {},
            "grid": [],
            "reason": "The record does not overlap the admissible window.",
        }
    values, offsets = values[inside], offsets[inside]

    wanted = None if signals is None else {_normalise_signal(s) for s in signals}
    buckets = (offsets // every).astype(int) * every
    grid = sorted(set(buckets.tolist()))
    index = {t: i for i, t in enumerate(grid)}

    series: dict[str, dict] = {}
    for column, raw_name in enumerate(names):
        key = _normalise_signal(raw_name)
        excluded = SIGNAL_ALWAYS_EXCLUDED if include_ecg else SIGNAL_EXCLUDE_PREFIXES
        if any(key.startswith(prefix) for prefix in excluded):
            continue
        if wanted is not None and key not in wanted:
            continue
        label = SIGNAL_ALIASES.get(key, str(raw_name))
        column_values = values[:, column].astype(float).copy()
        if np.all(np.isnan(column_values)):
            continue

        # An unconnected channel reads as zero, not as missing. Anything outside
        # the physiological range is discarded before binning, so a disconnected
        # arterial line does not become a flat pressure of 0 mmHg.
        low, high = SIGNAL_VALID_RANGES.get(label, (None, None))
        if low is not None:
            column_values[(column_values < low) | (column_values > high)] = np.nan
            if np.all(np.isnan(column_values)):
                continue

        binned: list[Optional[float]] = [None] * len(grid)
        frame = pd.DataFrame({"bucket": buckets, "value": column_values}).dropna()
        if frame.empty:
            continue
        for bucket, value in frame.groupby("bucket")["value"].median().items():
            binned[index[int(bucket)]] = round(float(value), 2)
        unit = ""
        if getattr(read, "units", None) and column < len(read.units):
            unit = str(read.units[column] or "")
        series[label] = {"unit": unit, "values": binned}
        clock.record(
            "MonitorTrend", label, int(offsets.max()),
            "context" if offsets.max() <= clock.context_cutoff else "result",
        )

    dropped = [
        SIGNAL_ALIASES.get(_normalise_signal(n), str(n))
        for n in names
        if SIGNAL_ALIASES.get(_normalise_signal(n), str(n)) not in series
        and not any(_normalise_signal(n).startswith(p)
                    for p in (SIGNAL_ALWAYS_EXCLUDED if include_ecg else SIGNAL_EXCLUDE_PREFIXES))
    ]

    return {
        "available": True,
        "record": record.name,
        "native_period_seconds": round(record.period_seconds, 3),
        "record_start_vs_icu_admission_minutes": round(
            (record.start - clock.intime).total_seconds() / 60.0, 1
        ),
        "every_minutes": every,
        "grid": [int(g) for g in grid],
        "series": series,
        "channels_dropped": dropped,
        "source": "MIMIC-III Waveform Database Matched Subset (numerics)",
        "other_records_for_patient": [
            r.to_dict() for r in candidates if r.name != record.name
        ],
    }


def waveform_availability(stay, clock: StayClock) -> dict:
    """Whether this stay has a monitor record, without reading any samples.

    Cheap enough for ``ChartOverview`` to call on every case: it reads the
    patient's ``RECORDS`` index and the headers, which are a few kilobytes.
    """
    records = records_for_stay(stay, clock)
    return {
        "available": bool(records),
        "n_records": len(records),
        "records": [record.to_dict() for record in records],
        "reader_installed": _wfdb() is not None,
    }
