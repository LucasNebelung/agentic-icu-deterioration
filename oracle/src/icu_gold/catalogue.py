"""Every ICU Gold run on disk, and what each patient in it was labelled with.

The runs accumulated faster than anyone could keep track of: the first three
patients were annotated four times (smoke3, realicu3, dense3_v4, and a fourth
review run), under three prompt generations and two teachers, before
batch2 and batch3 added eight more under v5. A patient's label means something
different depending on which of those it came from, so the console's patient
picker shows it - run, prompt version, teacher, date - beside the diagnosis,
and says when the same ICU stay appears in another run.

Read-only, and cheap enough to run at start-up: one manifest and one small
record per patient, plus the payload's header fields.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Optional

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def current_spec() -> dict:
    """What "latest" means: the prompt and teacher the labelling uses now."""
    from .contract import CURRENT_TEACHER, PROMPT_VERSION
    return {"prompt_version": PROMPT_VERSION, **CURRENT_TEACHER}


def is_current(prompt: Optional[str], teacher: dict, spec: dict) -> bool:
    return (prompt == spec["prompt_version"] and teacher.get("backend") == spec["backend"]
            and teacher.get("model") == spec["model"]
            and teacher.get("effort") == spec["effort"])


def _teacher(record: dict) -> dict:
    """Backend, model and effort from any generation of annotation_run.json."""
    t = record
    if not record.get("backend"):
        t = record.get("transport") or (record.get("transports") or [{}])[0]
        if isinstance(t, list):
            t = t[0] if t else {}
    return {"backend": t.get("backend"), "model": t.get("model_requested"),
            "effort": t.get("reasoning_effort"),
            "tier": t.get("service_tier_used") or t.get("service_tier_requested")}


def _teacher_text(t: dict) -> str:
    if not t.get("model"):
        return "unknown teacher"
    where = t.get("tier") or t.get("backend")
    return f"{t['model'].replace('gpt-5.6-', '')} {t.get('effort') or '?'} ({where})"


def _payload_header(path: Path) -> dict:
    """The header fields only. Payloads carry every event of the stay."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"diagnosis": data.get("admission_diagnosis_text"), "age": data.get("age_years"),
            "sex": data.get("sex"), "unit": data.get("first_care_unit"),
            "windows": len(data.get("windows") or [])}


def scan(runs_dir: Optional[Path] = None) -> list[dict]:
    runs_dir = Path(runs_dir or RUNS_DIR)
    runs, seen = [], {}
    spec = current_spec()
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        run = manifest_path.parent
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        patients, versions, teachers, dates = [], set(), set(), set()
        for entry in manifest.get("patients", []):
            folder = run / entry["alias"]
            if not (folder / "payload.json").exists():
                continue
            header = _payload_header(folder / "payload.json")
            record_path = folder / "annotation_run.json"
            labelled = next((p for p in (folder / "annotation_resolved.json",
                                         folder / "annotation.json") if p.exists()), None)
            prompt = teacher = None
            structured = {}
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                prompt = ((record.get("prompt_provenance") or {}).get("prompt_version")
                          or "pre-v4 (unversioned)")
                structured = _teacher(record)
                teacher = _teacher_text(structured)
                versions.add(prompt); teachers.add(teacher)
                dates.add(_dt.date.fromtimestamp(record_path.stat().st_mtime).isoformat())
            n_labelled = (len(json.loads(labelled.read_text(encoding="utf-8"))["windows"])
                          if labelled else 0)
            # Latest = the current prompt and teacher, and every window labelled:
            # a patient still in flight is not yet something to read.
            current = (is_current(prompt, structured, spec)
                       and 0 < n_labelled >= header["windows"])
            stay = entry.get("icustay_id")
            seen.setdefault(stay, []).append(run.name)
            patients.append({"alias": entry["alias"], "icustay_id": stay,
                             "subject_id": entry.get("subject_id"),
                             "stratum": entry.get("stratum"), **header,
                             "labelled_windows": n_labelled,
                             "prompt_version": prompt, "teacher": teacher,
                             "current": current})
        if not patients:
            continue
        selection = manifest.get("selection")
        runs.append({
            "run": run.name,
            "windows_scheme": {"all": "dense", "review": "review subsample"}.get(
                manifest.get("annotate_windows"), manifest.get("annotate_windows") or "pilot"),
            "prompt_versions": sorted(versions),
            "teachers": sorted(teachers),
            "annotated": sorted(dates)[-1] if dates else None,
            "selection": selection if isinstance(selection, str) else
                         (selection or {}).get("method"),
            "patients": patients,
        })
    for run in runs:
        for p in run["patients"]:
            p["also_in"] = [r for r in seen.get(p["icustay_id"], []) if r != run["run"]]
    return runs
