"""Read only the checksum-pinned PUBLIC demo. No full-release fallback."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from .annotation import VERSION, format_prompt, is_available, write_json

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
DEFAULT_DEMO = (Path.home() / "!Developing_Code/Datasets/"
                "mimic-iii-clinical-database-demo-1.4/mimic-iii-clinical-database-demo-1.4")
SOURCE_URL = "https://physionet.org/content/mimiciii-demo/1.4/"
CHECKSUM_URL = "https://physionet.org/files/mimiciii-demo/1.4/SHA256SUMS.txt"
# Published PhysioNet v1.4 checksums, verified 2026-09-17. Exact matches only.
CHECKSUMS = {
    "LICENSE.txt": "bcdfcd4f31c790e30fb645dc36414907172405897adff329ad379eed85d12017",
    "PATIENTS.csv": "f65803a46bcb88127574bfd0b70d78d4123783d05bb411e70d4c9629edd7b703",
    "ADMISSIONS.csv": "487e0b87cc81472cc2eb9ee911b3493c39e15d32e8230cec559907060c009b1c",
    "ICUSTAYS.csv": "455cd8fd014bd75d9d26ddf8cb116c77ecccee2fe35fea342801a631d94b387b",
    "CHARTEVENTS.csv": "734387d583daa9c339f9744ce6e58ed7387b99672898139c910f9aa3e40c31ec",
    "LABEVENTS.csv": "bca32a7242e739c0cbf1690270db83c10e38a27dbfa915eeb14f5a31a1e898fa",
    "INPUTEVENTS_CV.csv": "471558d62d85f6841032840c753311bed3dc8a554bf1e36003cfeceabee1928c",
    "INPUTEVENTS_MV.csv": "5d66734bef2d8511009d43dd63a76948ac2490936ec86dfe64b966b37b2f1dab",
    "OUTPUTEVENTS.csv": "f8819ce33479da16b72c4e785ada17341e22ec9217d07bd5de94f1d09429f389",
    "PROCEDUREEVENTS_MV.csv": "db0b77de1734fc36e91106edebd0d20c17b29a3cebda238d7a16687146d61b68",
    "D_ITEMS.csv": "b4642d6d278987b5fb96c790bca02058c5f070accfa58c249100bda38a608089",
    "D_LABITEMS.csv": "c573653bd06915e48a5fb5f3db01d75554350ec1a628aa91d01ef36daa4eae7f",
    "NOTEEVENTS.csv": "b696fe64cdf1026c1b4c996130c0631e6bc76f0811819887703ffdc2f8909cbb",
}


def verify_demo(path):
    for name, expected in CHECKSUMS.items():
        with (path / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Not the pinned public demo: checksum mismatch for {name}")
    return dict(CHECKSUMS)


def load_concepts():
    path = WORKSPACE / "agent/src/mimic_items.py"
    spec = importlib.util.spec_from_file_location("icu_gold_mimic_items", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def offset(value, admission):
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else round((stamp - admission).total_seconds() / 60, 3)


def clean_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 5) if math.isfinite(float(value)) else None
    return str(value)


def make_event(row, table, admission, dictionary, concept=None):
    """a reflects availability of the entire row, including interval totals/end."""
    start = "starttime" if "starttime" in row else "charttime"
    t = offset(row.get(start), admission)
    if t is None:
        return None
    stored = offset(row.get("storetime"), admission)
    end = offset(row.get("endtime"), admission)
    available = max(t, stored, end if end is not None else t) if stored is not None else None
    itemid = int(row["itemid"])
    if table == "CHARTEVENTS":
        raw = row.get("value") if concept.textual else row.get("valuenum")
        if pd.isna(raw):
            return None
        if not concept.textual:
            raw = concept.convert.get(itemid, float)(float(raw))
            if concept.valid_range and not concept.valid_range[0] <= raw <= concept.valid_range[1]:
                return None
        value, unit = clean_value(raw), concept.unit
    else:
        value = clean_value(row.get("value", row.get("amount")))
        unit = clean_value(row.get("valueuom", row.get("amountuom")))
    key = ("lab:" if table == "LABEVENTS" else "item:") + str(itemid)
    event = {"id": f'{table}:{int(row["row_id"])}', "t": t, "a": available,
             "k": key, "v": value, "u": unit}
    if end is not None:
        event["end"] = end
    if "rate" in row and not pd.isna(row["rate"]):
        event["rate"] = clean_value(row["rate"])
        event["rate_unit"] = clean_value(row.get("rateuom"))
    for column in ("statusdescription", "stopped", "flag"):
        if column in row and not pd.isna(row[column]):
            event[column] = clean_value(row[column])
    name = concept.name if concept else dictionary.get(itemid, f"unmapped item {itemid}")
    return event, key, name


def windows_for(duration):
    last = int(duration // 30) * 30
    midpoint = int((duration / 2) // 30) * 30
    ends = [30, 60, midpoint, midpoint + 30, last - 30, last]
    assert len(set(ends)) == 6 and ends == sorted(ends)
    return [{"window_id": f"w{end:05d}", "start_min": end - 30, "end_min": end} for end in ends]


def prepare(outdir: Path, demo: Path = DEFAULT_DEMO):
    hashes = verify_demo(demo)
    concepts, concept_hash = load_concepts()
    tables = {name[:-4]: pd.read_csv(demo / name, low_memory=False)
              for name in CHECKSUMS if name.endswith(".csv") and name != "CHARTEVENTS.csv"}
    stays = tables["ICUSTAYS"].copy()
    stays["intime"] = pd.to_datetime(stays.intime)
    stays["outtime"] = pd.to_datetime(stays.outtime)
    stays["duration"] = (stays.outtime - stays.intime).dt.total_seconds() / 60
    splits_path = WORKSPACE / "agent/src/raw/cohort/splits.csv"
    splits = pd.read_csv(splits_path)
    train = set(splits.loc[splits.split == "train", "subject_id"])
    # Engineering sample: distinct adult training subjects, short stays, both systems.
    stays = stays[stays.subject_id.isin(train) & stays.duration.between(12 * 60, 24 * 60)]
    patients = tables["PATIENTS"].set_index("subject_id")
    stays = stays[stays.apply(lambda r: (r.intime - pd.Timestamp(patients.loc[r.subject_id, "dob"])).days / 365.2425 >= 18, axis=1)]
    chosen = []
    for source in ["carevue", "metavision", "metavision"]:
        excluded = {r.subject_id for r in chosen}
        eligible = stays[(stays.dbsource == source) & ~stays.subject_id.isin(excluded)]
        if eligible.empty:
            raise ValueError(f"Insufficient eligible public-demo train subjects for {source}")
        chosen.append(eligible.sort_values(["subject_id", "intime"]).iloc[0])
    ids = {int(row.icustay_id) for row in chosen}
    pieces = []
    raw_chart_counts = Counter()
    for chunk in pd.read_csv(demo / "CHARTEVENTS.csv", chunksize=100000, low_memory=False):
        relevant = chunk[chunk.icustay_id.isin(ids)]
        raw_chart_counts.update(relevant.icustay_id.dropna().astype(int))
        pieces.append(relevant[relevant.itemid.isin(concepts.ITEM_TO_CONCEPT)].copy())
    tables["CHARTEVENTS"] = pd.concat(pieces, ignore_index=True)
    d_items = tables["D_ITEMS"].set_index("itemid").label.to_dict()
    d_labs = tables["D_LABITEMS"].set_index("itemid").label.to_dict()
    outdir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "version": VERSION, "source": SOURCE_URL, "source_class": "public_demo",
        "license": "ODbL-1.0", "checksum_source": CHECKSUM_URL,
        "source_directory": str(demo), "verified_source_sha256": hashes,
        "concept_map_sha256": concept_hash,
        "split_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
        "selection": "First eligible distinct adult training subjects by subject_id: one CareVue and two MetaVision; 12–24h ICU stays. No outcome selection.",
        "sampling": "Six 30-minute windows per stay: paired early/middle/late windows; selected structured context spans full stay.",
        "limitations": ["Public demo has no clinical notes", "Not a representative clinical validation cohort",
                        "Chart context is restricted to existing mapped concepts", "Labs have no release timestamp",
                        "Other modalities and final diagnoses omitted", "No LightGBM training"],
        "patients": [],
    }
    for i, stay in enumerate(chosen, 1):
        alias = f"demo_{i:02d}"
        events, dictionary, counts = [], {}, {}
        dropped = Counter()
        for table in ["CHARTEVENTS", "LABEVENTS", "INPUTEVENTS_CV", "INPUTEVENTS_MV", "OUTPUTEVENTS", "PROCEDUREEVENTS_MV"]:
            frame = tables[table]
            keyed = frame[(frame.subject_id == stay.subject_id) & (frame.hadm_id == stay.hadm_id)]
            if "icustay_id" in frame:
                keyed = keyed[keyed.icustay_id == stay.icustay_id]
            count = 0
            for row in keyed.to_dict("records"):
                if row.get("error") == 1 or row.get("iserror") == 1 or row.get("statusdescription") == "Rewritten" or row.get("cancelreason", 0) in (1, 2):
                    dropped[table + ":error_or_cancelled"] += 1
                    continue
                concept = concepts.concept_for(row["itemid"]) if table == "CHARTEVENTS" else None
                built = make_event(row, table, stay.intime, d_labs if table == "LABEVENTS" else d_items, concept)
                if built is None:
                    dropped[table + ":invalid_or_missing"] += 1
                    continue
                event, key, name = built
                minimum = -24 * 60 if table == "LABEVENTS" else 0
                if not minimum <= event["t"] < stay.duration:
                    continue
                events.append(event)
                dictionary[key] = name
                count += 1
            counts[table] = count
        events.sort(key=lambda e: (e["t"], e["id"]))
        assert len({e["id"] for e in events}) == len(events)
        patient = patients.loc[stay.subject_id]
        age = (stay.intime - pd.Timestamp(patient.dob)).days / 365.2425
        payload = {
            "version": VERSION, "source_class": "public_demo", "source_url": SOURCE_URL,
            "patient_alias": alias, "sex": patient.gender,
            "age_years": ">=90 (de-identified)" if age >= 90 else int(age),
            "care_system": stay.dbsource, "icu_duration_min_teacher_only": round(float(stay.duration), 3),
            "context_scope": "Selected chart concepts, labs (including previous 24h within same admission), inputs, outputs and procedures across entire ICU stay; no notes/outcomes/discharge diagnoses.",
            "availability_policy": "max(clinical,store,end if interval) where storetime exists; otherwise unknown. No assumed lab-release time.",
            "windows": windows_for(stay.duration), "dictionary": dictionary, "events": events,
        }
        prompt = format_prompt(payload)
        if len(prompt) > 350000:
            raise ValueError(f"{alias}: prompt too large for smoke limit; not silently truncating")
        folder = outdir / alias
        folder.mkdir()
        write_json(folder / "payload.json", payload)
        (folder / "prompt.txt").write_text(prompt)
        asof = [{**w, "known_events": sum(is_available(e, w["end_min"]) for e in events),
                 "local_events": sum(w["start_min"] <= e["t"] < w["end_min"] for e in events)}
                for w in payload["windows"]]
        write_json(folder / "availability_audit.json", asof)
        manifest["patients"].append({
            "alias": alias, "subject_id": int(stay.subject_id), "hadm_id": int(stay.hadm_id),
            "icustay_id": int(stay.icustay_id), "split": "train", "care_system": stay.dbsource,
            "duration_hours": round(float(stay.duration / 60), 3),
            "events": len(events), "source_counts": counts, "dropped_counts": dict(dropped),
            "all_chart_rows_for_stay": raw_chart_counts[int(stay.icustay_id)],
            "windows": len(payload["windows"]), "prompt_characters": len(prompt),
            "payload_sha256": hashlib.sha256((folder / "payload.json").read_bytes()).hexdigest(),
        })
    (outdir / "DATA_LICENSE.txt").write_bytes((demo / "LICENSE.txt").read_bytes())
    write_json(outdir / "manifest.json", manifest)
    return manifest
