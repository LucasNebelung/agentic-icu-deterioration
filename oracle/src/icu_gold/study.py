"""Drawing the physicians' Oracle-check sets: balanced case sets, neutral aliases, controls.

``build_oracle_validation`` draws a set from labelled runs, balanced by outcome cell, and copies the chosen
patients into one run under neutral aliases (so no folder name says who died); ``extend_oracle_validation`` and
``subset_oracle_validation`` grow or cut a set; ``draw_controls`` picks deliberately wrong suggestions.

The reader study this module was written for (P vs P+A, its four crossover rows and ``build``;
2026-09-23) was dropped on 2026-11-08 and its builder archived on 2026-11-25 (archive/oracle/bin/
build_validation_study.py); git history keeps ``build`` and ``assign_rows``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import random
import shutil
from pathlib import Path

CELLS = ("D_short", "D_long", "S_short", "S_long")
#: A cell short of patients borrows from the cell with the same outcome.
SIBLING = {"D_long": "D_short", "D_short": "D_long", "S_long": "S_short", "S_short": "S_long"}
#: Copied into a set: what the console reads, and the Oracle's provenance.
FILES = ("payload.json", "annotation_resolved.json", "annotation_run.json")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spread(items: list, k: int) -> list:
    """k items at evenly spaced interior points of the list, order kept.

    The centres of k equal slices, not the ends: a patient's first labelled half
    hour often holds almost no ICU data yet, and the last one of a patient who
    died sits beside the death - the two least typical moments of a stay.
    """
    if k >= len(items):
        return list(items)
    return [items[int((i + 0.5) * len(items) / k)] for i in range(k)]


def used_stays(runs_dir: Path) -> set:
    """ICU stays already in a study or an Oracle validation set under ``runs_dir``.

    A physician must never meet a patient twice across the two tasks - reading a
    stay in hindsight for the Oracle check, then again blind in the study, would
    carry the ending into the study - so every draw leaves these out.
    """
    stays = set()
    for marker in (*runs_dir.glob("*/study.json"), *runs_dir.glob("*/oracle_validation.json")):
        manifest = marker.parent / "manifest.json"
        if manifest.exists():
            stays |= {e["icustay_id"] for e in json.loads(manifest.read_text())["patients"]
                      if e.get("role") != "practice"}
    return stays


def pool_of(runs: list[Path], exclude: frozenset = frozenset()) -> list[dict]:
    """Every patient in these runs whose windows the Oracle labelled in full."""
    pool = []
    for run in runs:
        manifest = json.loads((run / "manifest.json").read_text())
        for entry in manifest["patients"]:
            if entry.get("icustay_id") in exclude:
                continue
            folder = run / entry["alias"]
            labels = folder / "annotation_resolved.json"
            if not labels.exists():
                continue
            windows = json.loads((folder / "payload.json").read_text())["windows"]
            labelled = {w["window_id"] for w in json.loads(labels.read_text())["windows"]}
            ids = [w["window_id"] for w in sorted(windows, key=lambda w: w["end_min"])]
            if not ids or not set(ids) <= labelled:
                continue
            pool.append({"run": run, "entry": entry, "cell": entry.get("stratum"),
                         "window_ids": ids, "key": f"{run.name}/{entry['alias']}"})
    return pool


def draw_sets(pool: list[dict], per_set: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Two sets of ``per_set`` patients, each with the same mix of outcome cells.

    The target is an equal share per cell. A cell with too few patients (the test
    split has one death after a long stay) borrows from the cell with the same
    outcome, then from anywhere. Within a cell, patients alternate between the
    sets, so the two stay matched.
    """
    rng = random.Random(seed)
    by = {c: sorted((p for p in pool if p["cell"] == c), key=lambda p: p["key"]) for c in CELLS}
    for c in CELLS:
        rng.shuffle(by[c])
    total = 2 * per_set
    if total > len(pool):
        raise ValueError(f"{total} patients wanted, {len(pool)} in the pool")
    target = {c: total // len(CELLS) + (1 if i < total % len(CELLS) else 0)
              for i, c in enumerate(CELLS)}
    chosen = {c: by[c][:target[c]] for c in CELLS}
    short = sum(target[c] - len(chosen[c]) for c in CELLS)
    for c in CELLS:                      # the sibling first: same outcome
        need = target[c] - len(chosen[c])
        spare = [p for p in by[SIBLING[c]] if p not in chosen[SIBLING[c]]]
        chosen[SIBLING[c]] += spare[:need]
        short -= min(need, len(spare))
    if short > 0:                        # then any cell with patients left
        spare = [p for c in CELLS for p in by[c] if p not in chosen[c]]
        rng.shuffle(spare)
        for p in spare[:short]:
            chosen[p["cell"]].append(p)
    sets = ([], [])
    for c in CELLS:
        for p in chosen[c]:
            here = [sum(q["cell"] == c for q in s) for s in sets]
            pick = (0 if here[0] < here[1] else 1 if here[1] < here[0]
                    else 0 if len(sets[0]) < len(sets[1]) else 1 if len(sets[1]) < len(sets[0])
                    else rng.randrange(2))
            sets[pick].append(p)
    # A set one patient too long gives one back to the other, from its largest cell.
    while abs(len(sets[0]) - len(sets[1])) > 1 or len(sets[0]) > per_set:
        big, small = (0, 1) if len(sets[0]) > len(sets[1]) else (1, 0)
        sets[small].append(sets[big].pop())
    return sets


def copy_patient(out: Path, source_folder: Path, entry: dict, alias: str, role: str,
                 windows: list[str]) -> tuple[dict, tuple]:
    """Copy one patient into ``out/alias`` under its new alias; its manifest entry
    and its agent job (stay, window ends)."""
    folder = out / alias
    folder.mkdir()
    hashes = {}
    for name in FILES:
        if (source_folder / name).exists():
            shutil.copy2(source_folder / name, folder / name)
            hashes[name] = sha(folder / name)
    payload = json.loads((folder / "payload.json").read_text())
    payload["patient_alias"] = alias
    (folder / "payload.json").write_text(json.dumps(payload))
    hashes["payload.json"] = sha(folder / "payload.json")
    for name in ("annotation_resolved.json",):
        data = json.loads((folder / name).read_text())
        data["patient_alias"] = alias
        (folder / name).write_text(json.dumps(data))
        hashes[name] = sha(folder / name)
    ends = {w["window_id"]: w["end_min"] for w in payload["windows"]}
    record = {**entry, "alias": alias, "role": role,
              "source_run": source_folder.parent.name, "source_alias": entry["alias"],
              "study_window_ids": windows, "source_hashes": hashes}
    return record, (entry["icustay_id"], [ends[w] for w in windows])


def build_oracle_validation(out: Path, runs: list[Path], readers: list[str], patients: int,
                            windows_per_patient: int, seed: int) -> dict:
    """A set for physicians to check the Oracle's labels, as RealICU did.

    RealICU-Gold: every window labelled independently by at least two senior ICU
    physicians reviewing the full trajectory in hindsight, three answers
    (improving / stable / deteriorating), and a consensus; the Oracle is
    "physician-validated" by its agreement with that consensus. Here every reader
    labels every half hour of the set, blind to the Oracle, with the whole stay on
    screen. Patients balanced by outcome, none shared with any study or other set.
    """
    if out.exists():
        raise FileExistsError(f"{out} exists; a set is frozen once drawn - pick a new name")
    if patients % 2:
        raise ValueError("--patients must be even: the draw balances two halves by outcome")
    pool = pool_of(runs, frozenset(used_stays(out.parent)))
    chosen = [p for half in draw_sets(pool, patients // 2, seed) for p in half]
    out.mkdir(parents=True)
    aliases = [f"v{i:02d}" for i in range(1, len(chosen) + 1)]
    random.Random(seed + 2).shuffle(aliases)
    entries = []
    for p in chosen:
        record, _ = copy_patient(out, p["run"] / p["entry"]["alias"], p["entry"], aliases.pop(),
                                 "oracle_validation", spread(p["window_ids"], windows_per_patient))
        entries.append(record)
    entries.sort(key=lambda e: e["alias"])
    (out / "manifest.json").write_text(json.dumps(
        {"version": "icu_gold_oracle_validation_v1", "patients": entries,
         "note": "Copies of Oracle-labelled test patients under neutral aliases; "
                 "study_window_ids are the half hours the physicians label."}, indent=1))
    info = {
        "version": "icu_gold_oracle_validation_v1", "name": out.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "source_runs": [r.name for r in runs], "readers": readers,
        "patients": [e["alias"] for e in entries],
        "composition": {c: sum(e["stratum"] == c for e in entries) for c in CELLS},
        "windows_per_patient": windows_per_patient,
        "protocol": "RealICU-Gold: blind to the Oracle, the whole stay in hindsight, one of "
                    "improving / stable / deteriorating per half hour, every reader labels "
                    "every half hour; consensus by majority",
        "oracle": sorted({json.dumps(json.loads((out / e["alias"] / "annotation_run.json").read_text())
                                     .get("prompt_provenance", {}).get("prompt_version"))
                          for e in entries if (out / e["alias"] / "annotation_run.json").exists()}),
    }
    (out / "oracle_validation.json").write_text(json.dumps(info, indent=1))
    return info


def build_oracle_validation_fixed(out: Path, source: Path, source_aliases: list[str], readers: list[str],
                                  seed: int, note: str = "", sealed: str | None = None) -> dict:
    """A set of given patients with every half hour the Oracle labelled, each reader in a fixed order.

    Since 2026-12-07 the physicians check the reference labels of the 20 test patients of the Oracle
    retest, all three agent windows each, so that the check describes the windows the arms are scored on.
    P01 reads them in a seeded random order and every further reader alternately in the reverse of it,
    so each patient's place in the sitting averages out between two readers.

    The labels are copied, never read here: only which windows carry one (all must). With ``sealed``, the
    set says so; the patients' outcome cells stay out of the printout as well as the aliases.
    """
    if out.exists():
        raise FileExistsError(f"{out} exists; a set is frozen once drawn - pick a new name")
    manifest = {e["alias"]: e for e in json.loads((source / "manifest.json").read_text())["patients"]}
    missing = [a for a in source_aliases if a not in manifest]
    if missing:
        raise ValueError(f"not in {source.name}: {', '.join(missing)}")
    picked = []
    for alias in source_aliases:
        folder = source / alias
        windows = sorted(json.loads((folder / "payload.json").read_text())["windows"], key=lambda w: w["end_min"])
        ids = [w["window_id"] for w in windows]
        labelled = {w["window_id"] for w in json.loads((folder / "annotation_resolved.json").read_text())["windows"]}
        if not ids or set(ids) - labelled:
            raise ValueError(f"{source.name}/{alias}: not every window has an Oracle label")
        picked.append((alias, ids))
    out.mkdir(parents=True)
    rng = random.Random(seed)
    new = [f"v{i:02d}" for i in range(1, len(picked) + 1)]
    rng.shuffle(new)                     # a neutral alias says nothing about the source order or outcome
    entries = []
    for (alias, ids), target in zip(picked, new):
        record, _ = copy_patient(out, source / alias, manifest[alias], target, "oracle_validation", ids)
        entries.append(record)
    entries.sort(key=lambda e: e["alias"])
    patients = [e["alias"] for e in entries]
    first = list(patients)
    random.Random(f"{seed}-order").shuffle(first)
    orders = {r: (first if i % 2 == 0 else first[::-1]) for i, r in enumerate(readers)}
    (out / "manifest.json").write_text(json.dumps(
        {"version": "icu_gold_oracle_validation_v1", "patients": entries,
         "note": f"Copies of {source.name} patients under neutral aliases; study_window_ids are the half hours "
                 "the physicians label (every window the Oracle labelled)."}, indent=1))
    info = {
        "version": "icu_gold_oracle_validation_v1", "name": out.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "source_runs": [source.name], "readers": readers, "patients": patients,
        "windows_per_patient": "all labelled (agent windows)",
        "orders": orders,
        "protocol": "The Oracle's reference label of every half hour is shown as a preselected suggestion, with the "
                    "whole stay in hindsight; the physician keeps or changes it (improving / stable / deteriorating). "
                    "Every reader labels every half hour; P01 in a random order, the next reader in its reverse.",
        "oracle": sorted({json.dumps(json.loads((out / e["alias"] / "annotation_run.json").read_text())
                                     .get("prompt_provenance", {}).get("prompt_version"))
                          for e in entries if (out / e["alias"] / "annotation_run.json").exists()}),
        "note": note,
    }
    if sealed:
        info["sealed"] = sealed
    (out / "oracle_validation.json").write_text(json.dumps(info, indent=1))
    return info


def extend_oracle_validation(out: Path, base: Path, runs: list[Path], readers: list[str],
                             patients: int, seed: int) -> dict:
    """A copy of a frozen Oracle-check set with more patients (2026-11-08: 8 patients,
    the first four with the suggestion, the last four records only).

    The base set's patients come over as they are: same aliases, half hours and labels, and its
    practice patient. The new ones fill the outcome cells a fresh draw of ``patients`` would aim
    for (an equal share per cell; a cell without enough patients in the base and the pool passes
    its share to the cell with the same outcome), from stays in no study or set, with the base's
    number of half hours spread over each stay as ``build_oracle_validation`` does. Key findings
    are not copied: they are written for the new set (bin/oracle_key_findings.py).
    """
    if out.exists():
        raise FileExistsError(f"{out} exists; a set is frozen once drawn - pick a new name")
    meta = json.loads((base / "oracle_validation.json").read_text())
    have = json.loads((base / "manifest.json").read_text())["patients"]
    if patients <= len(have) or patients % 2:
        raise ValueError(f"--patients must be even and above the base's {len(have)}")
    k = meta["windows_per_patient"]
    pool = pool_of(runs, frozenset(used_stays(out.parent)))
    count = lambda c, rows, key: sum(r[key] == c for r in rows)
    target = {c: patients // len(CELLS) + (1 if i < patients % len(CELLS) else 0)
              for i, c in enumerate(CELLS)}
    for c in CELLS:
        short = target[c] - count(c, pool, "cell") - count(c, have, "stratum")
        if short > 0:
            target[c] -= short
            target[SIBLING[c]] += short
    need = {c: max(0, target[c] - count(c, have, "stratum")) for c in CELLS}
    rng = random.Random(seed)
    by = {c: sorted((p for p in pool if p["cell"] == c), key=lambda p: p["key"]) for c in CELLS}
    for c in CELLS:
        rng.shuffle(by[c])
    chosen = [p for c in CELLS for p in by[c][:need[c]]]
    spare = [p for c in CELLS for p in by[c][need[c]:]]
    rng.shuffle(spare)
    chosen += spare[:patients - len(have) - len(chosen)]     # the base over-fills a cell
    if len(have) + len(chosen) != patients:
        raise ValueError(f"{patients} patients wanted, {len(have) + len(chosen)} found")
    out.mkdir(parents=True)
    entries = []
    for e in have:
        (out / e["alias"]).mkdir()
        for name in FILES:
            if (base / e["alias"] / name).exists():
                shutil.copy2(base / e["alias"] / name, out / e["alias"] / name)
        entries.append(e)
    practice = base / "practice.json"
    if practice.exists():
        alias = json.loads(practice.read_text())["alias"]
        (out / alias).mkdir()
        for name in FILES:
            if (base / alias / name).exists():
                shutil.copy2(base / alias / name, out / alias / name)
        shutil.copy2(practice, out / "practice.json")
    aliases = [f"v{i:02d}" for i in range(len(have) + 1, patients + 1)]
    rng.shuffle(aliases)
    for p in chosen:
        record, _ = copy_patient(out, p["run"] / p["entry"]["alias"], p["entry"], aliases.pop(),
                                 "oracle_validation", spread(p["window_ids"], k))
        entries.append(record)
    entries.sort(key=lambda e: e["alias"])
    (out / "manifest.json").write_text(json.dumps(
        {"version": "icu_gold_oracle_validation_v1", "patients": entries,
         "note": f"{base.name} plus {len(chosen)} patients; copies of Oracle-labelled test patients "
                 "under neutral aliases; study_window_ids are the half hours the physicians label."},
        indent=1))
    info = {
        **{key: meta[key] for key in ("version", "protocol") if key in meta},
        "name": out.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": meta["seed"], "extends": base.name, "extend_seed": seed,
        "added": [e["alias"] for e in entries if e["alias"] not in {h["alias"] for h in have}],
        "source_runs": sorted(set(meta.get("source_runs") or []) | {r.name for r in runs}),
        "readers": readers,
        "patients": [e["alias"] for e in entries],
        "composition": {c: sum(e["stratum"] == c for e in entries) for c in CELLS},
        "windows_per_patient": k,
        "oracle": sorted({json.dumps(json.loads((out / e["alias"] / "annotation_run.json").read_text())
                                     .get("prompt_provenance", {}).get("prompt_version"))
                          for e in entries if (out / e["alias"] / "annotation_run.json").exists()}),
    }
    (out / "oracle_validation.json").write_text(json.dumps(info, indent=1))
    return info


def subset_oracle_validation(out: Path, base: Path, keep: list[str], note: str = "") -> dict:
    """A labelled Oracle-check set cut down to some of its patients (2026-11-09: six
    patients, every half hour shown with the suggestion).

    The kept patients come over unchanged - aliases, half hours, the Oracle's labels and the key
    findings - and so does the practice patient, so every answer stays comparable with the base
    set's labels and with its reruns (same aliases, same window ids). Refuses to overwrite.
    """
    if out.exists():
        raise FileExistsError(f"{out} exists; a set is frozen once drawn - pick a new name")
    meta = json.loads((base / "oracle_validation.json").read_text())
    have = {e["alias"]: e for e in json.loads((base / "manifest.json").read_text())["patients"]}
    unknown = [a for a in keep if a not in have]
    if unknown or not keep or len(set(keep)) != len(keep):
        raise ValueError(f"keep must name distinct patients of {base.name}; unknown: {unknown}")
    names = FILES + ("key_findings.json", "key_findings_run.json", "targets.json")
    out.mkdir(parents=True)
    practice = base / "practice.json"
    aliases = list(keep) + ([json.loads(practice.read_text())["alias"]] if practice.exists() else [])
    for alias in aliases:
        (out / alias).mkdir()
        for name in names:
            if (base / alias / name).exists():
                shutil.copy2(base / alias / name, out / alias / name)
    if practice.exists():
        shutil.copy2(practice, out / "practice.json")
    entries = [have[a] for a in sorted(keep)]
    dropped = sorted(set(have) - set(keep))
    (out / "manifest.json").write_text(json.dumps(
        {"version": "icu_gold_oracle_validation_v1", "patients": entries,
         "note": (f"{base.name} without {', '.join(dropped)}" if dropped else f"{base.name}, all its patients")
                 + "; patients, half hours, Oracle labels and key findings unchanged." + (f" {note}" if note else "")},
        indent=1))
    info = {
        **meta,
        "name": out.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "subset_of": base.name, "dropped": dropped,
        "patients": [e["alias"] for e in entries],
        "composition": {c: sum(e["stratum"] == c for e in entries) for c in CELLS},
    }
    if note:
        info["subset_note"] = note
    (out / "oracle_validation.json").write_text(json.dumps(info, indent=1))
    return info


#: The wrong label a control half hour suggests: the binary answer turned round, so the
#: error is the one that matters at the bedside - a deterioration called stable, or a
#: stable patient called deteriorating.
CONTROL_FLIP = {"deteriorating": "stable", "stable": "deteriorating",
                "improving": "deteriorating"}


def window_labels(run: Path) -> dict:
    """{(alias, window_id): overall label} of every patient labelled in ``run``."""
    out = {}
    for folder in sorted(p for p in run.iterdir() if p.is_dir()):
        f = folder / "annotation_resolved.json"
        if f.exists():
            for w in json.loads(f.read_text())["windows"]:
                out[(folder.name, w["window_id"])] = w["patient_status"]["label"]
    return out


def draw_blind_windows(set_dir: Path, second: Path, decoys: int = 0, seed: int = 20261214,
                       practice_windows: tuple = (), per_patient: int = 0) -> dict:
    """Half hours of an Oracle check shown without a suggestion (``--view suggestion --blind``;
    2026-12-14): where the set's Oracle and a second labeller ``second`` disagree on the
    binary label (deteriorating or not). There the physician reads the records only, with no
    answer preselected and no record the Oracle picked out, so the answer says which labeller a
    clinician sides with. ``decoys`` adds that many half hours where the two agree, drawn at
    random, so that a missing suggestion does not by itself say "disputed". ``practice_windows``
    are half hours of the practice patient shown the same way (never scored), so the physician
    has seen such a page before patient 1.

    ``second`` holds the second labeller's run of the set's source patients (manifest
    ``source_alias``). The file names half hours only - no label of either labeller - and is
    frozen once drawn.
    """
    out = set_dir / "blind.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; the blind half hours are frozen once drawn")
    own = window_labels(set_dir)
    theirs = window_labels(second)
    manifest = json.loads((set_dir / "manifest.json").read_text())
    binary = lambda label: label == "deteriorating"
    study_windows, missing = [], []
    disputed, agreed = [], []
    for e in manifest["patients"]:
        for w in e["study_window_ids"]:
            key, other = (e["alias"], w), (e.get("source_alias") or e["alias"], w)
            study_windows.append(key)
            if key not in own or other not in theirs:
                missing.append(key)
            elif binary(own[key]) != binary(theirs[other]):
                disputed.append(key)
            else:
                agreed.append(key)
    if missing:
        raise ValueError(f"{len(missing)} half hours lack a label of one labeller, e.g. {missing[:3]}")
    rng = random.Random(seed)
    if per_patient:
        # 2026-12-15: per_patient half hours of every patient
        # at random, whatever the two labellers say; which of them are disputed is worked out at the analysis
        chosen = []
        for e in manifest["patients"]:
            chosen += [(e["alias"], w) for w in rng.sample(list(e["study_window_ids"]), per_patient)]
        info = {
            "version": "icu_gold_oracle_validation_blind_v1", "set": set_dir.name,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "second_labeller_run": second.name, "seed": seed, "per_patient": per_patient,
            "rule": f"{per_patient} half hour(s) of every patient drawn at random, whatever the two labellers say; shown "
                    "without a suggestion (nothing preselected, no label, reasoning or record the Oracle picked out; "
                    "what matters here and what speaks for each answer stay)",
            "half_hours": len(study_windows), "disputed": None, "decoys": 0,
            "windows": [{"alias": a, "window_id": w, "why": "random"} for a, w in sorted(chosen)],
            "practice_windows": list(practice_windows),
        }
        out.write_text(json.dumps(info, indent=1))
        return info
    chosen_decoys = sorted(rng.sample(agreed, decoys)) if decoys else []
    info = {
        "version": "icu_gold_oracle_validation_blind_v1", "set": set_dir.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "second_labeller_run": second.name, "seed": seed,
        "rule": "half hours whose binary label (deteriorating or not) the set's Oracle and the second "
                "labeller do not share, plus `decoys` drawn at random from those they share; shown "
                "without a suggestion (records only, nothing preselected, no record the Oracle picked out)",
        "half_hours": len(study_windows), "disputed": len(disputed), "decoys": len(chosen_decoys),
        "windows": [{"alias": a, "window_id": w, "why": "disputed"} for a, w in sorted(disputed)]
                   + [{"alias": a, "window_id": w, "why": "decoy"} for a, w in chosen_decoys],
        "practice_windows": list(practice_windows),
    }
    out.write_text(json.dumps(info, indent=1))
    return info


def draw_controls(set_dir: Path, agree: list[Path], share: float, seed: int) -> dict:
    """Control half hours for an Oracle check shown with suggestions (``--view
    suggestion --controls``): there the suggested label is deliberately wrong, the
    Oracle's reasoning and records stay as they are (2026-11-02), and the
    physicians are told beforehand that some suggestions are wrong.

    Drawn only where the label is beyond dispute: the set's Oracle and every run in
    ``agree`` give the same binary answer (deteriorating or not), so a flipped
    suggestion is wrong by any of them. At most one per patient. Frozen once drawn.
    """
    out = set_dir / "controls.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; controls are frozen once drawn")
    own = window_labels(set_dir)
    others = [window_labels(run) for run in agree]
    manifest = json.loads((set_dir / "manifest.json").read_text())
    study_windows = [(e["alias"], w) for e in manifest["patients"] for w in e["study_window_ids"]]
    binary = lambda label: label == "deteriorating"
    candidates = [k for k in study_windows if k in own and own[k] in CONTROL_FLIP
                  and all(k in o and binary(o[k]) == binary(own[k]) for o in others)]
    want = round(share * len(study_windows))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen, patients = [], set()
    for alias, wid in candidates:
        if len(chosen) < want and alias not in patients:
            chosen.append((alias, wid))
            patients.add(alias)
    info = {
        "version": "icu_gold_oracle_validation_controls_v1", "set": set_dir.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "share": share, "agree_runs": [r.name for r in agree],
        "rule": "half hours whose binary label (deteriorating or not) the set's Oracle and every "
                "agree run share; at most one per patient; the suggested label is turned round "
                "(deteriorating -> stable, stable or improving -> deteriorating), the Oracle's "
                "reasoning and cited records are shown unchanged; physicians are told beforehand "
                "that some suggestions are deliberately wrong",
        "half_hours": len(study_windows), "candidates": len(candidates),
        "controls": [{"alias": a, "window_id": w, "oracle_label": own[(a, w)],
                      "shown_label": CONTROL_FLIP[own[(a, w)]]} for a, w in sorted(chosen)],
    }
    out.write_text(json.dumps(info, indent=1))
    return info
