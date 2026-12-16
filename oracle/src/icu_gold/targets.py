"""Turn window annotations into the trigger target, deterministically.

The model is never asked "should MIRA look now?".  It is asked only the two
RealICU questions, and the review target is derived here, so the trigger
definition can be revised without re-annotating a single trajectory.

The rule, per window ``t``:

* 1 when a problem carries ``change`` in {new, worsening}, or when status
  enters ``deteriorating`` from a previous label that was not ``deteriorating``.
* 0 when the window was adequately assessed - status is not
  ``insufficient_data`` and problems were assessable - and nothing qualified.
* ``None`` otherwise.  A masked window is dropped from training, never fed in
  as a negative.

Two masks matter more than they look:

``first_window``
    A problem cannot be shown to be *new* in the first window of a sequence;
    there is no baseline to be new against.

``after_gap``
    This pilot samples six windows per stay, not a contiguous grid, so
    "entered deteriorating" across a 480-minute hole is not an observed
    transition. Continuous supervision needs a dense grid; until then the
    honest label is absent.

Each positive also records whether its own cited support was contemporaneous or
hindsight-only. A transition that only hindsight can see is a real clinical
event and a legitimate forecast target, but it is not something an online model
could have detected, and conflating the two inflates apparent skill.
"""

from __future__ import annotations

TRIGGER_CHANGES = ("new", "worsening")

#: The three-class direction target: improving +1, stable 0, deteriorating -1.
#: ``insufficient_data`` has no number - it is an abstention, not a middle
#: value, and mapping it to 0 would teach the student that "unreadable" means
#: "stable". Windows whose status label lost all its citations are dropped the
#: same way.
STATUS_TO_Y = {"improving": 1, "stable": 0, "deteriorating": -1}


def derive(payload, annotation):
    """One row per requested window, aligned to the payload's window list."""
    windows = payload["windows"]
    by_id = {w["window_id"]: w for w in windows}
    rows, previous_status, previous_end, seen_keys = [], None, None, set()
    for index, row in enumerate(annotation["windows"]):
        window = by_id[row["window_id"]]
        contiguous = previous_end is not None and window["start_min"] == previous_end
        status = row["patient_status"]["label"]
        unsupported = (row["patient_status"].get("unsupported")
                       or any(p.get("unsupported") for p in row["acute_problems"]))
        assessed = (status != "insufficient_data"
                    and row["acute_problems_assessable"] and not unsupported)

        triggers, masks = [], []
        for problem in row["acute_problems"]:
            key, change = problem["problem_key"], problem["change"]
            if change not in TRIGGER_CHANGES:
                continue
            if problem.get("unsupported"):
                masks.append(f"unsupported_after_repair:{key}")
                continue
            if change == "new" and index == 0:
                masks.append(f"first_window_new:{key}")
                continue
            if change == "new" and key not in seen_keys and not contiguous:
                masks.append(f"after_gap_new:{key}")
                continue
            if change == "worsening" and not contiguous:
                masks.append(f"after_gap_worsening:{key}")
                continue
            triggers.append({
                "problem_key": key, "domain": problem["domain"], "change": change,
                "support": _support(problem),
            })
        entered = status == "deteriorating" and previous_status not in (None, "deteriorating")
        status_unsupported = bool(row["patient_status"].get("unsupported"))
        if entered and contiguous:
            triggers.append({"problem_key": None, "domain": None,
                             "change": "status_entered_deteriorating",
                             "support": _support(row["patient_status"])})
        elif entered:
            masks.append("after_gap_status_entered_deteriorating"
                         if index else "first_window_status")

        if triggers:
            label, reason = 1, "qualifying change"
        elif masks:
            label, reason = None, "; ".join(masks)
        elif assessed:
            label, reason = 0, "assessed, no qualifying change"
        elif unsupported:
            label, reason = None, "unassessable: a label was left unsupported"
        else:
            label, reason = None, ("unassessable: status=insufficient_data"
                                   if status == "insufficient_data"
                                   else "unassessable: problems not assessable")
        # Per-domain labels are carried through unchanged: they are the
        # model's own components of the overall 1A answer, not a second target.
        # Absent on annotations made before the v4 schema.
        domains = {name: value["label"]
                   for name, value in (row.get("domain_status") or {}).items()}
        rows.append({
            "window_id": row["window_id"], "end_min": window["end_min"],
            "is_anchor_window": window.get("is_anchor_window", False),
            "contiguous_with_previous": contiguous,
            "patient_status": status, "assessed": assessed,
            "y_status": None if status_unsupported else STATUS_TO_Y.get(status),
            "domain_status": domains,
            "deteriorating_domains": sorted(
                name for name, label in domains.items() if label == "deteriorating"),
            # The alarm condition, kept separate from y_review_now, which also
            # fires on a new or worsening problem inside an unchanged status.
            "entered_deteriorating": (entered and contiguous) if not status_unsupported
                                     else None,
            "y_review_now": label, "reason": reason,
            "triggers": triggers, "masks": masks,
            "problem_keys": [p["problem_key"] for p in row["acute_problems"]],
            "observable_now": any(t["support"] == "contemporaneous" for t in triggers)
                              if triggers else None,
        })
        seen_keys.update(p["problem_key"] for p in row["acute_problems"])
        previous_status, previous_end = status, window["end_min"]
    return rows


#: Statuses that count as an assessed baseline. An abstention is not a baseline:
#: you cannot say a patient turned from stable to deteriorating if the window
#: before was unreadable.
ASSESSED = ("improving", "stable", "deteriorating")


def first_deterioration(payload, annotation, strict_from_stable=False,
                        max_gap_min=30):
    """The first entry into ``deteriorating``: one positive per stay.

    A single alarm target per patient, which is a very different quantity from
    the per-window trigger above and much easier to defend. It needs dense
    contiguous labels only *up to* the transition, so a stay can be annotated
    forward and stopped once it fires - the rest of the trajectory buys nothing
    for this target.

    ``strict_from_stable`` requires the preceding assessed window to be exactly
    ``stable``. Off by default: ``improving -> deteriorating`` is a turn as
    real as ``stable -> deteriorating``, and on a recovering patient it is
    arguably the more alarming one. Keep the strict form as a sensitivity
    analysis, not as the definition.

    Three ways there is no event, all censored rather than negative:
    the first assessed window is already deteriorating (no baseline to turn
    from); the labels never reach ``deteriorating``; the transition straddles a
    gap wider than ``max_gap_min`` so the turn was never observed.
    """
    windows = {w["window_id"]: w for w in payload["windows"]}
    previous = None
    for row in annotation["windows"]:
        window = windows[row["window_id"]]
        status = row["patient_status"]["label"]
        unsupported = (row["patient_status"].get("unsupported")
                       or any(p.get("unsupported") for p in row["acute_problems"]))
        if status not in ASSESSED or unsupported:
            continue
        if status != "deteriorating":
            previous = (window, status)
            continue
        if previous is None:
            return {"outcome": "censored", "reason": "no assessed baseline before "
                    "the first deteriorating window", "window_id": row["window_id"],
                    "onset_min": window["end_min"]}
        gap = window["start_min"] - previous[0]["end_min"]
        if gap > max_gap_min:
            return {"outcome": "censored",
                    "reason": f"transition straddles a {gap:.0f} min gap "
                              f"(limit {max_gap_min})",
                    "window_id": row["window_id"], "onset_min": window["end_min"],
                    "previous_status": previous[1], "gap_min": gap}
        if strict_from_stable and previous[1] != "stable":
            previous = (window, status)
            continue
        return {
            "outcome": "event", "window_id": row["window_id"],
            "onset_min": window["end_min"],
            "window_start_min": window["start_min"],
            "previous_status": previous[1],
            "previous_window_id": previous[0]["window_id"],
            "gap_min": gap,
            # The window edge is the decision point; the earliest cited evidence
            # inside it is when the turn actually became visible. Reporting both
            # gives minute-level onset without a finer window grid.
            "earliest_supporting_min": _earliest_support(payload, row),
            "support": _support(row["patient_status"]),
            "problems": [{"problem_key": q["problem_key"], "change": q["change"],
                          "domain": q["domain"]} for q in row["acute_problems"]],
        }
    return {"outcome": "censored", "reason": "never labelled deteriorating",
            "window_id": None,
            "censored_at_min": max((windows[r["window_id"]]["end_min"]
                                    for r in annotation["windows"]), default=None)}


def _earliest_support(payload, row):
    times = {r["id"]: r["t"] for r in [*payload["events"], *payload["notes"]]}
    cited = [times[i] for label in [row["patient_status"], *row["acute_problems"]]
             for i in label["available_evidence_ids"] if i in times]
    return round(min(cited), 1) if cited else None


def _support(label):
    """Could an online model have seen what this label was justified by?"""
    if label["available_evidence_ids"]:
        return "contemporaneous"
    if label["hindsight_or_unknown_availability_ids"]:
        return "hindsight_or_unknown_only"
    return "unsupported"


def summarise(rows):
    positives = [r for r in rows if r["y_review_now"] == 1]
    return {
        "windows": len(rows),
        "positive": len(positives),
        "negative": sum(1 for r in rows if r["y_review_now"] == 0),
        "masked": sum(1 for r in rows if r["y_review_now"] is None),
        "positives_on_anchor_window": sum(1 for r in positives if r["is_anchor_window"]),
        "positives_observable_now": sum(1 for r in positives if r["observable_now"]),
        "status_counts": _counts(r["patient_status"] for r in rows),
        "y_status_counts": _counts(str(r["y_status"]) for r in rows),
        "entries_into_deteriorating": sum(1 for r in rows
                                          if r.get("entered_deteriorating")),
        "deteriorating_domain_counts": _counts(
            d for r in rows for d in r.get("deteriorating_domains", [])),
        "domain_status_counts": {
            domain: _counts(r["domain_status"][domain] for r in rows
                            if domain in r.get("domain_status", {}))
            for domain in sorted({d for r in rows
                                  for d in r.get("domain_status", {})})},
        "mask_reasons": _counts(m.split(":")[0] for r in rows for m in r["masks"]),
        "trigger_domains": _counts(t["domain"] for r in positives
                                   for t in r["triggers"] if t["domain"]),
    }


def _counts(values):
    out = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))
