#!/usr/bin/env python3
"""What the saved clinician reviews say, against the Oracle's hindsight label.

    python oracle/tools/summarise_reviews.py                 # every file in runs/reviews
    python oracle/tools/summarise_reviews.py runs/reviews/label_review_v4_<operator>_*.jsonl

Schema v4 asks what RealICU asked its physicians: one overall direction per half
hour - improving, stable or deteriorating, no fourth option. Agreement with the
Oracle is counted where the Oracle also gave one of the three; windows where it
said ``insufficient_data`` (or did not label) are counted beside it as left out,
because RealICU's scoring does not treat that as a label either.

v3 files (four per-system directions plus a "nothing to assess here" escape) are
still read and summarised the old way, per system with the escape rate.

Reviews saved in a developer session with a switch on (hindsight labels, the
agent, the ML model) are not independent. They are counted in their own block
and never mixed into the independent one.

Physician-validation files (``validation_v1_*``, from ``--validation``) are
pooled over every reader and scored as the study's three arms against the Oracle:
A the agent alone, P the physician alone, P+A the physician with the agent.
Deteriorating is the positive class for sensitivity, specificity and PPV. Separate
arms (``--arm P`` / ``--arm PA`` sessions) and sequential sessions are reported
apart - a sequential P+A answer is given after one's own locked answer and is
anchored on it. Sequential files also get the switch analysis, one file at a time.

Oracle-validation files (``oracle_validation_v1_*``, from ``--oracle-validation``)
check the Oracle against physicians the way RealICU-Gold did: each physician against
the Oracle, the physicians against each other, and the majority consensus against
the Oracle - accuracy, macro-F1 and Cohen's kappa on the three answers. One block
per view (``--view``): raw, evidence (the Oracle's cited records picked out) and
suggestion (its label preselected, with how often each physician kept it). With
``--controls`` some suggestions were deliberately wrong: how many each physician
caught is printed, and those half hours are left out of the agreement. With
``--time-critical`` a 1C block follows: yes/no against the Oracle's actions-variant 1C.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1]
DOMAINS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")
DIRECTIONS = ("improving", "stable", "deteriorating")


def latest(path: Path) -> list[dict]:
    """The last revision of each window: edits are appended, never rewritten."""
    keep = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            keep[(record["alias"], record["window_id"])] = record
    return list(keep.values())


def oracle_labels(rundir: Path) -> dict:
    out = {}
    for folder in rundir.iterdir():
        for name in ("annotation_resolved.json", "annotation.json"):
            f = folder / name
            if f.exists():
                for w in json.loads(f.read_text())["windows"]:
                    out[(folder.name, w["window_id"])] = w
                break
    return out


def seen_by(record: dict) -> list[str]:
    return [name for name, key in (("hindsight labels", "hindsight_labels_shown"),
                                   ("agent", "agent_assessment_shown"),
                                   ("ML model", "ml_model_shown")) if record.get(key)]


def agreement(pairs: list[tuple[str, str | None]]) -> str:
    both = [(m, t) for m, t in pairs if m in DIRECTIONS and t in DIRECTIONS]
    left = len(pairs) - len(both)
    rate = f"{sum(m == t for m, t in both) / len(both):>7.0%}" if both else f"{'-':>7}"
    return f"{rate} {len(both):>4} {left:>9}"


def report(records: list[dict], oracle: dict, title: str) -> None:
    print(f"\n  {title}: {len(records)} windows")
    if not records:
        return
    header = (f"{'improv':>6} {'stable':>6} {'deter':>6} {'nothing':>8} {'escape':>7} | "
              f"{'agree*':>7} {'n*':>4} {'left out':>9}")
    theirs = lambda r: oracle.get((r["alias"], r["window_id"])) or {}
    def row(name, mine, other):
        c = Counter(mine)
        return (f"  {name:17} {c['improving']:>6} {c['stable']:>6} {c['deteriorating']:>6} "
                f"{c['insufficient_data']:>8} {c['insufficient_data'] / len(mine):>7.0%} | "
                + agreement(list(zip(mine, other))))
    print(f"  {'':17} {header}")
    overall = [r for r in records if "patient_status" in r["review"]]
    if overall:          # v4: the one question RealICU asked
        print(row("overall", [r["review"]["patient_status"]["label"] for r in overall],
                  [theirs(r).get("patient_status", {}).get("label") for r in overall]))
    legacy = [r for r in records if "domain_status" in r["review"]]
    for d in DOMAINS if legacy else ():   # v3: four systems, with the escape
        print(row(d, [r["review"]["domain_status"][d]["label"] for r in legacy],
                  [theirs(r).get("domain_status", {}).get(d, {}).get("label") for r in legacy]))
    print("  * against the Oracle, only where both gave improving / stable / deteriorating.")
    if overall:
        grid = Counter((r["review"]["patient_status"]["label"],
                        theirs(r).get("patient_status", {}).get("label") or "unlabelled")
                       for r in overall)
        cols = [*DIRECTIONS, "insufficient_data", "unlabelled"]
        print(f"\n  you \\ Oracle    " + " ".join(f"{c[:8]:>8}" for c in cols))
        for m in DIRECTIONS:
            print(f"  {m:16} " + " ".join(f"{grid[(m, c)]:>8}" for c in cols))


def rate(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "-"


def metrics_row(name: str, pairs: list[tuple[str, str]], count: str) -> str:
    c = Counter((a == "deteriorating", t == "deteriorating") for a, t in pairs)
    tp, fp, fn, tn = c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]
    same = sum(a == t for a, t in pairs)
    return (f"  {name:22} {count:>6} {rate(tp, tp + fn):>13} {rate(tn, tn + fp):>13} "
            f"{rate(tp, tp + fp):>13} {rate(same, len(pairs)):>13}")


def validation_study(paths: list[Path]) -> None:
    """Every validation file pooled: arms A, P and P+A, with each reader's line."""
    reads, oracles, practice = {}, {}, 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("practice"):          # familiarisation: never scored
                    practice += 1
                    continue
                reads[(r["operator"], r.get("session_arm", "sequential"), r["rundir"],
                       r["alias"], r["window_id"], r["step"])] = r
    rows, unscored = [], 0
    for r in reads.values():
        rundir = Path(r["rundir"])
        if r["rundir"] not in oracles:
            oracles[r["rundir"]] = oracle_labels(rundir) if rundir.exists() else {}
        truth = (oracles[r["rundir"]].get((r["alias"], r["window_id"])) or {}
                 ).get("patient_status", {}).get("label")
        if truth not in DIRECTIONS:
            unscored += 1
            continue
        rows.append({"reader": r["operator"], "arm": r["arm"], "truth": truth,
                     "design": "sequential" if r.get("session_arm", "sequential") == "sequential"
                     else "separate",
                     "window": (r["rundir"], r["alias"], r["window_id"]),
                     "block": r.get("block"),
                     "label": r["review"]["patient_status"]["label"],
                     "agent": ((r.get("agent_answer") or {}).get("patient_status") or {}).get("label")})
    print(f"\nPHYSICIAN VALIDATION · {len(paths)} session files · {len(rows)} answers scored "
          f"against the Oracle{f' ({unscored} without an Oracle direction)' if unscored else ''}"
          f"{f' · {practice} practice answers left out' if practice else ''}")
    titles = {"separate": "separate arms - P and P+A never on the same reader and half hour",
              "sequential": "sequential - P+A given after one's own locked P answer"}
    for design in ("separate", "sequential"):
        block = [x for x in rows if x["design"] == design]
        if not block:
            continue
        windows = {x["window"]: x for x in block}
        agent = [(x["agent"], x["truth"]) for x in windows.values() if x["agent"]]
        print(f"\n  {titles[design]}")
        print(f"  {'arm':22} {'n':>6} {'sensitivity':>13} {'specificity':>13} {'PPV':>13} "
              f"{'agreement*':>13}")
        print(metrics_row("A   agent alone", agent, f"{len(agent)}"))
        for arm, name in (("P", "P   physician alone"), ("P+A", "P+A with the agent")):
            sub = [x for x in block if x["arm"] == arm]
            if not sub:
                continue
            print(metrics_row(name, [(x["label"], x["truth"]) for x in sub], f"{len(sub)}"))
            for reader in sorted({x["reader"] for x in sub}):
                mine = [x for x in sub if x["reader"] == reader]
                print(metrics_row(f"    {reader}", [(x["label"], x["truth"]) for x in mine],
                                  f"{len(mine)}"))
            # --study sittings: the same arm in the first and the second block. A
            # gap here is order or carry-over from the agent, not the arm.
            for block in sorted({x["block"] for x in sub if x["block"]}):
                mine = [x for x in sub if x["block"] == block]
                print(metrics_row(f"    in {block}", [(x["label"], x["truth"]) for x in mine],
                                  f"{len(mine)}"))
        if any(a not in DIRECTIONS for a, _ in agent):
            print("  the agent gave no direction on "
                  f"{sum(a not in DIRECTIONS for a, _ in agent)} (an earlier prompt allowed "
                  "insufficient_data); scored as not deteriorating.")
    print("  n: half hours for A, answers for P and P+A (one per reader per half hour). "
          "Positive class: deteriorating. * three-way.")


def validation_report(path: Path) -> None:
    """One sequential session in detail: its three arms and the switches."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        return
    steps = defaultdict(dict)
    for r in rows:
        steps[(r["alias"], r["window_id"])][r["step"]] = r
    pairs = [v for v in steps.values() if "unaided" in v and "aided" in v]
    rundir = Path(rows[0]["rundir"])
    oracle = oracle_labels(rundir) if rundir.exists() else {}
    truth = lambda v: (oracle.get((v["aided"]["alias"], v["aided"]["window_id"])) or {}
                       ).get("patient_status", {}).get("label")
    scored = [v for v in pairs if truth(v) in DIRECTIONS]
    arms = {
        "A   agent alone": lambda v: v["aided"]["agent_answer"]["patient_status"]["label"],
        "P   physician": lambda v: v["unaided"]["review"]["patient_status"]["label"],
        "P+A with agent": lambda v: v["aided"]["review"]["patient_status"]["label"],
    }
    provenance = Counter(json.dumps(v["aided"].get("oracle_provenance"), sort_keys=True)
                         for v in scored)
    agent_prompts = Counter(v["aided"]["agent_answer"].get("prompt_version") for v in scored)
    print(f"\n{path.name}\n  physician validation · reviewer {rows[0]['operator']} · "
          f"run {rundir.name} · {len(pairs)} half hours with both answers, "
          f"{len(scored)} scored against the Oracle "
          f"({len(steps) - len(pairs)} unfinished, {len(pairs) - len(scored)} without an "
          f"Oracle direction)")
    for key, n in provenance.items():
        p = json.loads(key) or {}
        print(f"  ground truth: Oracle {p.get('model')} {p.get('effort')} · "
              f"{p.get('prompt_version')} ({n})")
    print("  agent prompt: " + ", ".join(f"{k} ({n})" for k, n in agent_prompts.items()))
    if not scored:
        return
    print(f"\n  {'arm':16} {'sensitivity':>13} {'specificity':>13} {'PPV':>13} "
          f"{'agreement*':>13}")
    for name, answer in arms.items():
        c = Counter((answer(v) == "deteriorating", truth(v) == "deteriorating") for v in scored)
        tp, fp, fn, tn = c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]
        same = sum(answer(v) == truth(v) for v in scored)
        print(f"  {name:16} {rate(tp, tp + fn):>13} {rate(tn, tn + fp):>13} "
              f"{rate(tp, tp + fp):>13} {rate(same, len(scored)):>13}")
    print("  positive class: deteriorating. * three-way, improving / stable / deteriorating.")
    abstained = sum(arms["A   agent alone"](v) not in DIRECTIONS for v in scored)
    if abstained:
        print(f"  the agent gave no direction on {abstained} (an earlier prompt allowed "
              "insufficient_data); scored as not deteriorating.")
    changed = [v for v in scored if v["aided"].get("changed_from_unaided")]
    p, pa, a = arms["P   physician"], arms["P+A with agent"], arms["A   agent alone"]
    print(f"\n  answers changed after the agent: {rate(len(changed), len(scored))}"
          f" · to the agent's label {sum(pa(v) == a(v) for v in changed)}"
          f" · wrong to right {sum(p(v) != truth(v) and pa(v) == truth(v) for v in changed)}"
          f" · right to wrong {sum(p(v) == truth(v) and pa(v) != truth(v) for v in changed)}")
    kept = [v for v in scored if not v["aided"].get("changed_from_unaided")]
    print(f"  kept despite disagreeing with the agent: "
          f"{sum(p(v) != a(v) for v in kept)} of {len(kept)} kept")
    seconds = lambda step: [v[step]["elapsed_seconds_since_open"] for v in scored]
    print(f"  median seconds: alone {statistics.median(seconds('unaided')):.0f}, "
          f"with the agent {statistics.median(seconds('aided')):.0f} · the agent's full "
          f"steps opened on {sum(bool(v['aided'].get('agent_trace_opened')) for v in scored)}"
          f" of {len(scored)}")


def kappa(a: list, b: list) -> float:
    """Cohen's kappa, unweighted, on paired labels."""
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def macro_f1(truth: list, pred: list) -> float:
    scores = []
    for label in sorted(set(truth)):
        tp = sum(t == label and q == label for t, q in zip(truth, pred))
        fp = sum(t != label and q == label for t, q in zip(truth, pred))
        fn = sum(t == label and q != label for t, q in zip(truth, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores) if scores else float("nan")


#: What the physician saw of the Oracle's answer (label_review_gui --view). Only raw is
#: independent of it; the other two are reported apart and never pooled with raw.
OV_VIEW_TEXT = {"raw": "blind to the Oracle",
                "evidence": "the Oracle's cited records picked out, no label",
                "suggestion": "the Oracle's label suggested and preselected",
                # --blind (2026-12-15): no suggestion, nothing preselected; the handover and the arguments per answer
                "findings": "no suggestion: what matters here and what speaks for each answer only"}


def oracle_validation_report(paths: list[Path]) -> None:
    """Physicians check the Oracle, RealICU-Gold style - one block per view."""
    records = defaultdict(list)
    for path in paths:
        for record in latest(path):
            records[record.get("view", "raw")].append(record)
    for view in OV_VIEW_TEXT:
        if records[view]:
            oracle_validation_block(records[view], view)
    crossed = [r for v in records.values() for r in v if r.get("session_view") == "crossover"]
    if crossed:
        anchoring_report(crossed)


def anchoring_report(records: list[dict]) -> None:
    """--view crossover: on the same half hours, agreement with the Oracle when the physician
    saw only the records against when the suggestion was preselected. Each patient is in the
    records-only block for some readers and in the suggestion block for others, so its half
    hours have reads of both kinds; the difference is the pull of the suggestion. Since
    2026-11-08 every reader starts with the suggestion, so the records-only reads always come
    second: the difference also holds the order (practice with the screens, fatigue, and having
    seen four patients' suggestions first)."""
    reads = defaultdict(lambda: {"evidence": [], "suggestion": []})
    oracles = {}
    for r in records:
        if r.get("developer_mode") or r.get("practice") or r.get("control"):
            continue
        if r["rundir"] not in oracles:
            rundir = Path(r["rundir"])
            oracles[r["rundir"]] = oracle_labels(rundir) if rundir.exists() else {}
        label = (oracles[r["rundir"]].get((r["alias"], r["window_id"])) or {}).get(
            "patient_status", {}).get("label")
        reads[(r["rundir"], r["alias"], r["window_id"])][r["view"]].append(
            r["review"]["patient_status"]["label"] == label)
    paired = {k: v for k, v in reads.items() if v["evidence"] and v["suggestion"]}
    print(f"\nANCHORING · --view crossover · {len(paired)} half hours read both ways")
    if not paired:
        print("  none yet: each needs one records-only and one suggestion answer")
        return
    ev = [sum(v["evidence"]) / len(v["evidence"]) for v in paired.values()]
    sg = [sum(v["suggestion"]) / len(v["suggestion"]) for v in paired.values()]
    print(f"  agreement with the Oracle: records only {sum(ev) / len(ev):.0%} · "
          f"with the suggestion {sum(sg) / len(sg):.0%} · "
          f"difference {(sum(sg) - sum(ev)) / len(ev):+.0%} (same half hours, mean per half hour)")


def oracle_validation_block(records: list[dict], view: str) -> None:
    answers, oracles, kept, caught = defaultdict(dict), {}, defaultdict(list), defaultdict(list)
    tc_answers, tc_kept = defaultdict(dict), defaultdict(list)
    developer, corrected, practice = 0, 0, 0
    for record in records:
        # a developer session could show the Oracle's labels: never scored
        if record.get("developer_mode"):
            developer += 1
            continue
        # the practice patient (practice.json): familiarisation, never scored
        if record.get("practice"):
            practice += 1
            continue
        corrected += record.get("revision", 1) > 1
        # a deliberately wrong suggestion (--controls): counted as caught or not, and left
        # out of the agreement with the Oracle, which the physician was not shown
        if record.get("control"):
            caught[record["operator"]].append(record["changed_from_suggestion"])
            continue
        key = (record["rundir"], record["alias"], record["window_id"])
        answers[key][record["operator"]] = record["review"]["patient_status"]["label"]
        if record["review"].get("time_critical"):
            tc_answers[key][record["operator"]] = record["review"]["time_critical"]["label"]
        if "tc_changed_from_suggestion" in record:
            tc_kept[record["operator"]].append(not record["tc_changed_from_suggestion"])
        if "changed_from_suggestion" in record:
            kept[record["operator"]].append(not record["changed_from_suggestion"])
        if record["rundir"] not in oracles:
            rundir = Path(record["rundir"])
            oracles[record["rundir"]] = oracle_labels(rundir) if rundir.exists() else {}
    oracle = {k: (oracles[k[0]].get((k[1], k[2])) or {}).get("patient_status", {}).get("label")
              for k in answers}
    readers = sorted({r for a in answers.values() for r in a})
    sets = sorted({Path(k[0]).name for k in answers})
    print(f"\nORACLE VALIDATION · {view}: {OV_VIEW_TEXT[view]} · {', '.join(sets)} · "
          f"{len(answers)} half hours · physicians {', '.join(readers)} · "
          f"{corrected} answers corrected by their physician"
          f"{f' · {developer} developer answers left out' if developer else ''}"
          f"{f' · {practice} practice answers left out' if practice else ''}")
    for reader in sorted(kept):
        print(f"  {reader} kept the suggestion in {rate(sum(kept[reader]), len(kept[reader]))}")
    for reader in sorted(caught):
        print(f"  {reader} caught {rate(sum(caught[reader]), len(caught[reader]))} of the "
              "deliberately wrong suggestions (left out of everything below)")
    print(f"\n  {'':22} {'n':>4} {'accuracy':>9} {'macro-F1':>9} {'kappa':>6}   "
          f"Oracle on deteriorating: sensitivity / specificity")
    def line(name, pairs):
        pairs = [(t, o) for t, o in pairs if t in DIRECTIONS and o in DIRECTIONS]
        if not pairs:
            return
        truth, pred = [t for t, _ in pairs], [o for _, o in pairs]
        c = Counter((o == "deteriorating", t == "deteriorating") for t, o in pairs)
        tp, fp, fn, tn = c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]
        print(f"  {name:22} {len(pairs):>4} {sum(t == o for t, o in pairs) / len(pairs):>9.0%} "
              f"{macro_f1(truth, pred):>9.2f} {kappa(truth, pred):>6.2f}   "
              f"{rate(tp, tp + fn)} / {rate(tn, tn + fp)}")
    for reader in readers:
        line(f"{reader} vs Oracle", [(a[reader], oracle[k]) for k, a in answers.items() if reader in a])
    # consensus: a strict majority of the physicians who answered; a tie is no consensus
    consensus, ties = {}, 0
    for k, a in answers.items():
        if len(a) < 2:
            continue
        label, n = Counter(a.values()).most_common(1)[0]
        if n * 2 > len(a):
            consensus[k] = label
        else:
            ties += 1
    line("consensus vs Oracle", [(consensus[k], oracle[k]) for k in consensus])
    if len(readers) > 1:
        print("\n  physicians against each other (kappa, shared half hours):")
        for i, r1 in enumerate(readers):
            for r2 in readers[i + 1:]:
                shared = [(a[r1], a[r2]) for a in answers.values() if r1 in a and r2 in a]
                if shared:
                    print(f"    {r1} vs {r2}: {kappa([x for x, _ in shared], [y for _, y in shared]):.2f}"
                          f" over {len(shared)}")
    print(f"  consensus = a strict majority of the physicians on that half hour; {ties} ties "
          "had none. The physicians are the reference: the Oracle's sensitivity is how many of "
          "the half hours they called deteriorating it called so too.")
    if tc_answers:
        time_critical_block(tc_answers, tc_kept, oracles)


def time_critical_block(answers: dict, kept: dict, oracles: dict) -> None:
    """--time-critical: 1C, yes or no, each physician and their majority against the Oracle."""
    oracle = {k: ((oracles[k[0]].get((k[1], k[2])) or {}).get("time_critical") or {}).get("label")
              for k in answers}
    readers = sorted({r for a in answers.values() for r in a})
    print(f"\n  1C time-critical intervention (exploratory) · {len(answers)} half hours · "
          f"Oracle says yes in {sum(v == 'yes' for v in oracle.values())}")
    for reader in sorted(kept):
        print(f"  {reader} kept the 1C suggestion in {rate(sum(kept[reader]), len(kept[reader]))}")
    print(f"  {'':22} {'n':>4} {'agree':>9} {'kappa':>6}   Oracle on yes: sensitivity / specificity")

    def line(name, pairs):
        pairs = [(t, o) for t, o in pairs if t in ("yes", "no") and o in ("yes", "no")]
        if not pairs:
            return
        c = Counter((o == "yes", t == "yes") for t, o in pairs)
        tp, fp, fn, tn = c[(True, True)], c[(True, False)], c[(False, True)], c[(False, False)]
        print(f"  {name:22} {len(pairs):>4} {sum(t == o for t, o in pairs) / len(pairs):>9.0%} "
              f"{kappa([t for t, _ in pairs], [o for _, o in pairs]):>6.2f}   "
              f"{rate(tp, tp + fn)} / {rate(tn, tn + fp)}")
    for reader in readers:
        line(f"{reader} vs Oracle", [(a[reader], oracle[k]) for k, a in answers.items() if reader in a])
    consensus = {}
    for k, a in answers.items():
        if len(a) >= 2:
            label, n = Counter(a.values()).most_common(1)[0]
            if n * 2 > len(a):
                consensus[k] = label
    line("consensus vs Oracle", [(consensus[k], oracle[k]) for k in consensus])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    files = args.files or sorted(
        [*(GOLD / "runs/reviews").glob("label_review_v[34]_*.jsonl"),
         *(GOLD / "runs/reviews").glob("validation_v1_*.jsonl"),
         *(GOLD / "runs/reviews").glob("oracle_validation_v1_*.jsonl")])
    if not files:
        raise SystemExit("No review files found under runs/reviews.")
    studies = [p for p in files if p.name.startswith("validation_v1_")]
    if studies:
        validation_study(studies)
    checks = [p for p in files if p.name.startswith("oracle_validation_v1_")]
    if checks:
        oracle_validation_report(checks)
    for path in files:
        if path.name.startswith("oracle_validation_v1_"):
            continue
        if path.name.startswith("validation_v1_"):
            first = next((json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
                          if x.strip()), {})
            if first.get("session_arm", "sequential") == "sequential" and not first.get("practice"):
                validation_report(path)
            continue
        records = latest(path)
        if not records:
            continue
        rundir = Path(records[0]["rundir"])
        oracle = oracle_labels(rundir) if rundir.exists() else {}
        print(f"\n{path.name}\n  reviewer {records[0]['operator']} · mode {records[0]['mode']}"
              f"{' · DEVELOPER' if records[0].get('developer_mode') else ''} · run {rundir.name}")
        blind = [r for r in records if not seen_by(r)]
        shown = [r for r in records if seen_by(r)]
        report(blind, oracle, "independent (no model output on screen)")
        if shown:
            why = Counter(x for r in shown for x in seen_by(r))
            report(shown, oracle, "NOT independent - a switch was on ("
                   + ", ".join(f"{k} {v}" for k, v in why.items()) + ")")


if __name__ == "__main__":
    main()
