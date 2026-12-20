"""
Same text (PLAN_ABLATION.md, safeguard 2; 2026-12-11): rebuild the opening message of every official test window in
arms A, B, R and E offline, with the real run path and a fake LLM, and compare it with what the official runs stored.

    .venv-wfdb/bin/python tools/ablation_text_check.py [--workers 5] [--first N]
    .venv-wfdb/bin/python tools/ablation_text_check.py --records src/raw/evaluable_outputs/<folder> \
        [--b-records src/raw/evaluable_outputs/<folder with the arm-B runs of the same windows>]

For each of the 897 windows of the official Qwen4 runs (src/raw/evaluable_outputs/official_v2_qwen4, the first three
agent windows of the 299 test patients), run_mimic.run_case runs once per arm with a fake model that calls Finish at
once; the first request it is sent holds the system prompt and the opening, exactly as create_completion would send
them. Checked:

* arm B, new code at its default: the opening == the one stored in the official arm-B record, byte for byte; the
  reading == the one in its tool log; the model's result in the tool log == the stored one;
* arm A: the opening == the one stored in the official arm-A record;
* arms R and E: the opening == an expectation built by string operations on the stored arm-B opening alone (the blocks
  of PLAN_ABLATION.md 2.3 cut out, the one sentence replaced) - a second route, not the render code;
* no leak: no E opening holds any of LEAK_E, no R opening any of LEAK_R; every E opening has four signal lines;
* system prompt and the tool schemas sent: the same in all four arms and equal to the stored ones;
* arms R and E keep the model's whole result in the tool log (shown "with the handoff") and record reading_parts;
* arm S (post hoc rerun, 2026-12-18): the opening == the stored arm-B opening with the call-rule sentence of
  2026-12-07 (CALL_RULE_SENTENCE, written out here, not taken from call_rule_text) after the call line, once; its tool
  log keeps the model's whole result as run, its reading == the stored arm-B reading with the same sentence, and it
  holds everything arm B holds.

No LLM, no network: nothing leaves the machine. The log (counts, stay and window of the first mismatches, no record
text) goes to agent/checks/ablation_text_check_<date>.log. Exit 1 if any comparison fails.

--records (stored mode, for the smoke and the runs of the GPU session, PLAN_ABLATION.md 9): nothing is rebuilt. Every
arm-R and arm-E record in the folder is compared with the arm-B record of the same window in --b-records (default: the
official Qwen4 runs): its stored opening == the expectation cut out of the stored arm-B opening, the same system prompt,
no leak, the signal lines, and the model's whole result in its tool log. Counts to stdout; exit 1 on any failure.
With --expect N the folder must also hold exactly N such records, the same number per arm (16 for the smoke, 900 for
stage 1, 1,794 for all windows of two arms); with --arms (e.g. RE, or S for the call-rule rerun) exactly these arms.

Stored mode also checks the call-rule rerun (2026-12-18, arm S; arm A only if a folder holds it): every arm-S record
against the official arm-B record of the same window in --b-records (its opening with the call-rule sentence after
the call line), every arm-A record (no _arm suffix) against the official arm-A record (the same opening, system prompt
and tools, no reading).
--b-records must then be the official folder of the same LLM (official_v2_qwen4 or official_v2_medgemma2).

Arm Q (post hoc, 2026-12-19): arm R with the call-rule sentence. Both modes hold its opening to arm R's expectation
with the sentence after the call line.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import multiprocessing as mp
import os
import re
import sys
import time
import types
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
ROOT = PORT.parent
OFFICIAL = PORT / "src/raw/evaluable_outputs/official_v2_qwen4"
TEST_SET = ROOT / "oracle/runs/official_v2_test_agent"
TEST_PLAN = ROOT / "oracle/runs/official_v1_test/official_plan.json"   # the v2 test set's plan (run_official_agents)
CHECKS = PORT / "checks"

# --- the expectation, from the plan (PLAN_ABLATION.md 2.3), independent of run_mimic and mimic_vitals_model -------
INTRO_HEAD = "\n\nDecision support: the deterioration model's reading of this half hour. "
TASK_HEAD = "\n\nYou are taking over this patient's care now."
FROZEN_SENTENCE = ("It returns its probabilities, its call for this half hour and the three before, the signals that "
                   "moved it most, and how well it did on patients it never saw.")
SENTENCE = {**dict.fromkeys(("R", "Q"), ("It returns its probabilities, its call for this half hour and the three before, and how well it "
                  "did on patients it never saw.")),
            "E": "It returns the signals that moved it most."}
#: The four blocks of the reading (2.1), told apart by how each starts.
BLOCK_STARTS = (("identity", "**LightGBM deterioration model** (a LightGBM on "),
                ("reading", "Its probabilities for the half hour "),
                ("explanation", "What moved it most (SHAP, "),
                ("trust", "How far to trust it: "))
KEEP = {"R": ("identity", "reading", "trust"), "E": ("identity", "explanation"),
        "Q": ("identity", "reading", "trust")}
#: What a run record of the arm names as its reading_parts.
RECORDED_PARTS = {"R": ["reading", "trust"], "E": ["explanation"],
                  "S": ["reading", "explanation", "trust", "call_rule"], "Q": ["reading", "trust", "call_rule"]}
#: Arm S (post hoc rerun, 2026-12-18): the sentence decided on 2026-12-07, written out here from
#: the decision (PLAN_ABLATION.md 11.6), not taken from mimic_vitals_model.call_rule_text: a second route. It follows
#: the call line, in the same line.
CALL_LINE = re.compile(r"^Its call for this half hour: \*\*(?:deteriorating|stable|improving)\*\*\.$", re.M)
CALL_RULE_SENTENCE = (" The call is the class it scores highest before calibration: it was trained with the "
                      "deteriorating half hours weighted about twice as high as the others, so it may call "
                      "deteriorating where the probabilities above make another class more likely.")
LEAK_E = ("probabilit", "Its call", "calls for the half hours", "How far to trust", "AUROC", "average precision",
          "calibrated")
LEAK_R = ("What moved it most", "SHAP", "Largest part")
HISTORY_LINE = "calls for the half hours"      # of LEAK_E; the one line of the reading that is not in every window
assert HISTORY_LINE in LEAK_E
SIGNAL_LINE = re.compile(r"^- .+ [+-]\d+\.\d\d, towards (deteriorating|stable|not deteriorating)"
                         r"(\. Largest part: .+\.| \(largest part: .+\))$", re.M)
ARMS = ("A", "B", "R", "E", "S", "Q")
#: The arms stored mode checks (arm B is the reference, never checked against itself).
STORED_ARMS = ("R", "E", "S", "Q", "A")
#: Signal lines per opening: the explanation's four in every arm shown it.
SIGNALS_WANT = {"A": 0, "B": 4, "R": 0, "E": 4, "S": 4, "Q": 0}


def block_kind(block: str):
    return next((kind for kind, start in BLOCK_STARTS if block.startswith(start)), None)


def split_opening(opening: str):
    """The stored arm-B opening as handoff, introduction, the reading's blocks and the task."""
    assert opening.count(INTRO_HEAD) == 1, f"{opening.count(INTRO_HEAD)} introductions"
    assert opening.count(TASK_HEAD) == 1, f"{opening.count(TASK_HEAD)} task sentences"
    handoff, rest = opening.split(INTRO_HEAD)
    intro, rest = rest.split("\n\n", 1)
    reading, task = rest.split(TASK_HEAD)
    blocks = reading.split("\n\n")
    kinds = [block_kind(b) for b in blocks]
    assert kinds == [k for k, _ in BLOCK_STARTS], f"blocks {kinds}"
    return handoff, intro, blocks, kinds, task


def expected_opening(stored_b: str, arm: str) -> str:
    """Arm R or E's opening, cut out of the stored arm-B one (string operations only); arm Q's (2026-12-19) is arm
    R's, to which the caller adds the call-rule sentence (with_call_rule)."""
    handoff, intro, blocks, kinds, task = split_opening(stored_b)
    assert intro.count(FROZEN_SENTENCE) == 1, f"the announcing sentence {intro.count(FROZEN_SENTENCE)} times"
    intro = intro.replace(FROZEN_SENTENCE, SENTENCE[arm])
    kept = [b for b, k in zip(blocks, kinds) if k in KEEP[arm]]
    return handoff + INTRO_HEAD + intro + "\n\n" + "\n\n".join(kept) + TASK_HEAD + task


def with_call_rule(stored_b: str) -> str:
    """Arm S's text: the stored arm-B text (opening or reading) with the call-rule sentence after its call line
    (string operations only). Without a call line (a window the model gives no call) it is arm B's text unchanged."""
    lines = CALL_LINE.findall(stored_b)
    assert len(lines) <= 1, f"{len(lines)} call lines"
    assert CALL_RULE_SENTENCE.strip() not in stored_b, "the arm-B text already holds the call-rule sentence"
    if not lines:
        return stored_b
    end = CALL_LINE.search(stored_b).end()
    return stored_b[:end] + CALL_RULE_SENTENCE + stored_b[end:]


def reading_section(opening: str) -> str:
    """The reading as it stands in an opening: from its introduction to the task (for the example only)."""
    return opening[opening.index(INTRO_HEAD) + 2:opening.index(TASK_HEAD)]


# --- the worker: the real run path, a fake model -----------------------------------------------------------------
FINISH_ARGS = {
    "clinical_picture": "check", "most_informative_missing_data": "check",
    "status": {"domain_status": {d: {"label": "stable", "rationale": "check"} for d in
                                 ("hemodynamic", "respiratory", "renal_metabolic", "neurological")},
               "patient_status": {"label": "stable", "rationale": "check"},
               "acute_problems_assessable": True, "acute_problems": [],
               "key_evidence": "check", "what_would_change_this": "check"},
}
REQUESTS: list = []


def _fake_completion(client, **kwargs):
    REQUESTS.append(copy.deepcopy({k: kwargs.get(k) for k in ("messages", "tools", "label")}))
    call = types.SimpleNamespace(function=types.SimpleNamespace(name="Finish", arguments=json.dumps(FINISH_ARGS)))
    message = types.SimpleNamespace(content=None, tool_calls=[call])
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)], usage=None)


def _init_worker():
    os.environ.pop("MIRA_TRACE_FILE", None)            # nothing is traced
    os.environ.setdefault("MIRA_MIMIC_PROVIDER", "vllm")  # as the official runs (no client is made)
    sys.path.insert(0, str(PORT / "src"))
    sys.path.insert(0, str(PORT / "src" / "runs"))
    import config
    import llm_compat
    import mimic_assistants
    llm_compat.create_completion = _fake_completion
    mimic_assistants.create_completion = _fake_completion
    config.make_client = lambda: object()


def _stored(stay: int, cutoff: int, arm: str) -> dict:
    return json.loads((OFFICIAL / f"case_{stay}_realistic_t{cutoff}_status_none"
                       f"{'' if arm == 'A' else '_arm' + arm}.json").read_text())


def _model_entries(record: dict) -> list:
    return [e for e in record["tool_log"] if e["tool"] == "DeteriorationModel"]


def check_window(job):
    alias, stay, cutoff, wanted_example = job
    import run_mimic
    out = {"alias": alias, "stay": stay, "cutoff": cutoff, "ok": {}, "leaks": {}, "signals": {}, "error": None,
           "first_diff": {}, "example": None, "no_history": None, "no_call": None}
    try:
        stored = {arm: _stored(stay, cutoff, arm) for arm in ("A", "B")}
        stored_open = {arm: stored[arm]["conversation"]["icu_physician"][1]["content"] for arm in stored}
        stored_sys = {arm: stored[arm]["conversation"]["icu_physician"][0]["content"] for arm in stored}
        rebuilt, first = {}, {}
        for arm in ARMS:
            REQUESTS.clear()
            rebuilt[arm] = asyncio.run(run_mimic.run_case(stay, cutoff, arm=arm))
            first[arm] = REQUESTS[0]
            assert first[arm]["label"] != "planning" and [m["role"] for m in first[arm]["messages"]] == \
                ["system", "user"], "the first request is not the agent's opening"
        opening = {arm: first[arm]["messages"][1]["content"] for arm in ARMS}
        system = {arm: first[arm]["messages"][0]["content"] for arm in ARMS}
        ok = out["ok"]

        def compare(name, want, got):
            ok[name] = want == got
            if not ok[name]:
                at = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
                out["first_diff"][name] = {"offset": at, "len_expected": len(want), "len_got": len(got)}

        # arm B at the default: byte-identical to the official run
        compare("B opening == official B opening", stored_open["B"], opening["B"])
        stored_b_log, new_b_log = _model_entries(stored["B"]), _model_entries(rebuilt["B"])
        ok["B: one reading in each tool log"] = len(stored_b_log) == 1 and len(new_b_log) == 1
        compare("B reading == official B tool-log reading", stored_b_log[0]["output"], new_b_log[0]["output"])
        ok["B: official tool-log reading stands once in the official opening"] = \
            stored_open["B"].count(stored_b_log[0]["output"]) == 1
        ok["B: model result in the tool log == official"] = new_b_log[0]["data"] == stored_b_log[0]["data"]
        # arm A
        compare("A opening == official A opening", stored_open["A"], opening["A"])
        ok["A: no reading in the opening or the tool log"] = ("Decision support" not in opening["A"]
                                                              and not _model_entries(rebuilt["A"]))
        # arms R and E against the expectation cut out of the stored arm-B opening
        for arm in ("R", "E"):
            compare(f"{arm} opening == expectation from the official B opening",
                    expected_opening(stored_open["B"], arm), opening[arm])
            log = _model_entries(rebuilt[arm])
            ok[f"{arm}: tool log keeps the model's whole result, shown with the handoff"] = (
                len(log) == 1 and log[0]["data"] == stored_b_log[0]["data"]
                and log[0]["data"].get("shown") == "with the handoff"
                and log[0]["output"] in opening[arm])
            ok[f"{arm}: run record holds reading_parts and the model table"] = (
                rebuilt[arm]["metadata"].get("reading_parts") == RECORDED_PARTS[arm]
                and rebuilt[arm]["metadata"].get("deterioration_model_given") == "shown with the handoff"
                and bool(rebuilt[arm]["metadata"].get("deterioration_model_table")))
        # arm S (post hoc rerun, 2026-12-18) against the stored arm-B opening with the call-rule sentence
        compare("S opening == official B opening with the call-rule sentence after the call line",
                with_call_rule(stored_open["B"]), opening["S"])
        log = _model_entries(rebuilt["S"])
        ok["S: tool log keeps the model's whole result as run, shown with the handoff"] = (
            len(log) == 1 and log[0]["data"] == stored_b_log[0]["data"]
            and log[0]["data"].get("shown") == "with the handoff" and log[0]["output"] in opening["S"])
        ok["S: tool-log reading == official B tool-log reading with the call-rule sentence"] = (
            len(log) == 1 and log[0]["output"] == with_call_rule(stored_b_log[0]["output"]))
        ok["S: run record holds reading_parts and the model table"] = (
            rebuilt["S"]["metadata"].get("reading_parts") == RECORDED_PARTS["S"]
            and rebuilt["S"]["metadata"].get("deterioration_model_given") == "shown with the handoff"
            and bool(rebuilt["S"]["metadata"].get("deterioration_model_table")))
        # arm Q (post hoc, 2026-12-19) against the stored arm-B opening cut to arm R's blocks, with the sentence
        compare("Q opening == expectation from the official B opening (arm R's) with the call-rule sentence",
                with_call_rule(expected_opening(stored_open["B"], "Q")), opening["Q"])
        ok["Q opening == R opening with the call-rule sentence"] = opening["Q"] == with_call_rule(opening["R"])
        log = _model_entries(rebuilt["Q"])
        ok["Q: tool log keeps the model's whole result as run, shown with the handoff"] = (
            len(log) == 1 and log[0]["data"] == stored_b_log[0]["data"]
            and log[0]["data"].get("shown") == "with the handoff" and log[0]["output"] in opening["Q"])
        ok["Q: run record holds reading_parts and the model table"] = (
            rebuilt["Q"]["metadata"].get("reading_parts") == RECORDED_PARTS["Q"]
            and rebuilt["Q"]["metadata"].get("deterioration_model_given") == "shown with the handoff"
            and bool(rebuilt["Q"]["metadata"].get("deterioration_model_table")))
        has_call = bool(stored_b_log[0]["data"].get("call"))
        out["no_call"] = not has_call
        ok["S and Q: the call-rule sentence stands once where the model gives a call; no other arm holds it"] = (
            all(opening[arm].count(CALL_RULE_SENTENCE) == (1 if has_call else 0) for arm in ("S", "Q"))
            and not any(CALL_RULE_SENTENCE.strip() in opening[arm] for arm in ARMS if arm not in ("S", "Q")))
        # leaks, signal lines
        for arm, words in (("E", LEAK_E), ("R", LEAK_R), ("Q", LEAK_R), ("A", LEAK_E + LEAK_R)):
            out["leaks"][arm] = [w for w in words if w in opening[arm]]
        # B must hold every one; the line of the earlier calls only where the model's result lists earlier half hours
        # (a stay's first half hour has none)
        has_history = bool(stored_b_log[0]["data"].get("history"))
        for arm in ("B", "S"):
            out["leaks"][arm] = [w for w in LEAK_E + LEAK_R if w not in opening[arm]
                                 and (w != HISTORY_LINE or has_history)]
        out["no_history"] = not has_history
        ok["B, R, S and Q: the line of the earlier calls stands exactly where the result lists earlier half hours"] = all(
            (HISTORY_LINE in opening[arm]) == has_history for arm in ("B", "R", "S", "Q"))
        out["signals"] = {arm: len(SIGNAL_LINE.findall(opening[arm])) for arm in ARMS}
        # the system prompt and the tools sent: one for all arms, and the official ones
        ok["system prompt: the same in A, B, R, E, S, Q"] = len(set(system.values())) == 1
        ok["system prompt: == official A and official B"] = system["A"] == stored_sys["A"] == stored_sys["B"]
        tools = {arm: json.dumps(first[arm]["tools"], sort_keys=True) for arm in ARMS}
        ok["tool schemas sent: the same in A, B, R, E, S, Q"] = len(set(tools.values())) == 1
        ok["tools offered: == official A and B"] = all(
            rebuilt[arm]["metadata"]["tools_offered"] == stored[s]["metadata"]["tools_offered"]
            for arm in ARMS for s in ("A", "B"))
        ok["no DeteriorationModel among the tools sent"] = not any("DeteriorationModel" in t for t in tools.values())
        if wanted_example:
            out["example"] = {arm: reading_section(opening[arm]) for arm in ("B", "R", "E", "S", "Q")}
    except Exception as exc:  # noqa: BLE001 - counted and reported
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def check_stored(folder: Path, b_folder: Path, expect: int | None = None, want_arms: str | None = None) -> bool:
    """Stored mode: the openings the new runs were sent, against the stored official ones (string operations only):
    arms R and E against the arm-B opening cut to their blocks, arm S (2026-12-18) against the arm-B opening with the
    call-rule sentence, arm A (2026-12-18) against the official arm-A opening."""
    tally, failures, arms = Counter(), [], Counter()
    for path in sorted(folder.glob("case_*_realistic_t*_status_none*.json")):
        m = re.fullmatch(r"case_(\d+)_realistic_t(\d+)_status_none(?:_arm([A-Z]))?\.json", path.name)
        if not m or (m[3] or "A") not in STORED_ARMS:
            continue
        stay, cutoff, arm = int(m[1]), int(m[2]), m[3] or "A"
        arms[arm] += 1
        ref = "A" if arm == "A" else "B"
        b_path = b_folder / f"case_{stay}_realistic_t{cutoff}_status_none{'' if ref == 'A' else '_armB'}.json"
        if not b_path.exists():
            failures.append((path.name, f"no official arm-{ref} record of this window"))
            continue
        leak = []
        try:
            record, b_record = json.loads(path.read_text()), json.loads(b_path.read_text())
            got = record["conversation"]["icu_physician"][1]["content"]
            b_open = b_record["conversation"]["icu_physician"][1]["content"]
            log, b_log = _model_entries(record), _model_entries(b_record)
            meta = record["metadata"]
            same = {
                f"system prompt == official arm {ref}'s": record["conversation"]["icu_physician"][0]["content"]
                                                         == b_record["conversation"]["icu_physician"][0]["content"],
                f"tools offered == official arm {ref}'s": meta.get("tools_offered")
                                                         == b_record["metadata"].get("tools_offered"),
                f"signal lines ({SIGNALS_WANT[arm]})": len(SIGNAL_LINE.findall(got)) == SIGNALS_WANT[arm],
                "no call-rule sentence" if arm not in ("S", "Q") else "the call-rule sentence once where there is a call":
                    got.count(CALL_RULE_SENTENCE) == (1 if arm in ("S", "Q") and b_log and b_log[0]["data"].get("call")
                                                      else 0),
            }
            if arm == "A":
                checks = {
                    "opening == official arm-A opening": got == b_open,
                    "no reading in the opening or the tool log": "Decision support" not in got and not log,
                    "metadata: arm A, no reading": meta.get("arm") == "A" and meta.get("reading_parts") is None
                        and meta.get("deterioration_model_given") is None,
                }
            else:
                if arm == "S":
                    has_history = bool(b_log and b_log[0]["data"].get("history"))
                    leak = [w for w in LEAK_E + LEAK_R if w not in got and (w != HISTORY_LINE or has_history)]
                    want_open, leak_name = with_call_rule(b_open), "holds every part arm B holds"
                    want_log = with_call_rule(b_log[0]["output"]) if len(b_log) == 1 else None
                else:
                    leak = [w for w in (LEAK_E if arm == "E" else LEAK_R) if w in got]
                    want_open, leak_name, want_log = expected_opening(b_open, arm), "no leak", None
                    if arm == "Q":              # arm R's expectation with the call-rule sentence (2026-12-19)
                        want_open = with_call_rule(want_open)
                checks = {
                    f"opening == expectation from the arm-B opening": got == want_open,
                    leak_name: not leak,
                    "metadata: arm and reading_parts": meta.get("arm") == arm
                        and meta.get("reading_parts") == RECORDED_PARTS[arm],
                    "tool log: the model's whole result, shown with the handoff": len(log) == 1 and len(b_log) == 1
                        and log[0]["data"] == b_log[0]["data"]
                        and log[0]["data"].get("shown") == "with the handoff",
                }
                if arm == "S":
                    checks["tool log: the reading == arm B's with the call-rule sentence"] = \
                        len(log) == 1 and log[0]["output"] == want_log
            checks.update(same)
        except Exception as exc:  # noqa: BLE001 - counted and reported
            failures.append((path.name, f"{type(exc).__name__}: {exc}"))
            continue
        for name, passed in checks.items():
            tally[(arm, name)] += passed
            if not passed:
                failures.append((path.name, name + (f" {leak}" if leak and name in ("no leak",
                                                                                   "holds every part arm B holds")
                                                     else "")))
    print(f"stored mode: {sum(arms.values())} records of arms {'/'.join(STORED_ARMS)} in {folder} ({dict(arms)}), "
          f"official records from {b_folder}")
    for (arm, name), passed in sorted(tally.items()):
        print(f"  {arm}: {name}: {passed} of {arms[arm]}")
    for name, why in failures[:20]:
        print(f"  FAIL {name}: {why}")
    # complete: the number expected, the same number in every arm found, and (--arms) exactly the arms expected
    complete = expect is None or (sum(arms.values()) == expect and len(set(arms.values())) == 1
                                  and (want_arms is None or set(arms) == set(want_arms)))
    if expect is not None:
        print(f"  records expected: {expect} (the same number per arm{', arms ' + want_arms if want_arms else ''}); "
              f"found {sum(arms.values())} {dict(arms)}: {'complete' if complete else 'NOT COMPLETE'}")
    ok = sum(arms.values()) > 0 and not failures and complete
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return ok


def windows():
    """The windows of the official Qwen4 runs, checked against the test plan's first three agent windows."""
    found = defaultdict(set)
    for path in OFFICIAL.glob("case_*_realistic_t*_status_none*.json"):
        m = re.fullmatch(r"case_(\d+)_realistic_t(\d+)_status_none(_armB)?\.json", path.name)
        assert m, path.name
        found[(int(m[1]), int(m[2]))].add("B" if m[3] else "A")
    assert all(arms == {"A", "B"} for arms in found.values()), "a window without both official arms"
    patients = json.loads((TEST_SET / "manifest.json").read_text())["patients"]
    stay_of = {p["alias"]: int(p["icustay_id"]) for p in patients}
    plan = json.loads(TEST_PLAN.read_text())["agent_windows"]
    planned = {(stay_of[a], int(w[1:])): a for a in [p["alias"] for p in patients] for w in plan[a][:3]}
    assert set(found) == set(planned), (f"official runs {len(found)} windows, plan {len(planned)}; "
                                        f"{len(set(found) ^ set(planned))} differ")
    return sorted((planned[k], *k) for k in found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--first", type=int, default=None, help="only the first n windows (a trial; not the check)")
    parser.add_argument("--example", default=None,
                        help="alias:cutoff whose R, E and S readings are printed (stdout)")
    parser.add_argument("--records", type=Path, default=None,
                        help="stored mode: a folder of arm-R/E or arm-A/S run records")
    parser.add_argument("--b-records", type=Path, default=OFFICIAL,
                        help="stored mode: the official runs of the same LLM to compare with")
    parser.add_argument("--expect", type=int, default=None,
                        help="stored mode: the number of records the folder must hold (the same number per arm)")
    parser.add_argument("--arms", default=None,
                        help="stored mode: the arms the folder must hold, e.g. RE or S (default: any of R, E, S, A)")
    args = parser.parse_args()
    if args.records:
        sys.exit(0 if check_stored(args.records.resolve(), args.b_records.resolve(), args.expect, args.arms) else 1)

    # The arms of the code under test are the plan's: B the whole reading, R and E the two cut ones, S (2026-12-18)
    # the whole reading with the call-rule sentence.
    sys.path.insert(0, str(PORT / "src"))
    sys.path.insert(0, str(PORT / "src" / "runs"))
    _init_worker()
    import mimic_vitals_model
    import run_mimic
    assert run_mimic.READING_PARTS == {"B": mimic_vitals_model.PARTS, "R": ("reading", "trust"),
                                       "E": ("explanation",),
                                       "S": (*mimic_vitals_model.PARTS, mimic_vitals_model.CALL_RULE),
                                       "Q": ("reading", "trust", mimic_vitals_model.CALL_RULE)}, \
        run_mimic.READING_PARTS
    assert all(list(run_mimic.READING_PARTS[arm]) == RECORDED_PARTS[arm] for arm in ("S", "Q"))

    jobs = windows()
    total, patients = len(jobs), len({j[0] for j in jobs})
    if args.first:
        jobs = jobs[:args.first]
    example = tuple(args.example.split(":")) if args.example else (jobs[0][0], str(jobs[0][2]))
    jobs = [(*j, (j[0], str(j[2])) == example) for j in jobs]
    print(f"{total} official windows ({len({j[0] for j in jobs})} patients); checking {len(jobs)} "
          f"with {args.workers} workers", flush=True)

    started, results = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(check_window, jobs, chunksize=1), 1):
            results.append(res)
            if i % 25 == 0 or i == len(jobs):
                bad = sum(r["error"] is not None or not all(r["ok"].values()) for r in results)
                print(f"  {i}/{len(jobs)} windows, {bad} with a failure, {(time.time() - started) / 60:.1f} min",
                      flush=True)
    results.sort(key=lambda r: (r["alias"], r["cutoff"]))

    n = len(results)
    errors = [r for r in results if r["error"]]
    names = list(dict.fromkeys(name for r in results for name in r["ok"]))
    lines = [f"# Ablation text check {date.today()} (tools/ablation_text_check.py)", "",
             f"Official windows: {total} (official_v2_qwen4, both arms present; = the test plan's first 3 agent "
             f"windows of {patients} patients). Checked: {n}"
             + ("" if n == total else f"  ** TRIAL: --first {args.first}, not the check **") + ".",
             f"Run path: run_mimic.run_case per window and arm, fake model (Finish at once), first request compared. "
             f"Wall time {(time.time() - started) / 60:.1f} min.", "",
             f"Windows that raised: {len(errors)}"]
    lines += [f"  - {r['alias']} stay {r['stay']} t={r['cutoff']}: {r['error']}" for r in errors[:10]]
    lines += ["", "## Comparisons (windows passing / windows checked)", ""]
    failed = bool(errors) or n != total
    for name in names:
        passing = sum(r["ok"].get(name, False) for r in results)
        lines.append(f"- {name}: {passing} of {n}")
        if passing != n:
            failed = True
            for r in [r for r in results if not r["ok"].get(name, False)][:5]:
                diff = r["first_diff"].get(name)
                lines.append(f"    - MISMATCH {r['alias']} stay {r['stay']} t={r['cutoff']}"
                             + (f": first difference at character {diff['offset']} (expected length "
                                f"{diff['len_expected']}, got {diff['len_got']})" if diff else ""))
    lines += ["", "## Leaks (openings holding a forbidden string)", ""]
    for arm, words, rule in (("E", LEAK_E, "none of"), ("R", LEAK_R, "none of"), ("Q", LEAK_R, "none of"),
                             ("A", LEAK_E + LEAK_R, "control: none of"),
                             ("B", LEAK_E + LEAK_R, "control: B lacking one of; the line of the earlier calls is "
                                                    "expected only where the result lists earlier half hours;"),
                             ("S", LEAK_E + LEAK_R, "control: S lacking one of, as B;")):
        hit = [r for r in results if r["leaks"].get(arm)]
        counts = Counter(w for r in results for w in r["leaks"].get(arm, []))
        lines.append(f"- {arm} ({rule} {', '.join(repr(w) for w in words)}): {len(hit)} of {n}"
                     + (f"  {dict(counts)}" if counts else ""))
        if hit and arm in ("E", "R", "Q", "A"):
            failed = True
            lines += [f"    - {r['alias']} stay {r['stay']} t={r['cutoff']}: {r['leaks'][arm]}" for r in hit[:5]]
        if hit and arm in ("B", "S"):
            failed = True
    first = [r for r in results if r["no_history"]]
    lines.append(f"- windows whose result lists no earlier half hour (no line of the earlier calls in B, R and S): "
                 f"{len(first)} of {n}" + (f", all at t = {sorted({r['cutoff'] for r in first})}" if first else ""))
    no_call = [r for r in results if r["no_call"]]
    lines.append(f"- windows whose result gives no call (no call line, so no call-rule sentence in S): "
                 f"{len(no_call)} of {n}")
    lines += ["", "## Signal lines per opening (arm: {count: windows})", ""]
    for arm in ARMS:
        dist = Counter(r["signals"].get(arm) for r in results if not r["error"])
        lines.append(f"- {arm}: {dict(sorted(dist.items(), key=lambda kv: (kv[0] is None, kv[0])))}")
    if any(r["signals"].get(arm) != k for r in results if not r["error"] for arm, k in SIGNALS_WANT.items()):
        failed = True
        lines.append(f"  ** a window with an unexpected number of signal lines (expected {SIGNALS_WANT}) **")
    lines += ["", f"RESULT: {'FAIL' if failed else 'PASS'}"]
    text = "\n".join(lines) + "\n"
    print("\n" + text)

    shown = next((r for r in results if r["example"]), None)
    if shown:
        print(f"--- example ({shown['alias']}, stay {shown['stay']}, t={shown['cutoff']}; stdout only) ---")
        for arm in ("R", "E", "S", "Q"):
            print(f"\n[arm {arm}: the reading section of the opening]\n{shown['example'][arm]}")
    if n == total:
        log = CHECKS / f"ablation_text_check_{date.today()}.log"
        log.write_text(text)
        print(f"\nlog: {log}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
