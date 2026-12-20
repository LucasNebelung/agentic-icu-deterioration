"""
Run the agent on one window of a MIMIC-III stay: it judges which way the patient is going over the 30 minutes ending
at --cutoff (status_assessment), with nobody on the line and the record cut at the window's end.

    python src/runs/run_mimic.py <icustay_id> --cutoff 510            # arm A
    python src/runs/run_mimic.py <icustay_id> --cutoff 510 --arm B    # with the deterioration model
    python src/runs/run_mimic.py <icustay_id> --cutoff 510 --arm R    # ablation: its reading without the explanation
    python src/runs/run_mimic.py <icustay_id> --cutoff 510 --arm E    # ablation: its explanation only
    python src/runs/run_mimic.py <icustay_id> --cutoff 510 --arm S    # post hoc rerun: arm B with the call-rule sentence
    python src/runs/run_mimic.py <icustay_id> --cutoff 510 --arm Q    # post hoc: arm R with the call-rule sentence

Fixed, as the thesis describes the runs: the time boundary of the status task (``status_assessment.STATUS_MODE``,
storage time enforced, no grace), the 30-minute window, 10 replies without a tool call and 30 tool calls before the
forced close. The options of the earlier ports (another boundary mode or grace, a simulated patient or referring
physician, the forecasting and benchmark framings, the charttime-only ablation) were removed on 2026-11-25 and
2026-12-03; git history keeps them.

Writes, next to each other:

* ``raw/traces/<stem>.jsonl``                every model call, verbatim
* ``raw/evaluable_outputs/<stem>.json``      conversation, tool log, boundary audit, the agent's answer and the
                                             Oracle's label for the window (attached after the run)
* an HTML render of the trace, via ``tools/render_trace.py``

The Oracle's label is attached to the *output*, never to the run: the agent's
:class:`~mimic_tool_execs.ToolContext` has no path to it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

import config  # noqa: E402
import mimic_availability as availability  # noqa: E402
from mimic_clock import tasked_clock  # noqa: E402
from mimic_handoff import build_handoff  # noqa: E402
from mimic_source import MimicSource  # noqa: E402
from mimic_tool_execs import TOOL_EXECUTORS, ToolContext  # noqa: E402
from paths import EVALUABLE_OUTPUTS_DIR, TRACES_DIR  # noqa: E402

#: The window the status label is about: 30 minutes ending at the cutoff, the Oracle's grid.
WINDOW_MINUTES = 30

#: The sentence of the DeteriorationModel description (mimic_tools) that announces what its reading holds, as the
#: official arm-B runs read it in the introduction of the reading (status-v22).
ANNOUNCE_ALL = ("It returns its probabilities, its call for this half hour and the three before, the signals that "
                "moved it most, and how well it did on patients it never saw.")
#: Post hoc ablation (PLAN_ABLATION.md 2.3, 2026-12-11): each arm announces only what it gets; nothing else is reworded.
ANNOUNCE_READING = ("It returns its probabilities, its call for this half hour and the three before, and how well it "
                    "did on patients it never saw.")
ANNOUNCE_EXPLANATION = "It returns the signals that moved it most."
#: The arms that are shown the deterioration model's reading with the handoff: arm letter -> (the blocks of
#: mimic_vitals_model.render it gets, the announcing sentence). B is the official arm, the whole reading; R (its
#: reading without the explanation) and E (the explanation only) are the post hoc ablation (PLAN_ABLATION.md 2.2).
#: Arm A is shown nothing. The single place the arm letters live: --arm, the file names, the run record and
#: tools/run_official_agents.py (which reads this dict's keys) follow it, so renaming an arm is one line here.
READINGS = {
    "B": (("reading", "explanation", "trust"), ANNOUNCE_ALL),
    "R": (("reading", "trust"), ANNOUNCE_READING),
    "E": (("explanation",), ANNOUNCE_EXPLANATION),
    # Post hoc rerun (2026-12-18): arm B as decided on 2026-12-07, i.e. its whole reading with
    # the call-rule sentence after the call (mimic_vitals_model.CALL_RULE), which no official reading carried. Nothing
    # else differs from arm B: same blocks, same announcing sentence, same tools and prompts.
    "S": (("reading", "explanation", "trust", "call_rule"), ANNOUNCE_ALL),
    # Post hoc (2026-12-19): arm R with the same call-rule sentence, so that the ablation can be set beside arm S
    # (R is to B as Q is to S). Nothing else differs from arm R. E carries no call, so it needs no such twin.
    "Q": (("reading", "trust", "call_rule"), ANNOUNCE_READING),
}
#: arm letter -> the blocks of the reading it is shown
READING_PARTS = {arm: parts for arm, (parts, _) in READINGS.items()}
#: Every arm --arm takes (the agent's runs; mimic_tools.ARMS is the physician console's).
AGENT_ARMS = ("A", *READINGS)


def build_planner(client, model: str, routine_prompt: str):
    """The planning call: no tools, and the only call that thinks. ``routine_prompt`` is the status routine."""
    from llm_compat import create_completion

    routine = routine_prompt

    def plan(context: str) -> str:
        response = create_completion(
            client,
            model=model,
            messages=[{"role": "user", "content": f"{routine}\n\n{context}"}],
            seed=config.LLM_SEED,
            # Not config.SERVICE_TIER: this is the one call flex will not
            # schedule, because it is the only one carrying reasoning effort.
            service_tier=config.PLANNING_SERVICE_TIER,
            reasoning_effort=config.REASONING_EFFORT_PLANNING,
            label="planning",
            thinking=True,
        )
        return response.choices[0].message.content or ""

    return plan


#: The Oracle's label for a window lives with the status task (status_assessment), where
#: the physician console reads it too - after a case is closed, never during one.
from status_assessment import ICU_GOLD_RUNS, clock_hm, oracle_record  # noqa: E402,F401


def model_shown(stay_id: int, clock, context, arm: str = "B") -> str:
    """Arm B (status-v22): the deterioration model's reading of the half hour that has just ended, given with the
    handoff - the tool's own description, then what the DeteriorationModel tool returns, word for word.

    Arms R and E (post hoc ablation, 2026-12-11): the same, with only the blocks of READINGS[arm] printed and the
    description's announcing sentence replaced by the arm's own; arm B's text is the official one. The tool log keeps
    the model's whole result in every arm (the analysis needs its call and probabilities also where they were not
    shown); nothing of the log reaches the agent.

    Arm S (post hoc rerun, 2026-12-18): arm B's text with the call-rule sentence after the call line, as decided on
    2026-12-07; the official arm B never carried it (PLAN_ABLATION.md 11.6). Arm Q (post hoc, 2026-12-19): arm R's
    text with the same sentence.

    Status-v22 (2026-12-08): offered as a tool, MedGemma 2 read it in about
    half of the arm-B validation runs, mostly as one of its last reads, whether it stood last (2026-12-07) or first
    (status-v21) in the list, so half of arm B was arm A. Shown, every arm-B run sees it; tried on 2026-12-07 as
    MIRA_ARM_B_PUSH (55a9083). Recorded like the tool's access: one access at the edge of the half hour, and the
    reading in the tool log.
    """
    import mimic_tools as tool_models
    import mimic_vitals_model as vitals_model

    parts, announce = READINGS[arm]
    result = vitals_model.assessment(stay_id, clock.context_cutoff)
    clock.record("DeteriorationModel", "deterioration model", clock.context_cutoff, "context" if result else "denied")
    out = vitals_model.render(result, clock.context_cutoff, parts)
    context.log("DeteriorationModel", {}, out,
                data={"kind": "deterioration_model", "shown": "with the handoff", **(result or {})})
    about = " ".join(tool_models.DeteriorationModel.__doc__.split("\n\n", 1)[1].split())
    if about.count(ANNOUNCE_ALL) != 1:
        raise AssertionError(f"the DeteriorationModel description holds its announcing sentence "
                             f"{about.count(ANNOUNCE_ALL)} times, not once: {ANNOUNCE_ALL!r}")
    about = about.replace(ANNOUNCE_ALL, announce)
    return f"\n\nDecision support: the deterioration model's reading of this half hour. {about}\n\n{out}"


def status_record(stay_id: int, cutoff: int, window_minutes: int, context) -> dict:
    """The agent's status verdict beside the teacher's, for evaluation only."""
    answered = next(
        (entry["arguments"].get("status")
         for entry in reversed(context.tool_log)
         if entry["tool"].startswith("Finish") and isinstance(entry.get("arguments"), dict)),
        None,
    )
    student = None
    if isinstance(answered, dict):
        student = {
            "patient_status": answered.get("patient_status"),
            "domain_status": answered.get("domain_status"),
            "key_evidence": answered.get("key_evidence"),
            "what_would_change_this": answered.get("what_would_change_this"),
            "acute_problems_assessable": answered.get("acute_problems_assessable"),
            "acute_problems": answered.get("acute_problems"),
            "time_critical": answered.get("time_critical"),
            "recommended_actions": answered.get("recommended_actions"),
        }
    oracle = oracle_record(stay_id, cutoff, window_minutes)
    agreement = None
    if student and oracle:
        agreement = {
            "overall": (student["patient_status"] or {}).get("label")
                       == oracle["patient_status"]["label"],
            "domains": {
                domain: (student["domain_status"] or {}).get(domain, {}).get("label")
                        == oracle["domain_status"][domain]["label"]
                for domain in oracle["domain_status"]
            },
            "time_critical": ((student.get("time_critical") or {}).get("label")
                              == oracle["time_critical"]["label"]
                              if oracle.get("time_critical") else None),
        }
    return {"window_id": f"w{cutoff:05d}",
            "window_start_min": cutoff - window_minutes,
            "window_end_min": cutoff,
            "student": student, "oracle": oracle, "agreement": agreement}


async def run_case(
    stay_id: int,
    cutoff: int,
    *,
    arm: str = "A",
    max_steps: int = 10,
    max_tool_calls: int = 30,
) -> dict:
    from openai import pydantic_function_tool

    import mimic_tools as tool_models
    import mimic_vitals_model
    import status_assessment as status
    from mimic_assistants import ICUPhysician, Silence, inline_refs
    from routines_mimic import medical_system_prompt, tool_catalogue

    if arm not in AGENT_ARMS:
        raise ValueError(f"arm {arm!r}: use one of {AGENT_ARMS}")
    if arm in READINGS:
        # Arm B reads one fixed table, the official model's (mimic_vitals_model.PREDICTIONS). Without it the tool
        # could only say it has no reading, so the run would test nothing: stop before anything is spent.
        # The same for every arm shown the reading (B, and the ablation's R and E).
        if not mimic_vitals_model.PREDICTIONS.exists():
            raise SystemExit(f"arm {arm} needs the deterioration model's table {mimic_vitals_model.PREDICTIONS} "
                             "(lightgbm_deterioration_model/LightGBM_Deterioration_Model.ipynb writes it)")

    source = MimicSource()
    stay = source.load_stay(stay_id)
    # ONE boundary: the window end is the prediction time, an ordered result that resolves after it is a future
    # observation (result_horizon 0), the lookback reaches before ICU admission, and a value counts only once it
    # was stored by the window end (grace 0) - the Oracle's availability rule.
    clock = tasked_clock(stay_id, stay.intime, cutoff, mode=status.STATUS_MODE, grace=status.STATUS_GRACE)
    context = ToolContext(stay=stay, clock=clock)
    packet = build_handoff(stay, clock)

    client = config.make_client()
    model = config.active_model()
    # Finish carries the status answer (status_assessment.status_finish_model).
    finish_model = status.status_finish_model(tool_models.Finish)
    # Both arms: the eight reading tools. Arm B is given the deterioration model's reading with the handoff
    # (model_shown, status-v22, 2026-12-08); as a tool, first in the list (status-v21), MedGemma 2 read it in
    # about half of the arm-B runs. tools_for_arm("B") - the tool - stays the physician console's arm B.
    agent_tools = [finish_model if t is tool_models.Finish else t for t in tool_models.tools_for_arm("A")]
    # Definitions inlined: MedGemma 2's chat template does not render $defs (mimic_assistants.inline_refs).
    schemas = [inline_refs(pydantic_function_tool(t)) for t in agent_tools]
    schemas.append(inline_refs(pydantic_function_tool(tool_models.Plan)))
    # Only the offered tools can run: an arm-A agent that writes "DeteriorationModel" anyway gets "No tool named ..."
    # (until 2026-12-03 every executor was reachable by name, whatever the arm offered).
    executors = {t.__name__: TOOL_EXECUTORS[t.__name__] for t in agent_tools if t is not finish_model}
    executors[finish_model.__name__] = TOOL_EXECUTORS["Finish"]

    window_start = cutoff - WINDOW_MINUTES
    instructions = medical_system_prompt(
        arrival_note=status.arrival_note(cutoff),
        clock_note=status.clock_note(cutoff),
        task_statement=status.STATUS_TASK_STATEMENT,
        task_sections=status.status_task_sections(window_start, cutoff),
    )

    physician = ICUPhysician(
        client=client,
        model=model,
        instructions=instructions,
        completion_prompt=status.STATUS_COMPLETION_PROMPT,
        tools=schemas,
        executors=executors,
        context=context,
        # The planner reasons without tools, so it is told which exist - the
        # same list the agent is offered, rendered from the same models.
        planner=build_planner(
            client, config.active_reasoning_model(),
            status.STATUS_ROUTINE_PROMPT + "\n\n" + tool_catalogue(agent_tools)),
        temperature=config.MEDICAL_ASSISTANT_TEMPERATURE,
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
        # Finish is checked against its schema, as the console checks its form (2026-12-07).
        finish_model=finish_model,
    )
    other = Silence()

    ask = (f"Assess them and tell me which way they are going over the half "
           f"hour from {clock_hm(window_start)} to "
           f"{clock_hm(cutoff)} after ICU admission, assessed at "
           f"its end - improving, stable or deteriorating.")
    shown = model_shown(stay_id, clock, context, arm) if arm in READINGS else ""
    opening = (f"{packet.as_text()}{shown}\n\nYou are taking over this patient's care now. Nobody else is on the "
               f"line; you have the record and the reading tools. {ask}")

    started = time.time()
    turn = await physician.chat(opening)
    while turn.kind != "terminated" and not physician.closed:
        reply = await other.chat(turn.text)
        turn = await physician.chat(reply.text)
    elapsed = time.time() - started

    audit = clock.audit()
    status_block = status_record(stay_id, cutoff, WINDOW_MINUTES, context)

    return {
        "metadata": {
            "icustay_id": stay_id,
            "subject_id": stay.subject_id,
            "hadm_id": stay.hadm_id,
            "source_system": stay.dbsource,
            "care_unit": stay.care_unit,
            "boundary_mode": status.STATUS_MODE,
            "enforce_storetime": clock.enforce_storetime,
            "prediction_time_minutes": cutoff,
            "window_minutes": WINDOW_MINUTES,
            "arm": arm,
            # What the agent was offered, Plan and Finish included, as the physician console records it. MIRA saved
            # only the planner's list (patient_context.tools = tools_for_planning_routine, without Plan); that list
            # is planner_tools.
            "tools_offered": [s["function"]["name"] for s in schemas],
            "planner_tools": [t.__name__ for t in agent_tools],
            "deterioration_model_table": str(mimic_vitals_model.PREDICTIONS) if arm in READINGS else None,
            # arm B: the model's reading shown with the handoff (status-v22; status-v21: "tool", listed first)
            "deterioration_model_given": "shown with the handoff" if arm in READINGS else None,
            # the blocks of the reading the arm was shown (post hoc ablation, 2026-12-11); None in arm A
            "reading_parts": list(READING_PARTS[arm]) if arm in READINGS else None,
            "status_prompt_provenance": status.verify_upstream(),
            "result_horizon_minutes": clock.result_horizon,
            "lookback_minutes": clock.lookback,
            "assessment_grace_minutes": clock.assessment_grace,
            "availability_rule": availability.describe(),
            "model": model,
            "planner_model": config.active_reasoning_model(),
            "seed": config.LLM_SEED,
            "max_steps": max_steps,
            "max_tool_calls": max_tool_calls,
            "attempt": int(os.environ.get("MIRA_RUN_ATTEMPT", "1")),
            "elapsed_seconds": round(elapsed, 1),
            # replies without a tool call (each answered by the note that nobody is on the line)
            "spoken_turns": physician.global_step,
            "tool_calls": physician.tool_call_idx,
            # True only if the agent called Finish itself; a forced close names its limit.
            "finished_by_agent": physician.finished_by_agent,
            "forced_finish": physician.forced_finish,
            # tools other than Finish the forced close was answered with (not run; the server let them through)
            "forced_close_refused": physician.forced_refused,
            # Finish calls not recorded because their arguments did not fit the schema: per call, the fields named
            "finish_rejected": physician.finish_rejected,
            # 2026-12-08: a Finish recorded as written after three refusals or as the last forced call, with its
            # faults; and fields of the recorded Finish at a place the schema does not have (dropped)
            "finish_recorded_with_faults": physician.finish_recorded_with_faults,
            "finish_extra_fields": physician.finish_extra_fields,
            # the planning call's effort level (Qwen4 only); None = the chat template's default
            "planning_effort": os.environ.get("MIRA_MIMIC_VLLM_PLANNING_EFFORT") or None,
            "wrap_up_prompted": physician.wrap_up_prompted,
            "finish_logged": any(e["tool"].startswith("Finish") for e in context.tool_log),
            "answered": status_block["student"] is not None,
            "cohort_warnings": source.cohort_warnings,
        },
        "handoff": packet.to_dict(),
        "boundary": {
            "describe": clock.describe(),
            "violations": audit["violations"],
            "late_entry_accesses": audit["late_entry_accesses"],
            "stale_accesses": len(audit["stale_accesses"]),
            "n_accesses": audit["n_accesses"],
            "max_offset_served": audit["max_offset_served"],
            "accesses": audit["accesses"],
        },
        "conversation": {
            "icu_physician": physician.message_history,
            "nobody": other.message_history,
        },
        "tool_log": context.tool_log,
        # Evaluation only: read from files no tool can reach, after the agent has finished and cannot act on them.
        "status": status_block,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stay_id", type=int, help="ICUSTAYS.icustay_id")
    parser.add_argument("--cutoff", type=int, required=True,
                        help="the END of the window being judged, in minutes from ICU admission "
                             "(Oracle window w00240 is --cutoff 240); on the 30-minute grid")
    parser.add_argument("--arm", default="A", choices=list(AGENT_ARMS),
                        help="A: the eight reading tools. "
                             + " ".join(f"{a}: the same, and the LightGBM deterioration model's reading with the "
                                        f"handoff ({', '.join(parts)})." for a, parts in READING_PARTS.items()))
    # 10 replies without a tool call (MIRA's turns) and 30 tool calls in all, then the forced close (2026-12-03:
    # the default was 12 here and 10 in the batch runners). A run that reads every source once, plans before and
    # after reading and finishes needs about half of 30; 574 development runs used at most 20 (median 16).
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-tool-calls", type=int, default=30)
    args = parser.parse_args()
    if args.cutoff <= 0 or args.cutoff % WINDOW_MINUTES:
        raise SystemExit(f"--cutoff {args.cutoff} is not on the {WINDOW_MINUTES}-minute grid the Oracle labels on")

    # The file names keep the shape of the earlier runs ("realistic" boundary, "_none" for nobody on the line), so
    # readers and the official runner find old and new runs the same way.
    stem = f"case_{args.stay_id}_realistic_t{args.cutoff}_status_none" + ("" if args.arm == "A" else f"_arm{args.arm}")

    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    trace = TRACES_DIR / f"{stem}.jsonl"
    if trace.exists():
        trace.unlink()
    os.environ["MIRA_TRACE_FILE"] = str(trace)

    result = asyncio.run(run_case(args.stay_id, args.cutoff, arm=args.arm, max_steps=args.max_steps,
                                  max_tool_calls=args.max_tool_calls))

    out_dir = Path(EVALUABLE_OUTPUTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    # The HTML render of the trace. Guarded: a run that has already been paid
    # for must not be lost because a renderer raised on an edge case, so a
    # failure here is reported and swallowed.
    rendered = None
    if trace.exists():
        try:
            sys.path.insert(0, str(SRC.parent / "tools"))
            import render_trace
            render_trace.main(str(trace))
            rendered = trace.with_suffix(".html")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! trace render failed ({type(exc).__name__}: {exc})")

    if rendered and rendered.exists():
        print(f"  render: {rendered}")
    status_result = result.get("status")
    meta, boundary = result["metadata"], result["boundary"]
    for warning in meta["cohort_warnings"]:
        print(f"  ! {warning}")
    print(f"\ncase {args.stay_id} (arm {args.arm}, window end t={args.cutoff} min, {meta['source_system']})")
    print(f"  tool calls     : {meta['tool_calls']}  in {meta['elapsed_seconds']}s")
    print(f"  spoken turns   : {meta['spoken_turns']}")
    closed_by = {None: "agent", "step_limit": "forced close at the step limit",
                 "tool_call_limit": "forced close at the tool-call limit"}.get(meta["forced_finish"])
    print(f"  finished by    : {closed_by}{'' if meta['answered'] else '  (NO ANSWER)'}")
    print(f"  data accesses  : {boundary['n_accesses']}")
    print(f"  max offset     : {boundary['max_offset_served']} min")
    print(f"  violations     : {len(boundary['violations'])}")
    print(f"  late entries   : {len(boundary['late_entry_accesses'])}"
          f"  (charttime in window, storetime not)")
    if status_result:
        student = (status_result.get("student") or {}).get("patient_status") or {}
        oracle = status_result.get("oracle")
        print(f"\n  status {status_result['window_id']} "
              f"({status_result['window_start_min']}-{status_result['window_end_min']} min)")
        print(f"    agent (blinded)   : {student.get('label', 'not answered')}")
        if oracle:
            print(f"    oracle (hindsight): {oracle['patient_status']['label']}"
                  f"   [{oracle['source_run']}/{oracle['alias']}]")
            domains = (status_result.get("agreement") or {}).get("domains") or {}
            for domain, agreed in domains.items():
                s_label = ((status_result["student"] or {}).get("domain_status")
                           or {}).get(domain, {}).get("label")
                print(f"      {domain:16} {str(s_label):<18} vs "
                      f"{oracle['domain_status'][domain]['label']:<18} "
                      f"{'agree' if agreed else 'DIFFER'}")
        else:
            print("    oracle (hindsight): no label for this window")
    print(f"\n  transcript : {out}")
    print(f"  trace      : {trace}")


if __name__ == "__main__":
    main()
