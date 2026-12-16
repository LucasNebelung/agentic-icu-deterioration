"""
The agent's loop: ``ICUPhysician``, the agent under test, and ``Silence``, which answers it.

The agent holds the tools, reads what it needs and closes the case with ``Finish``. Nobody is on the line: a reply
without a tool call is answered with a fixed note, as the physician console has no one to ask either. MIRA's
simulated patient and the referring physician of the earlier ports were removed on 2026-12-03.

Control flow follows MIRA's ``assistants.py``: a tool call does not consume a turn, and on running out of turns
the agent is told to wrap up and then forced to call ``Finish``.

Two limits close a run that does not close itself (2026-12-03): ``max_steps`` replies without a tool call
(MIRA's turns) and ``max_tool_calls`` tool calls in all. MIRA had only the first; with nobody on the line a run
that calls tools without end never reaches it. Either limit ends in the same forced close: the wrap-up prompt,
then a call that may only be ``Finish``. ``forced_finish`` records which limit closed the run, and only a run
that called ``Finish`` without being forced counts as finished by the agent. Not every server enforces that call
(2026-12-07): vLLM 0.34.0's Gemma 4 tool parser lets the model write its own tool-call syntax and so applies no
constraint for a required or named tool choice, and MedGemma 2 answered the forced call with a reading tool. Such a
call is not run; the agent is told that only Finish is left and asked again, at most three forced calls in all.

The answer is checked as the physician console checks its form (2026-12-07): a Finish whose arguments do not
fit its schema (a required field missing, a label outside its choices, text where an object belongs) is not
recorded; the agent is told which fields to fix and calls Finish again, within the same limits. Until then a
Finish was recorded as written, so an answer without its status closed the run unanswered and an incomplete
problem list was kept. The tool schemas go out with their definitions inlined (``inline_refs``): Gemma 4's chat
template (MedGemma 2) renders a tool's parameters but not its ``$defs``, so the fields of an acute problem never
reached that model.

Thinking (self-hosted Qwen): the agent's own calls run without it, the planning call with it - MIRA's split,
where o1 wrote the plans and GPT-4o chose the tools and gave the answer.

Two things differ from MIRA beyond the task:

*   **Tools receive a** :class:`~mimic_tool_execs.ToolContext`, not a splatted
    patient-context dict.  MIRA merged the whole context into every tool's
    keyword arguments, which meant a tool could reach anything the context
    held.  Here the context carries the stay, the clock and the log, and
    nothing else - ground truth is not in it and cannot be reached from a tool.
*   **Every tool result is traced** with the clock's access count at that
    point, so the audit can be reconstructed per turn rather than only in
    total.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from config import LLM_SEED, SERVICE_TIER
from mimic_tool_execs import ToolContext
from llm_compat import create_completion, trace_tool_result


def _is_finish(name: str) -> bool:
    """Is this the closing tool, whatever it is called this run?

    A benchmark run swaps ``Finish`` for a generated subclass carrying the
    required probability field, and that subclass has a different name -
    ``FinishARF4h``, ``Finishmortality48h``. Matching the literal string meant
    ``completed_called`` was never set on a tasked run, so the agent ran to
    ``max_steps`` and was then force-closed with a tool list that no longer
    contained anything matching, i.e. no close at all. The prefix is the
    contract: the status answer is offered as ``Finish`` since status-v20
    (``FinishStatus`` before; status_assessment.status_finish_model), and older
    tool logs carry the old name.
    """
    return name.startswith("Finish")


def inline_refs(tool: dict) -> dict:
    """A tool schema with every ``$ref`` replaced by its definition and ``$defs`` dropped (2026-12-07).

    ``pydantic_function_tool`` inlines a nested model only where the field carries its own description; a list
    item stays ``{"$ref": "#/$defs/Problem"}``. Gemma 4's chat template (MedGemma 2) renders a tool's parameters
    but not ``$defs``, so that model was offered the acute-problem list without the fields of a problem, and in
    all 120 validation runs of 2026-12-07 it wrote three of the six. Qwen4's template prints the JSON whole.
    Inlined, every template shows the same fields; the content does not change.
    """
    tool = copy.deepcopy(tool)
    parameters = tool["function"]["parameters"]
    definitions = parameters.pop("$defs", {})

    def resolve(node, depth=0):
        if depth > 32:
            raise ValueError("tool schema nests too deeply (a recursive model?)")
        if isinstance(node, list):
            return [resolve(item, depth + 1) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = copy.deepcopy(definitions[node["$ref"].rsplit("/", 1)[-1]])
            node = {**target, **{key: value for key, value in node.items() if key != "$ref"}}
        return {key: resolve(value, depth + 1) for key, value in node.items()}

    tool["function"]["parameters"] = resolve(parameters)
    return tool


#: How a schema error reads to the agent, by pydantic's error type; other types keep pydantic's message.
_FIELD_PROBLEMS = {
    "missing": "missing",
    "model_type": "must be an object with its own fields",
    "dict_type": "must be an object with its own fields",
    "model_attributes_type": "must be an object with its own fields",
    "list_type": "must be a list",
    "string_type": "must be text",
    "bool_type": "must be true or false",
    "bool_parsing": "must be true or false",
}


@functools.lru_cache(maxsize=None)
def _finish_schema(model: type[BaseModel]) -> tuple[dict, dict[str, tuple[str, ...]]]:
    """The model's JSON schema with its definitions inlined, and per field name every path the schema has it at
    (``[n]`` for a list item)."""
    schema = inline_refs({"function": {"parameters": model.model_json_schema()}})["function"]["parameters"]
    where: dict[str, list[str]] = {}

    def walk(node: dict, path: str) -> None:
        for branch in node.get("anyOf") or []:
            walk(branch, path)
        if node.get("type") == "array":
            walk(node.get("items") or {}, path + "[n]")
        for key, sub in (node.get("properties") or {}).items():
            here = f"{path}.{key}".lstrip(".")
            where.setdefault(key, []).append(here)
            walk(sub, here)

    walk(schema, "")
    return schema, {key: tuple(paths) for key, paths in where.items()}


def _branch(node: dict, value: Any) -> dict:
    """The part of a schema node that fits the value's kind (an optional field's schema is anyOf [..., null])."""
    kind = "object" if isinstance(value, dict) else "array" if isinstance(value, list) else None
    for branch in [node, *(node.get("anyOf") or [])]:
        if kind and branch.get("type") == kind:
            return branch
    return node


def finish_extra_fields(model: type[BaseModel], arguments: Any) -> list[tuple[str, str]]:
    """Fields the arguments carry where the schema has none, as (path, name): pydantic ignores them, so a field
    written at the wrong place reads as missing at the right one (MedGemma 2, 2026-12-07: ``uncertainty`` inside
    ``status``, ``what_would_change_this`` beside it)."""
    schema, _ = _finish_schema(model)
    extra: list[tuple[str, str]] = []

    def walk(value: Any, node: dict, path: str) -> None:
        node = _branch(node, value)
        if isinstance(value, dict):
            properties = node.get("properties") or {}
            for key, sub in value.items():
                here = f"{path}.{key}".lstrip(".")
                if key in properties:
                    walk(sub, properties[key], here)
                else:
                    extra.append((here, key))
        elif isinstance(value, list) and node.get("type") == "array":
            for index, item in enumerate(value):
                walk(item, node.get("items") or {}, f"{path}[{index}]")

    walk(arguments, schema, "")
    return extra


def _at(path: str) -> str:
    return f"{path} (at the top level)" if "." not in path and "[" not in path else path


def finish_problems(model: type[BaseModel], arguments: Any) -> list[str]:
    """Where Finish's arguments fail its schema: one line per field, its path and what is wrong, never the value.

    Since 2026-12-08 a missing field that was written somewhere else says where it was written, and a field
    at a place the schema does not have says where it belongs, if it belongs at one place only. Such a stray field is
    named only with the faults it explains or beside other faults; alone it is no fault (``finish_extra_fields``)."""
    try:
        model.model_validate(arguments)
    except ValidationError as exc:
        _, where = _finish_schema(model)
        extra = finish_extra_fields(model, arguments) if isinstance(arguments, dict) else []
        explained: set[str] = set()
        lines = []
        for error in exc.errors(include_url=False, include_input=False):
            path = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in error["loc"]).lstrip(".")
            if error["type"] == "literal_error":
                problem = f"must be one of {(error.get('ctx') or {}).get('expected', 'its choices')}"
            else:
                problem = _FIELD_PROBLEMS.get(error["type"], error["msg"])
            line = f"{_at(path) if path else 'the arguments'}: {problem}"
            if error["type"] == "missing" and error["loc"]:
                written = [p for p, key in extra if key == error["loc"][-1] and p not in explained]
                if written:
                    explained.add(written[0])
                    line += f" - you wrote it at {written[0]}; it belongs at {path}"
            lines.append(line)
        for path, key in extra:
            if path in explained:
                continue
            belongs = where.get(key) or ()
            lines.append(f"{path}: not a field there" + (f" - {key} belongs at {_at(belongs[0])}"
                                                          if len(belongs) == 1 else ""))
        return lines
    return []


@dataclass
class Turn:
    """One speaker's output: prose, a tool call, or the end of the case."""

    speaker: str
    kind: Literal["message", "tool_call", "terminated"]
    text: Optional[str] = None


class Silence:
    """Nobody on the line: the physician console's action space.

    The physicians' action-space console (a development tool, not published) gives the physician the reading tools,
    Plan and ``Finish`` and nothing else - there is nobody to ask. A message the agent writes instead of calling a
    tool is answered with a fixed line and kept in the history, so an agent that *tried* to talk is still visible
    in the record.
    """

    NAME = "Nobody"
    REPLY = ("Nobody is on the line. Continue with the reading tools, or call "
             "Finish.")

    def __init__(self) -> None:
        self.name = self.NAME
        self.message_history: list[dict[str, Any]] = [
            {"role": "system", "content": "(nobody on the line)"}]

    async def chat(self, new_input: Optional[str]) -> Turn:
        if new_input:
            self.message_history.append({"role": "user", "content": new_input})
        self.message_history.append({"role": "assistant", "content": self.REPLY})
        return Turn(speaker=self.NAME, kind="message", text=self.REPLY)


class ICUPhysician:
    """The admitting intensivist: the agent under evaluation."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        instructions: str,
        completion_prompt: str,
        tools: list[dict],
        executors: dict[str, Callable],
        context: ToolContext,
        planner: Optional[Callable[[str], str]] = None,
        name: str = "ICU Physician",
        temperature: float = 0.05,
        max_steps: int = 10,
        max_tool_calls: int = 30,
        finish_model: Optional[type[BaseModel]] = None,
    ) -> None:
        self.client = client
        self.model = model
        self.name = name
        self.temperature = temperature
        self.tools = tools
        self.executors = executors
        self.context = context
        self.planner = planner
        self.completion_prompt = completion_prompt
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls

        self.message_history: list[dict[str, Any]] = [
            {"role": "system", "content": instructions}
        ]
        self.current_step = 0
        self.global_step = 0
        #: Tool calls so far, Plan and the forced Finish included.
        self.tool_call_idx = 0
        #: The Finish executor ran: an answer is on record (the agent's own or the forced one).
        self.completed_called = False
        #: None, or the limit that forced the close: "step_limit" or "tool_call_limit".
        self.forced_finish: Optional[str] = None
        #: Tools other than Finish that the forced close was answered with; none of them ran.
        self.forced_refused: list[str] = []
        #: The schema Finish's arguments are checked against (None: not checked).
        self.finish_model = finish_model
        #: Finish calls not recorded because their arguments did not fit the schema: per call, the fields named.
        self.finish_rejected: list[list[str]] = []
        #: The faults of a Finish recorded as written after FINISH_REFUSALS refusals, or as the last forced call.
        self.finish_recorded_with_faults: Optional[list[str]] = None
        #: Fields of the recorded Finish at a place the schema does not have (dropped, never scored).
        self.finish_extra_fields: list[str] = []
        self._last_forced_call = False
        self.wrap_up_prompted = False
        self.check_enabled = True
        self.is_last_round = False

    @property
    def closed(self) -> bool:
        """The run is over: Finish is on record, or the forced close has been tried."""
        return self.completed_called or self.forced_finish is not None

    @property
    def finished_by_agent(self) -> bool:
        """The agent called Finish itself, without the forced call."""
        return self.completed_called and self.forced_finish is None

    # -- one API call -----------------------------------------------------

    async def _completion(
        self,
        new_input: Optional[str],
        *,
        tools: Optional[list[dict]] = None,
        tool_choice: str = "auto",
        finish_only: bool = False,
    ) -> Turn:
        if new_input:
            self.message_history.append({"role": "user", "content": new_input})

        response = await asyncio.to_thread(
            create_completion,
            self.client,
            model=self.model,
            messages=self.message_history,
            temperature=self.temperature,
            seed=LLM_SEED,
            service_tier=SERVICE_TIER,
            tools=tools if tools is not None else self.tools,
            tool_choice=tool_choice,
            parallel_tool_calls=False,
            label=f"{self.name}:tools",
            thinking=False,
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            self.message_history.append(
                {"role": "assistant", "content": message.content or ""}
            )
            return Turn(speaker=self.name, kind="message", text=message.content or "")

        for tool_call in tool_calls:
            self.tool_call_idx += 1
            call_id = f"tool_call_{self.tool_call_idx}"
            self.message_history.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                    ],
                }
            )
            if finish_only and not _is_finish(tool_call.function.name):
                # The forced close: a tool other than Finish does not run (the server let it through).
                self.forced_refused.append(tool_call.function.name)
                result = self.FINISH_ONLY_NOTE.format(name=tool_call.function.name)
            else:
                result = await self._execute(tool_call)
            trace_tool_result(call_id, tool_call.function.name, result)
            self.message_history.append(
                {
                    "tool_call_id": call_id,
                    "role": "tool",
                    "name": tool_call.function.name,
                    "content": str(result),
                }
            )

        return Turn(speaker=self.name, kind="tool_call")

    # -- tool dispatch ----------------------------------------------------

    async def _execute(self, tool_call) -> str:
        name = tool_call.function.name
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Invalid arguments for {name}: {exc}"

        if name == "Plan":
            return self._plan(arguments)

        executor = self.executors.get(name)
        if executor is None:
            return (
                f"No tool named {name}. Available tools: "
                f"{', '.join(sorted(self.executors) + ['Plan'])}."
            )

        if _is_finish(name) and self.finish_model is not None:
            problems = finish_problems(self.finish_model, arguments)
            if problems and (len(self.finish_rejected) >= self.FINISH_REFUSALS or self._last_forced_call):
                # Recorded as written (2026-12-08): the check must never cost a run that the code before it
                # (44fc646) would have answered. What is missing stays missing; the faults go into the metadata.
                self.finish_recorded_with_faults = problems
            elif problems:
                # As the physician console refuses a form with a required field empty: nothing is recorded and
                # the agent is told what to fix (in the forced close, the next forced call follows).
                self.finish_rejected.append(problems)
                shown = problems[: self.FINISH_PROBLEMS_SHOWN]
                more = len(problems) - len(shown)
                return self.FINISH_REJECTED.format(
                    problems="\n".join(f"- {line}" for line in shown) + (f"\n- and {more} more" if more else ""))
            if isinstance(arguments, dict):
                self.finish_extra_fields = [path for path, _ in finish_extra_fields(self.finish_model, arguments)]

        try:
            result = await executor(self.context, **arguments)
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent, not raised
            return f"Runtime error in {name}: {exc}"

        if _is_finish(name):
            # The executor has already written the tool_log entry. Writing a
            # second one here put two "Finish" rows in every evaluable output,
            # which any scoring pass that iterates the log would double-count.
            self.completed_called = True
        return result

    #: What the agent reads when the planning call returns no text (cut off at the output limit while thinking).
    EMPTY_PLAN = "The planning step returned no plan."

    def _plan(self, arguments: dict) -> str:
        """The planning step, as its own model call without tools.

        Separated as in MIRA, where a reasoning model (o1) wrote the plan and the
        agent's own model (GPT-4o) did not reason: the planning call is the only
        one that thinks. The plan comes back as text and re-enters the
        conversation as a tool result; its thinking does not.
        """
        if self.planner is None:
            return "Planning is unavailable in this run."
        transcript = format_conversation(self.message_history)
        understanding = arguments.get("current_understanding", "")
        plan = self.planner(
            f"{transcript}\n\nThe agent's current understanding:\n{understanding}"
        )
        if not plan.strip():
            plan = self.EMPTY_PLAN
        self.context.log("Plan", arguments, plan)
        return plan

    # -- turn -------------------------------------------------------------

    async def chat(self, new_input: Optional[str]) -> Turn:
        """Take one turn, absorbing tool calls up to ``max_tool_calls`` in the run."""
        self.current_step = 0
        while self._should_continue():
            self.current_step += 1
            turn = await self._completion(new_input if self.current_step == 1 else None)
            if turn.kind == "tool_call":
                if self.completed_called:
                    # Finish is on record: the case is closed, also in the wrap-up round (MIRA asked once more).
                    return Turn(speaker=self.name, kind="terminated")
                if self.tool_call_idx >= self.max_tool_calls:
                    await self._force_finish("tool_call_limit")
                    return Turn(speaker=self.name, kind="terminated")
                continue

            self.global_step += 1
            if self.is_last_round and not self.completed_called:
                # Out of turns and still not finished: force the close so the run
                # ends with an answer on record rather than trailing off.
                await self._force_finish("step_limit")
            return turn

        if self.closed:
            return Turn(speaker=self.name, kind="terminated")

        # Out of global steps. Give one final wrap-up round.
        self.check_enabled = False
        self.is_last_round = True
        self._prompt_wrap_up()
        return await self.chat(new_input)

    def _prompt_wrap_up(self) -> None:
        if not self.wrap_up_prompted:
            self.message_history.append({"role": "system", "content": self.completion_prompt})
            self.wrap_up_prompted = True

    #: Forced calls at most: the first, and two more while the answer is not a valid Finish.
    FORCED_FINISH_CALLS = 3
    #: The answer to a tool other than Finish in the forced close; that tool does not run.
    FINISH_ONLY_NOTE = "{name} was not run: only Finish is available now. Call Finish with your assessment."
    #: The answer to a Finish whose arguments do not fit its schema: nothing is recorded and the run goes on.
    FINISH_REJECTED = ("Finish was not accepted and nothing was recorded. Fix these fields and call Finish again "
                       "with the complete assessment:\n{problems}")
    #: Fields listed in one such answer at most.
    FINISH_PROBLEMS_SHOWN = 20
    #: Refusals in one run at most: the next Finish is recorded as written, its faults in the metadata (2026-12-08).
    FINISH_REFUSALS = 3

    async def _force_finish(self, reason: str) -> None:
        """The forced close: the wrap-up prompt (once), then calls that may only be Finish.

        Each call offers Finish alone, with tool_choice "required". A server that does not enforce that choice can
        still return another tool (MedGemma 2 on vLLM 0.34.0, 2026-12-07, test at --max-tool-calls 2: Vitals and
        NursingAssessment, which then ran). Such a tool does not run: it is answered with FINISH_ONLY_NOTE, a reply
        without a tool call gets the wrap-up prompt again, and the call is repeated, FORCED_FINISH_CALLS calls in all.
        Whether it produced an answer is ``completed_called``; a run whose forced calls return no valid Finish ends
        without one (``finish_logged`` false in the output), which the runner retries.
        """
        self.forced_finish = reason
        self.check_enabled = True
        self._prompt_wrap_up()
        finish_only = [t for t in self.tools if _is_finish(t["function"]["name"])]
        if not finish_only:
            return
        for call in range(self.FORCED_FINISH_CALLS):
            # the last forced Finish is recorded as written, faults and all (2026-12-08)
            self._last_forced_call = call == self.FORCED_FINISH_CALLS - 1
            turn = await self._completion(None, tools=finish_only, tool_choice="required", finish_only=True)
            if self.completed_called:
                return
            if turn.kind == "message":
                # No tool call: ask again, so that the next call does not follow the agent's own turn.
                self.message_history.append({"role": "system", "content": self.completion_prompt})

    def _should_continue(self) -> bool:
        if self.check_enabled:
            return self.global_step < self.max_steps and not self.closed
        return True


# --------------------------------------------------------------------------


def format_conversation(messages: list[dict]) -> str:
    """Flatten a message history into something the planner can read.

    The agent's system prompt comes first, as the agent's instructions, and a later system message (the wrap-up) where
    it stands. Until 2026-12-07 every system message was left out, so the planner - the only call that thinks, and
    the one asked for provisional 1A labels per domain - never saw the 1A/1B definitions, the names of the four
    domains or the rules of the record (changed after a fresh review: the planner gets the task text).
    """
    lines = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            if message.get("content"):
                head = "[the agent's instructions]" if not lines else "[instruction to the agent]"
                lines.append(f"{head}\n{message['content']}")
            continue
        if message.get("tool_calls"):
            for call in message["tool_calls"]:
                lines.append(
                    f"[tool call] {call['function']['name']}({call['function']['arguments']})"
                )
        elif role == "tool":
            lines.append(f"[tool result: {message.get('name')}]\n{message.get('content')}")
        elif message.get("content"):
            speaker = "Physician" if role == "assistant" else "User"
            lines.append(f"{speaker}: {message['content']}")
    return "\n\n".join(lines)
