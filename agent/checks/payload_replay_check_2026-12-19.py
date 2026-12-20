"""Payload check before the runs of 2026-12-19: every request of the first run, sent again by today's code, offline.

    MIRA_MIMIC_VLLM_PLANNING_EFFORT=xhigh .venv-wfdb/bin/python checks/payload_replay_check_2026-12-19.py qwen4
    .venv-wfdb/bin/python checks/payload_replay_check_2026-12-19.py medgemma2        [--workers 5] [--first N]

For the first 100 test patients in draw order (300 windows; the 20 patients of the repeat are among them), arms A and S, the real run path and
the real llm_compat.create_completion run with a fake client that gives back, call by call, the answers the first run
received (traces of official_v2_P for arm A, callrule_v1_P for arm S). Each request the code would send is compared
with the one the first run's trace holds at the same place: the whole message list (system prompt, opening, every
earlier answer and every tool result) and every setting the trace records (model, sampling, max_tokens, seed,
chat_template_kwargs with the thinking switch and the planning effort, tool names). So a second run starts from the
same inputs, and a tool asked the same question gives the same result as in the first run. Also: each of
the ten tools has one schema over all requests (a forced close offers Finish alone, as stored); the call-rule sentence stands once in every request of arm S and in none of arm A.

With --arm-q the same for arm Q (Agent P with the call-rule sentence) on all 897 windows: it replays the stored runs of
arm R (traces of ablation_v2_qwen4, ablation_v1_medgemma2), and each request of Q must equal arm R's once the sentence,
which stands in it exactly once, is taken out.
No network, no LLM. Counts and field names only, no record text and no answers. Exit 1 on any difference.
"""
import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
import os
import sys
import types
from collections import Counter
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
PROFILES = {"qwen4": ("Qwen/Qwen4-35B-A3B-FP8", "xhigh"), "medgemma2": ("google/medgemma-2-26B-A4B-it", None)}
R_FOLDER = {"qwen4": "ablation_v2_qwen4", "medgemma2": "ablation_v1_medgemma2"}
SENTENCE = ("The call is the class it scores highest before calibration: it was trained with the deteriorating half "
            "hours weighted about twice as high as the others, so it may call deteriorating where the probabilities "
            "above make another class more likely.")
extra = lambda kw, k: (kw.get("extra_body") or {}).get(k)
FIELDS = {"model": lambda kw: kw.get("model"), "temperature_sent": lambda kw: kw.get("temperature"),
          "top_p_sent": lambda kw: kw.get("top_p"), "presence_penalty_sent": lambda kw: kw.get("presence_penalty"),
          "max_tokens_sent": lambda kw: kw.get("max_tokens"), "seed": lambda kw: kw.get("seed"),
          "top_k_sent": lambda kw: extra(kw, "top_k"), "min_p_sent": lambda kw: extra(kw, "min_p"),
          "repetition_penalty_sent": lambda kw: extra(kw, "repetition_penalty"),
          "chat_template_kwargs_sent": lambda kw: extra(kw, "chat_template_kwargs"),
          "tool_names": lambda kw: [t["function"]["name"] for t in kw.get("tools") or []]}
dump = lambda o: json.dumps(o, sort_keys=True, ensure_ascii=False, default=repr)


class Replay:
    """Answers with the first run's stored responses and compares every request with the stored one."""

    def __init__(self):
        self.chat = types.SimpleNamespace(completions=self)

    def with_options(self, **_):
        return self

    def load(self, path):
        events = [json.loads(line) for line in path.read_text().splitlines()]
        answers = {e["call_id"]: e for e in events if e.get("event") == "response"}
        self.ref = [(e, answers[e["call_id"]]) for e in events if e.get("event") == "request" and e["call_id"] in answers]
        self.sent, self.bad, self.tools, self.sentence, self.finish_only = 0, Counter(), set(), [], 0

    def create(self, **kw):
        from llm_compat import _jsonable
        if self.sent >= len(self.ref):
            raise RuntimeError("more requests than the first run sent")
        ref, ans = self.ref[self.sent]
        self.sent += 1
        for name, get in FIELDS.items():
            if dump(get(kw)) != dump(ref.get(name)):
                self.bad[name] += 1
        mine = dump(json.loads(json.dumps(_jsonable(kw["messages"]), default=repr)))
        if (mine.replace(" " + SENTENCE, "") if self.cut else mine) != dump(ref["messages"]):
            self.bad["messages"] += 1
        self.sentence.append(mine.count(SENTENCE))
        for t in kw.get("tools") or []:      # one hash per tool: the forced close offers Finish alone
            self.tools.add((t["function"]["name"], hashlib.sha256(dump(t).encode()).hexdigest()[:12]))
        self.finish_only += len(kw.get("tools") or []) == 1
        calls = [types.SimpleNamespace(function=types.SimpleNamespace(name=c["name"], arguments=c["arguments"]))
                 for c in ans["tool_calls"]] or None
        message = types.SimpleNamespace(content=ans["content"], tool_calls=calls, reasoning_content=ans["reasoning"])
        u = ans["usage"]
        usage = types.SimpleNamespace(prompt_tokens=u["prompt_tokens"], completion_tokens=u["completion_tokens"],
                                      completion_tokens_details=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=ans["finish_reason"])],
                                     usage=usage, service_tier=None, system_fingerprint=None)


CLIENT = Replay()


def init():
    os.environ.pop("MIRA_TRACE_FILE", None)
    sys.path.insert(0, str(PORT / "src"))
    sys.path.insert(0, str(PORT / "src" / "runs"))
    import config
    config.make_client = lambda: CLIENT


def check(job):
    stay, cutoff, arm, folder = job
    import run_mimic
    stored = "R" if arm == "Q" else arm
    name = f"case_{stay}_realistic_t{cutoff}_status_none{'' if stored == 'A' else '_arm' + stored}.jsonl"
    CLIENT.cut = arm == "Q"
    out = {"arm": arm, "error": None}
    try:
        CLIENT.load(PORT / "src/raw" / f"traces_{folder}" / name)
        asyncio.run(run_mimic.run_case(stay, cutoff, arm=arm, max_steps=10, max_tool_calls=30))
    except Exception as exc:  # noqa: BLE001 - counted and reported
        out["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    want = 1 if arm in "SQ" else 0
    out.update(sent=CLIENT.sent, stored=len(CLIENT.ref), bad=dict(CLIENT.bad), tools=sorted(CLIENT.tools),
               finish_only=CLIENT.finish_only,
               sentence=sum(n == want for n in CLIENT.sentence))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llm", choices=PROFILES)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--first", type=int, default=None, help="only the first n runs (a trial, not the check)")
    ap.add_argument("--arm-q", action="store_true", help="arm Q against the stored runs of arm R, all 897 windows")
    args = ap.parse_args()
    model, effort = PROFILES[args.llm]
    if (os.environ.get("MIRA_MIMIC_VLLM_PLANNING_EFFORT") or None) != effort:
        sys.exit(f"{args.llm}: MIRA_MIMIC_VLLM_PLANNING_EFFORT must be {effort!r}")
    os.environ.update({"MIRA_MIMIC_PROVIDER": "vllm", "VLLM_MODEL": model, "VLLM_API_KEY": "offline-check"})
    patients = json.loads((PORT.parent / "oracle/runs/official_v2_test_agent/manifest.json").read_text())["patients"]
    patients = patients if args.arm_q else patients[:100]
    arms = (("Q", R_FOLDER[args.llm]),) if args.arm_q else \
        (("A", f"official_v2_{args.llm}"), ("S", f"callrule_v1_{args.llm}"))
    jobs = [(int(p["icustay_id"]), int(e), arm, folder) for p in patients for e in p["window_ends_min"]
            for arm, folder in arms][:args.first]
    with mp.get_context("spawn").Pool(args.workers, init) as pool:
        res = list(pool.imap_unordered(check, jobs, chunksize=4))
    print(f"payload check {args.llm} ({model}, planning effort {effort}): {len(jobs)} runs of the first run replayed")
    ok = args.first is None and len(jobs) == (897 if args.arm_q else 600)
    for arm, _ in arms:
        r = [x for x in res if x["arm"] == arm]
        clean = sum(not x["bad"] and not x["error"] and x["sent"] == x["stored"] for x in r)
        sent, stored = sum(x["sent"] for x in r), sum(x["stored"] for x in r)
        bad = sum((Counter(x["bad"]) for x in r), Counter())
        sentence = sum(x["sentence"] for x in r)
        print(f"  arm {arm}: {clean} of {len(r)} runs with every request equal to "
              f"{'arm R but for the sentence' if arm == 'Q' else 'the first run'}; requests {sent} of "
              f"{stored}; differing fields {dict(bad)}; call-rule sentence {'absent' if arm == 'A' else 'once'} in "
              f"{sentence} of {sent}; errors {dict(Counter(x['error'] for x in r if x['error']))}")
        ok &= clean == len(r) and sentence == sent
    schemas = {t for x in res for t in x["tools"]}
    names = {n for n, _ in schemas}
    print(f"  tools sent: {len(names)}, {len(schemas)} schemas (one per tool wanted); requests that offer Finish alone "
          f"(forced close, as stored): {sum(x['finish_only'] for x in res)}")
    ok &= len(names) == len(schemas) == 10
    print(f"RESULT: {'PASS' if ok else 'FAIL' if args.first is None else 'TRIAL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
