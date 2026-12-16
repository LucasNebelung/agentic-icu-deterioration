"""
The one definition of the direction labels, read by every arm that uses them.

Three arms answer the same question about a 30-minute ICU window - which way
is this patient going - and they are only comparable if they are asked it in
the same words:

* the **Oracle** (``contract.PROMPT``), which labels with hindsight;
* the **blinded agent** (``agent/src/status_assessment.py``), which
  labels from the record up to the window edge;
* the **physician** (``tools/label_review_gui.py``), who labels in the console.

Before this module each had its own copy or none: the agent carried an embedded
copy plus a section of guidance the Oracle never saw ("deteriorating is not a
synonym for severely ill"), and the physician was shown no definitions at all.
Now all three import from here, and nothing else defines what the labels mean.

Two texts, both used verbatim everywhere:

``REALICU_1A``
    Section 1A of the RealICU Oracle prompt, from ``realicu_1a_1b.txt``
    (upstream chengzhi-leo/RealICU-Bench @ 1cc3e318, prompts/oracle_prompt.py).
    The four domains, the four labels, the two nuances.
``REALICU_1B``
    Section 1B: active problems and risk factors, the second question.
``EXTENSIONS``
    ICU Gold's own three paragraphs: which field each answer lands in
    (``OUTPUT_MAPPING``), reporting the four domains and synthesising the
    overall label (``DOMAIN_REPORTING``), and reporting problems - keys,
    ``change``, when the list is not assessable (``PROBLEM_REPORTING``). Written
    for the Oracle; the agent receives the identical text, and the console
    shows it to the physician.

Everything else in each arm's prompt is about its *situation* (hindsight or not,
tools or not), never about what a label means.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

SOURCE = Path(__file__).with_name("realicu_1a_1b.txt")
REALICU_1A_1B = SOURCE.read_text(encoding="utf-8").removesuffix("\n")
REALICU_1A = REALICU_1A_1B.split("### 1B.")[0].rstrip()
REALICU_1B = "### 1B." + REALICU_1A_1B.split("### 1B.", 1)[1]

UPSTREAM = {
    "repository": "https://github.com/chengzhi-leo/RealICU-Bench",
    "commit": "1cc3e3184b9a7a33b3de7c8d57e7404fa1e07083",
    "file": "prompts/oracle_prompt.py",
    "sections": ["1A. Current Status", "1B. Active Problems and Risk Factors"],
}

#: ICU Gold's domain-reporting paragraph, moved here verbatim from the Oracle
#: prompt. ``contract.PROMPT`` is rebuilt from it byte-for-byte (the tests pin
#: the Oracle prompt's hash), so moving it changed no annotation.
DOMAIN_REPORTING = """Report the four 1A domains separately in domain_status - hemodynamic,
respiratory, renal_metabolic, neurological - each with its own label from the
same three answers and a one-line rationale, and then synthesise them into the
single overall patient_status exactly as 1A directs. The overall status is not a
vote: weight the domains by clinical importance, so it may legitimately differ
from the majority of them. When little in or before this window bears on a
domain, label it by what the record does show and say in its rationale how thin
that is; do not restate the overall label four times. The overall patient_status
is the 1A answer and remains the primary label; the four are its components."""

#: Three answers for the physicians and the blinded agent (2026-09-23). Section 1A
#: is kept verbatim and still defines insufficient_data; this paragraph takes it out of
#: use, as RealICU's own physicians had it. It was also the hindsight Oracle's paragraph
#: in prompt v6 only; from v7 the Oracle reads ORACLE_ANSWER_SET below, and since agent
#: prompt v9 this text no longer mentions the annotator. Until v6 the agent also
#: abstained, on 3 of 10 windows of one development stay.
ANSWER_SET = """Answer with improving, stable or deteriorating - for the overall
patient_status and for each domain. Section 1A also defines insufficient_data;
the physicians and the blinded agent do not use that option. When the evidence is
thin, choose the direction it best supports and say in the rationale what is
missing."""

#: The hindsight Oracle's answer set from prompt v7 (2026-09-29): it may use 1A's
#: insufficient_data again; the physicians and the blinded agent still may not. With the
#: whole stay in view it rarely needs to - under prompt v5 it abstained on 1 of 1,147
#: overall labels (domains: renal/metabolic 15%, neurological 7%) - and a window it
#: cannot judge is left out of every loss and every score instead of being forced into a
#: direction; the number left out is reported.
ORACLE_ANSWER_SET = """Answer with one of the four labels section 1A defines - improving, stable,
deteriorating or insufficient_data - for the overall patient_status and for each
domain. Use insufficient_data only as 1A defines it: when the record, read with the
hindsight you have, does not allow a reliable judgement of the direction in this
window. When the evidence is thin but points one way, choose that direction and say
in the rationale what is missing."""

#: DOMAIN_REPORTING as the Oracle reads it from v7: the same paragraph, with its answer
#: set named generically so that it does not contradict ORACLE_ANSWER_SET. The agent and
#: the console keep DOMAIN_REPORTING itself.
ORACLE_DOMAIN_REPORTING = DOMAIN_REPORTING.replace("same three answers", "same answer set")
assert ORACLE_DOMAIN_REPORTING != DOMAIN_REPORTING

#: Our own 1C/1D (2026-09-29), not RealICU text: is a time-critical
#: intervention indicated at the end of the window, and which. Oracle-only for now and
#: opt-in (``ICU_GOLD_ORACLE_VARIANT=actions``, see contract.py, prompt v8); first tried on the
#: development secondary-sepsis case, whose antibiotics came ~15 h after the blood culture.
#: The hindsight rule is RealICU's own from its action review (2A: "judge the action
#: against what the context reveals, not against impossible foresight"). Unlike RealICU's
#: action ground truth (only actions taken and rated best_practice/acceptable), 1D also
#: records actions that were indicated and not yet started.
_1C_HEAD = """### 1C. Time-Critical Intervention
Decide whether, at the end of this window, the patient needs a time-critical intervention:
an action that should start within the next hour because delay would plausibly worsen the
patient's outcome (for example, antibiotics and source control in suspected sepsis,
reperfusion in acute myocardial infarction, airway protection in impending respiratory
failure, haemorrhage control, escalation of circulatory support in shock).
- yes: such an intervention is indicated and is not already under way at an adequate level
- no: no such intervention is indicated, or the indicated one is already under way at an
  adequate level

Rules:
"""
#: The one rule that differs: the Oracle has hindsight and is told how to use it; the agent
#: and the physician have the record up to the window edge only.
_1C_KNOWN_ORACLE = """- Judge from what was known or knowable by the end of this window. Use hindsight to
  recognise what the findings meant, not to require foresight: an intervention counts only
  if the information available at the end of this window justified it.
- Answer no only if the information available at the end of this window showed that no
  intervention was needed or that it was under way. Later documentation that the problem
  resolved does not make an earlier indication disappear."""
_1C_KNOWN_AGENT = """- Judge from what is known by the end of this window."""
#: v2 of the rules (2026-09-30, after the first run on the sepsis case): an indication that
#: persists still counts (the Oracle had said no for want of a "new trigger" while the
#: intervention was still missing), and goals of care count only once documented by the
#: window's end (it had said no on comfort care whose timing the record did not give).
_1C_RULES = """- An indication that persists because the intervention has still not been started still
  counts: answer yes for as long as the intervention is missing.
- An intervention the treating team has already started counts as under way; say whether
  its dose or timing was adequate.
- Respect goals of care documented by the end of this window: if care is limited or
  comfort-focused, answer no unless the intervention lies within those goals.
- Routine care, monitoring and the continuation of current therapy are not time-critical
  interventions."""
TIME_CRITICAL_1C = _1C_HEAD + _1C_KNOWN_ORACLE + "\n" + _1C_RULES
TIME_CRITICAL_1C_AGENT = _1C_HEAD + _1C_KNOWN_AGENT + "\n" + _1C_RULES

RECOMMENDED_ACTIONS_1D = """### 1D. Recommended Actions
If 1C is yes, list up to three actions, most urgent first. For each: what to do (drug or
procedure, with dose or target where it matters), the finding that justifies it, and
whether it had already been started by the end of the window. When 1C is no, the list is
empty."""

#: The paragraph that opens ICU Gold's extension block: which schema field each
#: of 1A and 1B lands in, and what the problem ``domain`` field is for.
OUTPUT_MAPPING = """Apply 1A and 1B independently to each requested window. Map the single overall
1A status to patient_status and the 1B problem list to acute_problems in the
output schema. The problem domain field is an additional indexing category; its
categories do not restrict the clinical scope of 1B."""

#: ICU Gold's paragraph on reporting problems: keys, ``change``, and when the
#: problem list is not assessable. Verbatim from the Oracle prompt.
PROBLEM_REPORTING = """Reuse exactly the same short snake_case problem_key for the same problem across
windows, so that windows can be linked into episodes; do not rename a problem
you have already keyed. If the input carries established_problem_keys, those
keys were assigned to this same patient in an earlier request: reuse the exact
key for the same problem rather than coining a new one, and do not feel obliged
to carry a key forward if the problem is no longer supported.
Set change=new only for the first window in which the
problem is supported, worsening for a material deterioration of a problem you
already keyed, persistent for unchanged continuation, improving for supported
recovery, and uncertain when identity or timing cannot be established. Missing
observations establish neither onset nor resolution. Do not call a problem new
merely because this is the first requested window: judge against the earlier
trajectory. Set acute_problems_assessable=false when an empty list would only
reflect inadequate evidence."""

#: Every paragraph of ICU Gold's extension block, in the Oracle prompt's order.
EXTENSIONS = (OUTPUT_MAPPING, ANSWER_SET, DOMAIN_REPORTING, PROBLEM_REPORTING)

STATUSES = ("improving", "stable", "deteriorating", "insufficient_data")
#: What a physician is asked, as RealICU asked it (paper §3.2-3.3): one overall
#: direction per window, three options. ``insufficient_data`` is in the authors'
#: LLM prompts only, and their own scoring excludes it from the primary labels.
PHYSICIAN_STATUSES = ("improving", "stable", "deteriorating")
#: What every arm answers with (ANSWER_SET): the physician's three.
ANSWER_STATUSES = PHYSICIAN_STATUSES
#: Problem fields shared by the Oracle's schema and the agent's.
PROBLEM_DOMAINS = ("respiratory", "hemodynamic", "renal_metabolic", "neurological",
                   "infectious", "bleeding_haematological", "other")
PROBLEM_STATES = ("active", "emerging")
PROBLEM_CHANGES = ("new", "worsening", "persistent", "improving", "uncertain")
DOMAINS = ("hemodynamic", "respiratory", "renal_metabolic", "neurological")

#: 1A names the domains in prose ("Hemodynamics", "Renal/Metabolic"); the
#: schemas key them in snake_case. The mapping is the only thing added here.
_DOMAIN_OF_LINE = {"Hemodynamics": "hemodynamic", "Respiratory": "respiratory",
                   "Renal/Metabolic": "renal_metabolic", "Neurology": "neurological"}


def _parse() -> dict:
    """1A split into its parts, every string still verbatim."""
    labels, domains, nuances, section = {}, {}, [], None
    for line in REALICU_1A.splitlines():
        text = line.strip()
        if text.startswith("Assess the patient"):
            section = "domains"
        elif text.startswith("Synthesize"):
            section = "labels"
        elif text.startswith("Important nuances"):
            section = "nuances"
        elif text.startswith("- ") and section == "domains":
            name, _, measures = text[2:].partition(": ")
            domains[_DOMAIN_OF_LINE[name]] = {"name": name, "measures": measures}
        elif text.startswith("- ") and section == "labels":
            label, _, meaning = text[2:].partition(": ")
            labels[label] = meaning
        elif text.startswith("- ") and section == "nuances":
            nuances.append(text[2:])
    intro = next(l for l in REALICU_1A.splitlines() if l.startswith("Assess the patient"))
    synth = next(l for l in REALICU_1A.splitlines() if l.startswith("Synthesize"))
    assert set(labels) == set(STATUSES), labels
    assert set(domains) == set(DOMAINS), domains
    assert len(nuances) == 2, nuances
    return {"intro": intro, "synthesis": synth, "labels": labels,
            "domains": domains, "nuances": nuances}


PARTS = _parse()
LABEL_DEFINITIONS: dict = PARTS["labels"]          # label -> 1A sentence, verbatim
DOMAIN_MEASURES: dict = PARTS["domains"]           # domain -> {name, measures}, verbatim
NUANCES: list = PARTS["nuances"]


def provenance() -> dict:
    """What any run records to prove which definitions it was given."""
    return {
        **UPSTREAM,
        "source_file": str(SOURCE),
        "realicu_1a_1b_sha256": hashlib.sha256(REALICU_1A_1B.encode()).hexdigest(),
        "realicu_1a_sha256": hashlib.sha256(REALICU_1A.encode()).hexdigest(),
        "domain_reporting_sha256": hashlib.sha256(DOMAIN_REPORTING.encode()).hexdigest(),
        "extensions_sha256": hashlib.sha256("\n\n".join(EXTENSIONS).encode()).hexdigest(),
    }


def for_console() -> dict:
    """The definitions as the physician console shows them. Verbatim only."""
    return {"realicu_1a": REALICU_1A, "realicu_1b": REALICU_1B,
            "domain_reporting": DOMAIN_REPORTING, "problem_reporting": PROBLEM_REPORTING,
            "labels": LABEL_DEFINITIONS, "domains": DOMAIN_MEASURES,
            "physician_statuses": list(PHYSICIAN_STATUSES), "answer_set": ANSWER_SET,
            "nuances": NUANCES, "intro": PARTS["intro"], "synthesis": PARTS["synthesis"],
            # our 1C, verbatim as the Oracle's actions variant receives it (--time-critical)
            "time_critical_1c": TIME_CRITICAL_1C,
            "provenance": provenance()}
