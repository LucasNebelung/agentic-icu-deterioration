"""The agent prints every chart item the frozen Oracle reads (2026-12-06): the two chart rules must stay in step.

    python tools/test_chart_supplement.py

The Oracle's payload v4 (oracle/src/icu_gold/extract.py, frozen in protocol/oracle_freeze_v2.json) reads every
unmapped chart item whose D_ITEMS category is in SUPPLEMENT_CATEGORIES, and every other unmapped non-Labs item whose
label matches its frozen copy of the agent's nursing fragments (V4_NURSING_FRAGMENTS) and none of the non-finding
fragments (V4_NON_FINDING_FRAGMENTS). The agent prints the same categories (NursingAssessment, RespiratorySupport,
Background) and every item its own fragments place. So: the category lists are equal, the agent's fragments still
cover the frozen ones, and the agent excludes no label the frozen rule keeps. Reads extract.py as text (no import, no
payload, no patient data) and a few synthetic labels.
"""
import ast
import sys
from pathlib import Path

PORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PORT / "src"))
import mimic_fetch as fetch  # noqa: E402

EXTRACT = PORT.parent / "oracle" / "src" / "icu_gold" / "extract.py"
FAILURES: list[str] = []


def expect(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


oracle = {t.id: ast.literal_eval(node.value) for node in ast.parse(EXTRACT.read_text()).body
          if isinstance(node, ast.Assign) for t in node.targets
          if isinstance(t, ast.Name) and t.id in ("SUPPLEMENT_CATEGORIES", "V4_NURSING_FRAGMENTS",
                                                   "V4_NON_FINDING_FRAGMENTS")}
expect("extract.py defines the three constants", len(oracle) == 3, str(sorted(oracle)))

expect("same supplement categories as the Oracle",
       tuple(fetch.SUPPLEMENT_CATEGORIES) == tuple(oracle["SUPPLEMENT_CATEGORIES"]),
       str(set(fetch.SUPPLEMENT_CATEGORIES) ^ set(oracle["SUPPLEMENT_CATEGORIES"])))
placed = set(fetch.CATEGORY_SYSTEM) | {fetch.ADMISSION_FORM_CATEGORY, fetch.RESPIRATORY_CATEGORY}
expect("every category has a tool that prints it", placed == set(fetch.SUPPLEMENT_CATEGORIES))

agent_fragments = {f for fragments in fetch.NURSING_ASSESSMENT_PATTERNS.values() for f in fragments}
missing = set(oracle["V4_NURSING_FRAGMENTS"]) - agent_fragments
expect("the agent's nursing fragments cover the frozen ones", not missing, str(sorted(missing)))
extra = set(fetch.NON_FINDING_FRAGMENTS) - set(oracle["V4_NON_FINDING_FRAGMENTS"])
expect("the agent drops no label the frozen rule keeps", not extra, str(sorted(extra)))

# Set-points, alarm limits and equipment go to their own group; findings do not.
for label, setting in (("Paw High", True), ("Vti High", True), ("Apnea Interval", True), ("Ventilator Tank #1", True),
                       ("Humidification", True), ("Resp Alarm - High", True), ("Inspiratory Time", False),
                       ("Richmond-RAS Scale", False), ("LUL Lung Sounds", False), ("Temperature Site", False),
                       ("Cuff Pressure", False), ("Strength L Arm", False)):
    expect(f"{label!r} is {'a setting' if setting else 'a finding'}", fetch._is_setting(label) == setting)
expect("a non-finding label is not placed by a fragment", fetch._nursing_system("Pain Level alarm set") is None)
expect("a fragment still places its finding", fetch._nursing_system("Pupil Size Left") == "Neurological")

print("ALL PASS" if not FAILURES else f"{len(FAILURES)} FAILED: {FAILURES}")
sys.exit(1 if FAILURES else 0)
