"""Which Oracle label a status run gets attached (status_assessment.oracle_record), on synthetic run folders.

    python tools/test_oracle_record.py

The official label sets win over development runs whatever their teacher, a retest set never stands in for its
main set, and among development runs the current teacher still wins (2026-11-25). The official sets are the v2
ones since 2026-12-06 (Oracle v9). Reads no real labels.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import status_assessment as status  # noqa: E402

STAY, CUT = 4242, 30
GEMINI = {"backend": "vertex", "model_requested": "gemini-3.8-flash", "reasoning_effort": "high"}
OTHER = {"backend": "openai", "model_requested": "other-model", "reasoning_effort": "high"}


def run(root: Path, name: str, teacher: dict, label: str) -> None:
    folder = root / name / "p01"
    folder.mkdir(parents=True)
    (root / name / "manifest.json").write_text(json.dumps({"patients": [{"alias": "p01", "icustay_id": STAY}]}))
    (folder / "annotation_run.json").write_text(json.dumps(
        {**teacher, "prompt_provenance": {"prompt_version": "icu-gold-realicu-1ab-v7"}}))
    (folder / "annotation_resolved.json").write_text(json.dumps({"windows": [
        {"window_id": f"w{CUT:05d}", "patient_status": {"label": label}, "domain_status": {}}]}))


def attached(runs: dict) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, teacher in runs.items():
            run(root, name, teacher, name)
        status.ICU_GOLD_RUNS = root
        return status.oracle_record(STAY, CUT, 30)["source_run"]


CASES = [
    # the official test set beats the full-grid test run that sorts before it, and any other teacher
    ({"official_v1_test": GEMINI, "official_v2_test_agent": GEMINI, "a_dev_run": OTHER}, "official_v2_test_agent"),
    # the v2 sets (Oracle v9, 2026-12-06) replace the v1 sets (Oracle v7) that hold the same windows
    ({"official_v1_test_agent": GEMINI, "official_v2_test_agent": GEMINI}, "official_v2_test_agent"),
    ({"official_v1_val": GEMINI, "official_v2_val": GEMINI}, "official_v2_val"),
    ({"official_v1_train": GEMINI, "official_v2_train": GEMINI}, "official_v2_train"),
    # the retest never stands in for the main set
    ({"official_v2_test_agent": GEMINI, "official_v2_test_agent_retest": GEMINI}, "official_v2_test_agent"),
    ({"official_v2_val": GEMINI, "official_v1_val_retest": GEMINI, "oracle_validation_v1": OTHER}, "official_v2_val"),
    # without an official set: the current teacher (contract.CURRENT_TEACHER), then the first run by name
    ({"a_dev_run": OTHER, "b_dev_run": GEMINI}, "b_dev_run"),
    ({"a_dev_run": GEMINI, "b_dev_run": GEMINI}, "a_dev_run"),
    ({"official_v2_test_agent_retest": GEMINI, "z_dev_run": GEMINI}, "z_dev_run"),
]

failed = 0
for runs, want in CASES:
    got = attached(runs)
    ok = got == want
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {sorted(runs)} -> {got}" + ("" if ok else f" (want {want})"))
print("ALL PASS" if not failed else f"{failed} FAILED")
sys.exit(1 if failed else 0)
