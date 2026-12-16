"""Payload v3 / prompt v8 (information parity, 2026-11-27): rendering and evidence bookkeeping of the monitor records.

    cd oracle && python -m unittest tests.test_parity_payload
The v7 prompt for v2 payloads is pinned byte for byte by tests.test_oracle_freeze.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from icu_gold import contract  # noqa: E402

BASE = {
    "patient_alias": "p01_S_short", "sex": "F", "age_years": 70,
    "dictionary": {"hr": "Heart rate"},
    "events": [{"id": "e1", "t": 10, "a": 12, "k": "hr", "v": 80, "u": "bpm"}],
    "notes": [],
    "windows": [{"window_id": "w00060", "start_min": 30, "end_min": 60},
                {"window_id": "w00120", "start_min": 90, "end_min": 120}],
}
V3 = dict(BASE, version=contract.VERSION_V3, icu_admission_clock="14:05",
          monitor=[{"id": "m1", "t": 30, "a": 59, "text": "00:30-01:00 | monitored 30 min | HR 80 (70-90)"},
                   {"id": "m2", "t": 60, "a": 89, "text": "01:00-01:30 | monitored 30 min | HR 120 (100-130)"}],
          monitor_raw=[{"id": "rw00060", "window_id": "w00060", "t": 0, "a": 59, "text": "Every minute ..."},
                       {"id": "rw00120", "window_id": "w00120", "t": 60, "a": 119, "text": "Every minute ..."}])


def label(available, hindsight=()):
    return {"label": "stable", "available_evidence_ids": list(available),
            "hindsight_or_unknown_availability_ids": list(hindsight)}


class TestParityPayload(unittest.TestCase):
    def test_v8_prompt_only_for_v3(self):
        self.assertIn("BEDSIDE MONITOR", contract.format_prompt(V3))
        self.assertTrue(contract.format_prompt(V3).startswith(contract.PROMPT_V8))
        v2 = contract.format_prompt(dict(BASE, version=contract.VERSION))
        self.assertTrue(v2.startswith(contract.PROMPT))
        self.assertNotIn("BEDSIDE MONITOR", v2)
        self.assertEqual(contract.provenance_for(V3)["prompt_version"], contract.PROMPT_VERSION_V8)
        self.assertEqual(contract.provenance_for(BASE)["prompt_version"], contract.PROMPT_VERSION)

    def test_v4_payload_reads_prompt_v9(self):
        v4 = dict(V3, version=contract.VERSION_V4)
        self.assertTrue(contract.format_prompt(v4).startswith(contract.PROMPT_V9))
        self.assertEqual(contract.provenance_for(v4)["prompt_version"], contract.PROMPT_VERSION_V9)
        self.assertIn("two and a half hours", contract.PROMPT_V9)
        self.assertNotIn("two and a half hours", contract.PROMPT_V8)
        # v9 differs from v8 only in the sentence on the minute blocks
        self.assertEqual(contract.PROMPT_V9.replace("two and a half hours before\neach requested window end",
                                                    "hour before each requested\nwindow end"),
                         contract.PROMPT_V8)

    def test_v8_keeps_realicu_sections_verbatim(self):
        self.assertIn(contract.REALICU_ASSESSMENT, contract.PROMPT_V8)
        self.assertNotEqual(contract.PROMPT_V8, contract.PROMPT)

    def test_raw_blocks_follow_the_chunk(self):
        chunk = dict(V3, windows=V3["windows"][1:])
        text = contract.format_prompt(chunk)
        self.assertIn("rw00120|60|119", text)
        self.assertNotIn("rw00060|", text)
        # the record before the varying part is the same for every chunk (input cache)
        whole = contract.format_prompt(V3)
        cut = whole.index("MONITOR MINUTES BEFORE")
        self.assertEqual(text[:cut], whole[:cut])

    def test_admission_clock_in_patient_block_not_monitor_keys(self):
        text = contract.format_prompt(V3)
        patient = text[text.index("\nPATIENT\n"):text.index("\nMEASUREMENT DICTIONARY")]
        self.assertIn('"icu_admission_clock":"14:05"', patient.replace(" ", ""))
        self.assertNotIn("monitor", patient)

    def test_monitor_ids_resolve_and_time_correctly(self):
        result = {"patient_alias": "p01_S_short", "windows": [
            {"window_id": "w00060", "patient_status": label(["m1", "rw00060"], ["m2"]), "acute_problems": []},
            {"window_id": "w00120", "patient_status": label(["m2", "rw00120"]), "acute_problems": []}]}
        resolved, disagreements, repairs = contract.resolve_evidence(V3, result)
        self.assertEqual(resolved["windows"][0]["patient_status"]["available_evidence_ids"], ["m1", "rw00060"])
        self.assertEqual(resolved["windows"][0]["patient_status"]["hindsight_or_unknown_availability_ids"], ["m2"])
        self.assertEqual(disagreements, [])
        self.assertFalse([r for r in repairs if r["fault"] == "citation_not_in_payload"])


if __name__ == "__main__":
    unittest.main()
