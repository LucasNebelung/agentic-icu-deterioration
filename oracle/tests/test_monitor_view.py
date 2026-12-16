"""monitor_view: the half-hour condensation shared by the agent, the Oracle and the LightGBM parity features.

    cd oracle && python -m unittest tests.test_monitor_view
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from icu_gold import monitor_view as mv  # noqa: E402


def minutes(n=180, start=0, **cols):
    idx = np.arange(start, start + n)
    df = pd.DataFrame(index=idx)
    for k, v in cols.items():
        df[k] = v if np.ndim(v) else np.full(n, v, dtype=float)
    df.index.name = "minute"
    return df


class TestMonitorView(unittest.TestCase):
    def test_minutes_outside_and_ranges(self):
        hr = np.full(60, 80.0); hr[35:40] = 120          # 5 minutes above 100 in the second half hour
        v = mv.build(minutes(60, HR=hr, SPO2=97.0, RESP=20.0), 0, 60)
        lines = [t for _, _, t in mv.half_hour_lines(v)]
        self.assertIn("HR 80 (80-80) |", lines[0] + " |")
        self.assertIn("HR 80 (80-120), 5 min above 100", lines[1])
        self.assertNotIn("below", lines[0])

    def test_cuff_readings_not_held_minutes(self):
        nbpm = np.r_[np.full(20, 70.0), np.full(70, 60.0)]   # one reading at 0, one at 20; held otherwise
        m = minutes(90, HR=70.0, NBPS=110.0, NBPD=50.0, NBPM=nbpm)
        v = mv.build(m, 0, 90)
        lines = [t for _, _, t in mv.half_hour_lines(v)]
        self.assertIn("BP cuff 00:00 110/50 (70); 00:20 110/50 (60) below 65", lines[0])
        self.assertIn("BP cuff: no new reading", lines[1])           # 60 held for 30 more minutes: no new reading
        self.assertNotIn("min below 65", lines[1])

    def test_staggered_cuff_values_are_one_reading(self):
        nbps = np.r_[np.full(10, np.nan), np.full(20, 150.0)]; nbps[10] = np.nan   # systolic arrives a minute late
        nbpm = np.r_[np.full(10, np.nan), np.full(20, 90.0)]
        nbpd = np.r_[np.full(11, np.nan), np.full(19, 60.0)]
        nbps[11:] = 150.0
        v = mv.build(minutes(30, HR=70.0, NBPS=nbps, NBPD=nbpd, NBPM=nbpm), 0, 30)
        self.assertEqual(len(v.cuff), 1)
        self.assertIn("BP cuff 00:10 150/60 (90)", mv.half_hour_lines(v)[0][2])

    def test_held_value_from_before_start_is_not_a_reading(self):
        m = minutes(120, HR=70.0, NBPS=110.0, NBPD=50.0, NBPM=70.0)
        v = mv.build(m, 60, 120)                                     # e.g. hours_back cuts at 01:00
        self.assertTrue(all("BP cuff 01:" not in t for _, _, t in mv.half_hour_lines(v)))

    def test_arterial_line(self):
        mp = np.full(30, 70.0); mp[:10] = 60
        v = mv.build(minutes(30, HR=70.0, SBP=110.0, DBP=50.0, MAP=mp), 0, 30)
        line = mv.half_hour_lines(v)[0][2]
        self.assertIn("BP arterial 110/50 (70), MAP 60-70, 10 min below 65", line)

    def test_paced_rule(self):
        rh = pd.DataFrame({"minute": [5.0], "available": [6.0], "value": ["V Paced"]})
        v = mv.build(minutes(30, HR=70.0, ST_III=-1.0), 0, 30, rhythm=rh)
        self.assertIn("ST " + mv.PACED_MARK, mv.half_hour_lines(v)[0][2])
        v = mv.build(minutes(30, HR=70.0, ST_III=-1.0, PACED_PCT=90.0), 0, 30)
        self.assertIn("ST " + mv.PACED_MARK, mv.half_hour_lines(v)[0][2])
        v = mv.build(minutes(30, HR=70.0, ST_III=-1.0, ST_V=0.4), 0, 30)
        self.assertIn("largest ST -1.00 mm (lead III)", mv.half_hour_lines(v)[0][2])

    def test_rhythm_availability_cutoff(self):
        rh = pd.DataFrame({"minute": [10.0, 50.0], "available": [12.0, 70.0], "value": ["SR", "AF"]})
        agent = mv.build(minutes(60, HR=70.0), 0, 60, rhythm=rh, rhythm_cutoff=60)
        oracle = mv.build(minutes(60, HR=70.0), 0, 60, rhythm=rh)
        self.assertIn("rhythm SR", mv.half_hour_lines(agent)[1][2])    # AF stored at 70, after t = 60
        self.assertIn("rhythm AF", mv.half_hour_lines(oracle)[1][2])   # hindsight

    def test_raw_block_is_the_150_minutes_before_end(self):
        # 2026-12-03: two and a half hours (was the last hour), the minutes the model's four calls read
        m = minutes(300, HR=np.arange(300, dtype=float))
        v = mv.build(m[m.index < 240], 0, 240, raw_ends=[240])
        blk = v.raw[240]
        self.assertEqual(mv.RAW_MINUTES, 150)
        self.assertEqual(list(blk.index), list(range(90, 240)))
        self.assertEqual(blk.HR.iloc[-1], 239)                         # minute t-1, never t
        self.assertIn("Every minute 01:30-04:00", mv.raw_block(v, 240))

    def test_gaps_collapse(self):
        hr = np.r_[np.full(30, 70.0), np.full(90, np.nan), np.full(30, 70.0)]
        v = mv.build(minutes(150, HR=hr), 0, 150)
        text = mv.render(v)
        self.assertIn("00:30-02:00 | no monitor recording", text)

    def test_agent_and_oracle_lines_agree_up_to_t(self):
        rng = np.random.default_rng(0)
        m = minutes(600, HR=rng.normal(85, 12, 600).round(), SPO2=rng.normal(95, 2, 600).round(),
                    RESP=rng.normal(22, 4, 600).round(), SBP=120.0, DBP=60.0, MAP=rng.normal(70, 6, 600).round())
        t = 360
        agent = mv.half_hour_lines(mv.build(m[m.index < t], 0, t))
        oracle = mv.half_hour_lines(mv.build(m, 0, 600))
        self.assertEqual(agent, oracle[:len(agent)])

    def test_negative_minutes_before_admission(self):
        v = mv.build(minutes(60, start=-60, HR=70.0), -60, 0)
        self.assertEqual(mv.half_hour_lines(v)[0][2].split(" | ")[0], "-01:00--00:30")


if __name__ == "__main__":
    unittest.main()
