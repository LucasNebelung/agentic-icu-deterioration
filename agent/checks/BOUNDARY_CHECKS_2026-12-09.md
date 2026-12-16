# Boundary and parity checks on the freeze commit (2026-12-09)

Freeze checklist, section 5: the checks of 2026-12-06/07 rerun on the code every official agent test run used,
commit ddfa261 (tag `bsc-freeze-2026-12-08`, status-v22-1ab). The checks ran on 2026-12-09 from 09:56 to 10:14 with
HEAD at 13d5328, which adds only `oracle/protocol/bsc_freeze_2026-12-08.md`: `agent/src`, `agent/tools`, `oracle/src`,
`oracle/tools` and `lightgbm_deterioration_model` are identical to ddfa261, working tree included. No code was edited.
Every tool ran as committed, under `agent/.venv-wfdb`, with the same arguments and sets as on 12-06. They ran at
`nice -n 15` on two cores while the official MedGemma 2 runs were using the laptop.

Code changes since the 12-06 checks: multi-select items no longer reprinted (f16cfcf), RespiratorySupport status from
the ventilation episodes (8164149), agent input final with whole notes, whole-admission lookback and earlier
admissions' discharge summaries (395c477), LightGBM without labs and drug classes (59e5a05), eight reading tools
instead of twelve (3b75484), notes newest first (b7a364c), and arm B given the model's reading with the handover
(ddfa261). Counts only below: no stay ids, no patient values, no label values.

**Verdict: every check clean.** 0 leakage at p50 and p90, 0 clock violations and 0 late entries in the audit and in
2,119 official run records, 0 Oracle records not printed (except the 473 console-only specimen rows known since 12-04),
0 rows the agent misses, 0 LightGBM inputs missing.

## Leakage audit, part "served" (`tools/leakage_audit.py --part served`, log `leakage_audit_served_2026-12-09.log`)

72 v6 test stays, 712 windows, p50 availability rule. All 16 checks are 0 of 712 windows, and no tool raised. That
means no boundary violation, no late entry, no lab result before its turnaround or before its ICU-chart copy, no lab
clock offset, no culture stage or radiology report early and no order before its day ended. No discharge summary was
served that is not safely from an earlier admission, and no infusion, line or ventilation state was wrong in either
direction. Difference to 12-06: two checks more, both 0:
- "discharge summary not safely of an earlier admission", from 395c477;
- "status says invasive ventilation, none at the edge", from 8164149.

The 14 checks of 12-06 are 0 as before. The audit calls the fetchers. The eight-tool merge put the same fetchers'
text under fewer tool names (3b75484: "the text of each part is unchanged"), so the audit needed no change. Runtime
7.2 min.

### p90 sensitivity (`MIRA_AVAILABILITY_QUANTILE=p90 ... --part served`, log `leakage_audit_served_p90_2026-12-09.log`)

Same 712 windows. The rule line reads "MIMIC-IV p90 delay" for labs, cultures and radiology. All 16 checks are 0 of
712 windows, and no tool raised. It ran neither on 12-06 nor on 11-30. The last p90 run in `PLAN_AVAILABILITY.md`
had 12 checks on 708 windows, also all 0. This setting is the one the p90 sensitivity run will use. Runtime 8.7 min.

## Clock audit

**(a) In the leakage audit.** After each window's fetchers, `StayClock.audit()` runs. It found 0 boundary
violations and 0 late entries in 712 of 712 windows, at p50 and at p90 (the first two rows of both logs), as on 12-06.

**(b) In the official run records** (new; `clock_audit_run_records_2026-12-09.py`, log
`clock_audit_run_records_2026-12-09.log`). Every run record keeps its clock's audit (`run_mimic.py`, block
`boundary`). The script reads only that block and the run metadata (arm, cutoff, clock settings, tools offered, prompt
version, model). It does not read the answer or the conversation, and it reads no label. It also recounts
independently. In status mode the grace and the result horizon are 0, so no admitted access may carry an offset or a
store offset past the cutoff.

| folder | runs (A + B) | violations | late entries | admitted accesses past the cutoff (recount) | stored past the cutoff (recount) | arm B: model read once, at the edge | arm A: model reads |
|---|---|---|---|---|---|---|---|
| official_v2_qwen4 | 1,794 (897 + 897) | 0 | 0 | 0 of 505,230 accesses | 0 | 897 / 897 | 0 |
| official_v2_qwen4_repeat | 120 (60 + 60) | 0 | 0 | 0 of 32,040 | 0 | 60 / 60 | 0 |
| official_v2_medgemma2 (running; records at 10:14) | 205 (101 + 104) | 0 | 0 | 0 of 80,992 | 0 | 104 / 104 | 0 |
| official_v2_medgemma2, complete (rerun 13:20) | 1,794 (897 + 897) | 0 | 0 | 0 of 436,179 | 0 | 897 / 897 | 0 |
| official_v2_medgemma2_repeat (13:20) | 120 (60 + 60) | 0 | 0 | 0 of 28,743 | 0 | 60 / 60 | 0 |
| official_v2_qwen4_p90 (arm A only, 14:25) | 180 (180 + 0) | 0 | 0 | 0 of 57,009 | 0 | – | 0 |

Every record has the following settings:
- prompt status-v22-1ab; Qwen4: 1,914 runs, MedGemma 2: 205 runs;
- boundary mode "realistic", storetime enforced, grace 0, result horizon 0;
- one availability rule, p50;
- `n_accesses` equal to the access list.

Rows refused at the edge are logged as denied, not as violations: 2,060, 127 and 52. Both arms were offered the same
ten tools: Background, NursingAssessmentAndNotes, Vitals, FluidBalance, Procedures, CurrentTherapy, Labs, Imaging,
Finish and Plan. Arm B read the model only with the handover, once per run, at the cutoff. Arm A never read it. This
part covers the arm-B reading of ddfa261, which no other check reaches. The MedGemma 2 folders were audited again
once their runs were done (13:20, log `clock_audit_run_records_medgemma2_2026-12-09.log`): 0 everywhere, every record
status-v22-1ab, p50, realistic, storetime enforced, the same ten tools; denied at the edge 1,860 and 124.
The p90 sensitivity run (arm A, Qwen4, the first 60 test patients x 3 windows) was audited once it was done
(14:25, log `clock_audit_run_records_p90_2026-12-09.log`): 0 everywhere, all 180 records status-v22-1ab with the
one availability rule p90, realistic, storetime enforced, grace and horizon 0, the same ten tools, no model read;
denied at the edge 203.

## Printed-text parity, Oracle -> agent (`tools/oracle_text_parity_check.py`, `oracle_text_parity/report.md`)

8 physician-check patients (parity_pilot_v9), 79 window ends, 115,463 records readable at those ends (summed over
window ends). Not printed: 0 in every source, except the 473 rows "Specimen Type (Blood)". The physicians' console
derives this name for blood gases. It is not in the Oracle's payload, so the agent is not given it (as on 12-06).
Bedside monitor: 9,207 half-hour lines. 61 lines differ only in the nurse-charted rhythm, which the Oracle reads in
hindsight, and 0 differ otherwise. Of the 79 minute blocks of the windows themselves, 0 differ.

Difference to 12-06 (114,921 records): there are 542 more Oracle-readable records. Since 395c477 the shared rule
reaches 48 h back and admits earlier admissions' discharge summaries:

| source | 12-06 | now |
|---|---|---|
| LABEVENTS, printed with its time | 14,755 | 15,061 |
| NOTEEVENTS | 322 | 360 |
| PRESCRIPTIONS | 2,648 | 2,837 |
| SERVICES | 77 | 86 |

CHARTEVENTS keeps its 86,898 rows. 2,015 of them moved from "printed with its time" to "printed, not at its time"
(49,835 / 37,063, now 47,820 / 39,078), because a multi-select item is no longer reprinted at every re-charting
(f16cfcf).

Against the committed run of 12-08 10:11 (eight tools, before notes newest first), every count is identical. One
attribution changed: the check names the tool of the first matching line. Moving the notes to the top of
NursingAssessmentAndNotes (b7a364c) reordered the lines, so 2 "Heart rhythm" rows are now credited elsewhere
(2,394 -> 2,392 of 2,452 rows; their level is unchanged, 2,068 undated). The longest text per tool is unchanged.
Runtime 3 min.

## Record parity, Oracle <-> agent (`tools/oracle_parity_check.py`, `oracle_parity/report.md`)

20 agent-validation patients (official_v2_val p001-p020), 60 windows.
- **Same windows.** There are 897 agent test windows (299 patients x 3) and 897 Oracle windows in
  official_v2_test_agent, with 0 missing in either direction. The retest set has 60 Oracle windows, all among the
  agent's windows. The other 837 agent windows have no retest window, by design. Validation: payload windows equal
  manifest windows for 20/20 patients.
- **Same label attached.** 60/60 validation and 897/897 test windows take theirs from the official set; none come
  from another run. This is presence only: no label was read.
- **Same question.** RealICU 1A/1B, OUTPUT_MAPPING and PROBLEM_REPORTING appear verbatim in both prompts, as on 12-06.
- **Same record.** The agent misses 0 rows in every source. Rows readable by the Oracle:

  | source | rows |
  |---|---|
  | CHARTEVENTS | 36,750 |
  | INPUTEVENTS | 1,345 |
  | LABEVENTS | 4,430 |
  | MICROBIOLOGY | 172 |
  | NOTEEVENTS | 296 |
  | OUTPUTEVENTS | 667 |
  | PRESCRIPTIONS | 1,214 |
  | PROCEDUREEVENTS | 248 |
  | SERVICES | 69 |

  "Agent reads after the end" is 0 everywhere. "Agent reads before the rule" is 0 everywhere, except the 3 infusion
  rows listed since 2026-11-25.

Difference to 12-06:
- The test windows grew from 300 to 897 (test from 100 to 299 patients, 0151b07).
- Section 4 equals the committed run of 12-07 16:56 row for row. Against 12-06, the rule now follows the agent's
  lookback (395c477), so the Oracle-readable rows grew: LABEVENTS 4,355 -> 4,430, MICROBIOLOGY 166 -> 172, NOTEEVENTS
  248 -> 296, PRESCRIPTIONS 932 -> 1,214, SERVICES 60 -> 69.
- "Agent reads before the rule" was labs 75, notes 12 and orders 81 on 12-06. It is now 0, as the 12-06 report
  expected for a 48 h rule.
- LABEVENTS "agent only" was 25 and is 655, unchanged since 12-07. These are rows only the agent reads, the direction
  agent ⊇ Oracle, not a miss.

The commit message of 3b75484 left this report uncommitted because it lists the test set. It still does, as presence
counts only. Runtime 1 min.

## Input parity, LightGBM -> agent (`tools/lgbm_input_parity_check.py --patients 100`, `lgbm_parity/report.md`)

Validation p001-p100 (official_v2_val), 300 windows, the model's call at t and its three calls before. Every input is
in the agent's text. 0 missing in each input, and 0 boundary violations:

| input | rows |
|---|---|
| monitor minutes | 274,489 |
| ventilator and oxygen rows | 3,939 |
| temperature rows | 1,488 |
| vasopressor administrations | 110 |

This is identical to 12-06 in every count; only the timestamp changed. The model's inputs that reach back in time are
unchanged: monitor, ventilator and oxygen, temperature and vasopressor dose. The lab values and drug classes left on
12-07 (59e5a05), and this check never compared them. The ventilator table is the one Vitals now prints at its end
(3b75484; the report's row still says "RespiratorySupport table"). Runtime 9.4 min.

## Files

New:
- `BOUNDARY_CHECKS_2026-12-09.md`.
- `leakage_audit_served_2026-12-09.log`, `leakage_audit_served_p90_2026-12-09.log` and
  `clock_audit_run_records_2026-12-09.log`. `agent/.gitignore` ignores `*.log`; the 12-06 log is local too.
- `clock_audit_run_records_2026-12-09.py`.

Rewritten at their fixed paths:
- `oracle_text_parity/report.md`, `.json`: only the timestamp and the 2-row attribution above changed.
- `oracle_parity/report.md`, `.json`: timestamp, 300 -> 897 test windows, 240 -> 837 agent windows without a retest
  window, runtime.
- `lgbm_parity/report.md`, `.json`: only the timestamp changed.

Nothing was committed.

## Canary test (`tools/canary_test.py --n 20 --workers 3`, run 2026-12-09 11:32-13:14)

Decided 2026-12-09: no 10.8 h cold run, to save run time. The canary's own quick mode
instead: 20 of the 72 v6 test stays, stratified round robin by care unit x the summer +60 min lab clock, with all
their windows (199). Same code as above (freeze ddfa261 plus the test's assertion fix 47e1047), a new empty cache
`~/canary_cache_2026-12-09`, 3 workers at `nice` while the MedGemma 2 runs used the laptop, under a memory guard
that never fired (MemAvailable stayed above 6 GB). 102.0 min, 0 errors, 0 consumer/source pairs never exercised.

**Verdict FAIL, on the documented rows only; nothing new.** 30 failing rows, 199 forbidden markers. Every failing
row of today is a failing row of 12-07 (32 rows, 712 markers on 72 stays). Two rows of 12-07 do not recur because
their single window is not in the sample: console monitor "every sample after t" (1 of 712 on 12-07) and console
note "date only, the day of t" (1 of 711). The markers are one per window, all in the console.

- **Agent, text the LLM receives:** only Vitals, monitor "every sample after t": 33 of 185 exercised windows (12-07:
  150 of 582). The monitor files' record start time is cut to whole seconds (`mimic_waveforms.py`), so a sample
  up to 1 s after t lands in the last minute. Documented low finding, left as is by the decision of 2026-10-30.
- **Agent, run record only:** the handover's concept list (`concept_coverage`), 179 of 199 windows for the chart
  canaries and 100 for the gas D case. It is kept in the run record and never sent to the model (as since 10-28).
- **Console:** the 0.1-min rounding (rows up to 3 s after t; 199 of 199 for every t+1 s case) and the blood-gas
  specimen path (`lab_display._chart_copies`), whose real exposure was 0 of 712 on 12-01. Physician console only.
- **Scores notebook:** the documented gaps (VASO single entry, GCS carried forward, the gas classifier). The
  scores are not part of the thesis since 11-22.
- **LightGBM features:** every block passes, and A reproduces work_gold_all in 0 of 199 differing windows for all
  seven blocks. One edge row "deviates", as on 12-07 (0 of 712): a lab result exactly at t reaches the lab
  features in 0 of 199 windows, the documented float32 tie in `build_labs.py`, on the conservative side. The
  official model reads no labs since 59e5a05 in any case.

The report sits at `checks/canary/report.md` and `report.json` (overwriting the 12-07 run of 395c477). It names
example stays by their ids, so it is not committed; `git checkout` restores the 12-07 version. Delete the cache
directory once the report is no longer needed.
