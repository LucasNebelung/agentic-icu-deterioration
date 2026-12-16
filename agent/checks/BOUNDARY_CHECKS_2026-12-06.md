# Parity and boundary checks after the agent prints every Oracle record (2026-12-06)

Decided 2026-12-06: the agent prints the 157 chart items it did not show yet, then the parity and leakage checks run
again. The agent's tools now print every chart item of the frozen Oracle's chart
rule (payload icu-gold-v4), the ventilator table of the stay so far with the ventilator mode's changes, every output
entry, every earlier lab result with its draw time and the nurses' admission history; Notes and Imaging no longer take a
report without a store time for a save of another (status_assessment.py, note of 2026-12-06). All checks ran on that
code; counts only, no patient values or stay ids.

## Printed-text parity, Oracle -> agent (`tools/oracle_text_parity_check.py`, `oracle_text_parity/report.md`)

8 physician-check patients (parity_pilot_v9), 79 window ends, 114,921 readable records summed over window ends.
Not printed: 0 in every source, except 473 rows "Specimen Type (Blood)", a name that the physicians' console derives
for blood gases (oracle/src/icu_gold/lab_display.py) and that is not in the Oracle's payload; it is not added to the
agent, which would otherwise read more than the Oracle. On 2026-12-04 the same check listed 161 items never printed
(27,078 chart rows, 2,534 lab rows, 1,779 output rows, 32 notes). "Printed, not at its time" is left with the unchanged
repeats of a finding (shown when first charted and whenever it changed, by design) and the latest urine results, whose
one time stands in the specimen's header. Bedside monitor: 0 half-hour lines and 0 own minute blocks differ beyond the
61 rhythm entries the Oracle reads in hindsight, as on 12-04.

## Record parity, Oracle -> agent and back (`tools/oracle_parity_check.py`, `oracle_parity/report.md`)

20 agent-validation patients (official_v2_val p001-p020), 60 windows. Same windows (300 test agent windows, all
labelled by official_v2_test_agent), same label attached (60/60 and 300/300 from the official v2 sets), same question.
Rows the agent misses: 0 in every source; the medication orders are compared since this run (932/932). "Agent reads
before the rule" (labs 75, notes 12, orders 81) is the band 24-48 h before ICU admission: the physicians' console
rule (label_review_gui.AGENT_PRE_ICU_LOOKBACK_MIN = 24 h) is older than the agent's 48 h (status-v18); with 48 h the
column is 0 except the 3 infusion rows already listed on 2026-11-25.

Other direction (counted separately, scratch): the Oracle's extract treats a chart value that is the word "None" as
empty (`extract._clean`), so it never reads negative findings such as "Ectopy Type 1: None" or "Pain Type: None"; the
agent prints them. On the 20 patients: 1,058 of 18,944 chart rows in the Oracle's chart rule (5.6 %), 28 items.
Open, to be decided by the author (keep and document, or drop them in the agent too).

## Leakage audit, part "served" (`tools/leakage_audit.py --part served`, log `leakage_audit_served_2026-12-06.log`)

72 v6 test stays, 712 windows; the audit now also calls the ventilator table and the new respiratory entries. All 14
checks 0 of 712 windows, no tool raised: no boundary violation, no late entry, no lab result before its turnaround or
its ICU-chart copy, no lab clock offset, no culture stage or radiology report early, no order before its day ended, no
infusion, line or ventilation state wrong.

## Input parity, LightGBM -> agent (`tools/lgbm_input_parity_check.py --patients 100`, `lgbm_parity/report.md`)

Validation p001-p100 (official_v2_val), 300 windows, the model's call at t and its three calls before: every input in
the agent's text, as on 2026-12-03 - monitor minutes 274,489, ventilator and oxygen rows 3,939 (the table now covers
the stay so far), temperature rows 1,488, vasopressor administrations 110; 0 missing in each, 0 boundary violations.

## Display-only follow-ups, the same evening

After the checks above the tools' text changed in display only (status_assessment.py, note of 2026-12-06): a checkbox
prints yes / no instead of 1 / 0, a label without MetaVision's build marker ("Safety Measures_U_1" as "Safety
Measures"), temperatures to one decimal, rates and amounts to three significant digits; Background drops "Charted in
metavision" (all 1,299 stays of the official sets are MetaVision); CurrentTherapy's closing line names the whole stay;
an admission without any note reads like a stay without a note yet. No reader's data access changed, so the record
parity, the LightGBM input parity and the leakage audit above stand. The printed-text parity was rerun on the new text
(the check reads a checkbox and a renamed label through the agent's own `display_value` and `display_label`): the same
counts in every source, 0 not printed except the 473 console-only specimen rows.

## Canary test (`tools/canary_test.py --workers 4`)

The report (`canary/report.md`, `.json`) stays local: it names example stays by their ids. The version in git is
the run of 2026-12-01.

Full run on the 72 v6 test stays, 712 windows, every stay computed afresh on the code of the first sections (the workers
import it once at the start, before the display-only follow-ups, which change no data access). Verdict FAIL with the
same 32 failing rows and the same 712 forbidden markers as on 2026-12-01, each explained in
`BOUNDARY_CHECKS_2026-11-30.md`: the agent's chart canaries reach only the handover list of the run record, which is
never sent to the model (692 windows); a monitor sample up to 1 s after t falls into the last minute, as the waveform
header's fractional seconds are truncated (150 windows); the console's rows 1 s after t (its availability is rounded to
0.1 min) and its derived blood-gas specimen name; the clinical scores' inputs, which left the thesis. All LightGBM
feature blocks pass, and the reproduction against work_gold_all is unchanged. Nothing new failed. The only differences
from 2026-12-01 are positive controls that now show in more agent windows (monitor 582 instead of 576, GCS carried
forward 712 instead of 711), as the agent's text covers more of the stay.

Runtime 645.5 min against 84.8 min on 2026-12-01, which took 44 of the 72 stays from its cache; per stay 2.7 times as
long (median 2,014 against 750 s), the canary calling every tool for every variant of a window. The tools themselves
stay fast: all twelve together take 2.7 to 5.0 s at the eight longest validation windows, Vitals the most (up to
3.3 s), NursingAssessment up to 0.6 s.
