# Boundary checks on the current code (2026-11-30)

A review note on the draft (3.5.3): rerun the leakage audit and the
canary test on the code after the parity changes (minute table, shared half-hour monitor view, agent status-v18-1ab,
Oracle payload icu-gold-v3 opt-in). Both tools ran unchanged on the 72 v6 test stays (712 windows).

## Leakage audit, part "served" (`tools/leakage_audit.py --part served`)

All 14 checks 0 of 712 windows: no boundary violation, no late entry, no lab result before its turnaround or before
its ICU-chart copy, no lab clock offset, no culture stage or radiology report early, no order before its day ended,
no stopped infusion shown running, no running infusion with end or total, no line or ventilation state wrong.
Log: `checks/leakage_audit_served_2026-11-30.log`.

## Canary test (`tools/canary_test.py`)

Quick run (6 stays, 12 windows; `canary/report_quick_2026-11-30.md`) and the full run of 2026-12-01 00:13
(`canary/report.md`, 712 windows, 72 stays, 84.8 min on 4 workers; verdict FAIL as on 30.10., 32 failing rows against 23).
Against the full run of 2026-10-30 (708 windows; `git show 904f442:agent/checks/canary/report.md`):

| consumer | failing case | 30.10. | 01.12. | what it is |
|---|---|---|---|---|
| agent | chart canaries in the "Handover (run record, not sent)" reader | 688/708 | 692/712 | `concept_coverage` is taken on the unclipped chart, but this field is never rendered for the LLM (no information reaches the agent) |
| agent | gas with chart rows filed after t, same reader | 257/708 | 257/712 | same field, same reason |
| agent | monitor sample 1 s after t | 150/635 | 150/576 | the waveform header's fractional seconds are truncated, so a sample <= 1 s after t can fall into the last minute; no information gain |
| console | rows exactly 1 s after t (chart, note, output, input, procedure, lab, culture) | 708/708 | 712/712 | the payload's availability is rounded to 0.1 min; real exposure 3/708 on 28.10. |
| console | infusion running / line in place (future part of a running span) | 708/708 | **0** | fixed on 30.10. (rate, trend, norepinephrine equivalents, mL so far; no end, no total) |
| console | derived "Specimen Type (Blood)" rows (lab t+1min 52, LABEVENTS clock 25, not back 25, gas filed after t 31, micro date only 233, micro pending 49, micro sensitivities 258, input/output/procedure stored t+60 3 each) | - | see left | **new** since the console names a blood gas's specimen (17.11.): `oracle/src/icu_gold/lab_display._chart_copies` votes from all ICU-chart copies of the stay, without a storetime cut, so canary copies filed after t change the vote. The other sources' rows show the same specimen diff because their canaries share a variant with the gas canaries. Console only (the agent does not use `lab_display`) |
| console | monitor after t | - | 1/711 | one window: the vasopressor-load line counts the infusion canary that starts 1 s after t, i.e. the 0.1-min rounding above; listed under monitor most likely because the canaries share a variant (not traced further) |
| console | note date only (ECG, Echo, Nursing) | 1/707 | 1/711 | milestone tie order (CT head / CT chest), no content crosses t |
| scores | SOFA/APACHE inputs (vaso single entries, GCS carried forward, gas classifier) | 655 / 316 / 699 | 656 / 320 / 703 | the clinical scores left the thesis on 22.11.; Table 2's NEWS2 (results/cohort_severity.py) uses none of these paths |
| features | - | clean | clean | all LightGBM feature blocks pass; the reproduction against work_gold_all is 0 of 712 windows different in all seven blocks |

**Real exposure of the new specimen finding: 0 of 712 windows** (`checks/specimen_exposure_2026-12-01.py`, duckdb on
the 72 stays). The console names 357 of 466 blood-gas draws; in all 2,003 window x draw pairs where a specimen row
is readable at the window end, the vote from copies stored by then (and results readable by then) gives the same
word. Reason: MetaVision stores the chart copies a median 3 min after the draw (95th percentile 7, maximum 49 min),
and a copied result becomes readable only at its copy's storetime, so when the specimen row becomes readable its
copies are already there. Same class as the run-record list: a code path without a cut that real data never
exercises. Fix if wanted (one line): pass the window end to `lab_display.add_specimens` and keep only copies stored
by then. Not applied: study code, the author's call; the other low findings stay documented limitations (decided 30.10.).

Not yet covered by the canary: the Oracle payload v3 (opt-in, hindsight by design) and the LightGBM parity features
(not built). Both should get a canary consumer when they become the official path.
