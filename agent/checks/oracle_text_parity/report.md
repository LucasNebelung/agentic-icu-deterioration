# Oracle -> agent parity on the printed text (every record of the parity payload)

2026-12-09T10:01:14: 8 physician-check patients (parity_pilot_v9), 79 window ends, 115,463 Oracle records readable at those ends (summed over window ends).

| source | printed with its time | printed, not at its time | not printed | not printed by design |
|---|---|---|---|---|
| CHARTEVENTS | 47,820 | 39,078 | 0 | 0 |
| INPUTEVENTS | 4,977 | 0 | 0 | 1,221 |
| LABEVENTS | 15,061 | 224 | 473 | 0 |
| MICROBIOLOGY | 689 | 0 | 0 | 0 |
| NOTEEVENTS | 360 | 0 | 0 | 0 |
| OUTPUTEVENTS | 1,849 | 0 | 0 | 0 |
| PRESCRIPTIONS | 2,837 | 0 | 0 | 252 |
| PROCEDUREEVENTS | 536 | 0 | 0 | 0 |
| SERVICES | 86 | 0 | 0 | 0 |

Bedside monitor (same renderer for both): 9,207 half-hour lines, 61 differ only in the nurse-charted rhythm (charted before the end, stored after it: the Oracle reads it in hindsight), 0 differ otherwise. Minute blocks of the window itself: 79, 0 differ. Minute blocks of the request's earlier windows (the Oracle reads them, the agent's block covers only its own last 150 min): 351.

## Chart items and sources the agent never prints

| item | source / category | rows |
|---|---|---|
| Specimen Type (Blood) | LABEVENTS | 473 |

## Printed in part (rows not printed)

| item | source / category | rows | not printed | undated | printed by |
|---|---|---|---|---|---|

## Printed, but not at the record's own time (top 40)

| item | source | rows | undated | printed by |
|---|---|---|---|---|
| Heart rhythm | CHARTEVENTS | 2,452 | 2,068 | NursingAssessmentAndNotes |
| Safety Measures_U_1 | CHARTEVENTS | 3,140 | 991 | NursingAssessmentAndNotes |
| Temperature Site | CHARTEVENTS | 814 | 668 | NursingAssessmentAndNotes |
| Reason for Restraint (Non-violent) | CHARTEVENTS | 685 | 526 | NursingAssessmentAndNotes |
| Airway type | CHARTEVENTS | 616 | 501 | NursingAssessmentAndNotes |
| O2 delivery device | CHARTEVENTS | 660 | 495 | NursingAssessmentAndNotes |
| Circulation/Skin Integrity | CHARTEVENTS | 545 | 491 | NursingAssessmentAndNotes |
| Restraint Ordered (Non-violent) | CHARTEVENTS | 538 | 485 | NursingAssessmentAndNotes |
| Restraint Device (Non-violent) | CHARTEVENTS | 553 | 485 | NursingAssessmentAndNotes |
| Restraint (Non-violent) | CHARTEVENTS | 630 | 484 | NursingAssessmentAndNotes |
| Restraint Location | CHARTEVENTS | 553 | 482 | NursingAssessmentAndNotes |
| Pain Assessment Method | CHARTEVENTS | 637 | 466 | NursingAssessmentAndNotes |
| Restraints Evaluated | CHARTEVENTS | 524 | 454 | NursingAssessmentAndNotes |
| Pain Management | CHARTEVENTS | 808 | 450 | NursingAssessmentAndNotes |
| RLL Lung Sounds | CHARTEVENTS | 599 | 443 | NursingAssessmentAndNotes |
| LLL Lung Sounds | CHARTEVENTS | 589 | 415 | NursingAssessmentAndNotes |
| Pain Present | CHARTEVENTS | 614 | 414 | NursingAssessmentAndNotes |
| Gag Reflex | CHARTEVENTS | 505 | 410 | NursingAssessmentAndNotes |
| Respiratory Pattern | CHARTEVENTS | 515 | 380 | NursingAssessmentAndNotes |
| Cough Reflex | CHARTEVENTS | 513 | 374 | NursingAssessmentAndNotes |
| Urine Source | CHARTEVENTS | 479 | 373 | NursingAssessmentAndNotes |
| Oral Cavity | CHARTEVENTS | 451 | 372 | NursingAssessmentAndNotes |
| Abdominal Assessment | CHARTEVENTS | 617 | 365 | NursingAssessmentAndNotes |
| RUL Lung Sounds | CHARTEVENTS | 599 | 364 | NursingAssessmentAndNotes |
| Diet Type | CHARTEVENTS | 480 | 362 | NursingAssessmentAndNotes |
| Respiratory Effort | CHARTEVENTS | 498 | 357 | NursingAssessmentAndNotes |
| LUL Lung Sounds | CHARTEVENTS | 599 | 354 | NursingAssessmentAndNotes |
| Side Rails | CHARTEVENTS | 565 | 343 | NursingAssessmentAndNotes |
| Pain Location | CHARTEVENTS | 577 | 338 | NursingAssessmentAndNotes |
| Pupil Response Right | CHARTEVENTS | 493 | 337 | NursingAssessmentAndNotes |
| Pupil Response Left | CHARTEVENTS | 493 | 336 | NursingAssessmentAndNotes |
| Pain Level Acceptable | CHARTEVENTS | 516 | 328 | NursingAssessmentAndNotes |
| 18 Gauge Site Appear | CHARTEVENTS | 391 | 320 | NursingAssessmentAndNotes |
| Pupil Size Left | CHARTEVENTS | 494 | 317 | NursingAssessmentAndNotes |
| Urine Appearance | CHARTEVENTS | 473 | 316 | NursingAssessmentAndNotes |
| Pupil Size Right | CHARTEVENTS | 494 | 315 | NursingAssessmentAndNotes |
| Ectopy Type 1 | CHARTEVENTS | 547 | 314 | NursingAssessmentAndNotes |
| Motor R Leg | CHARTEVENTS | 348 | 303 | NursingAssessmentAndNotes |
| Motor L Leg | CHARTEVENTS | 348 | 302 | NursingAssessmentAndNotes |
| Speech | CHARTEVENTS | 375 | 297 | NursingAssessmentAndNotes |

Longest printed text per tool: Background 3,261, CurrentTherapy 44,071, FluidBalance 2,701, Imaging 18,659, Labs 14,917, NursingAssessmentAndNotes 44,853, Procedures 1,164, Vitals 99,346, handover 608 characters.
