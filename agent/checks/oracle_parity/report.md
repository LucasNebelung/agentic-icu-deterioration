# Agent vs Oracle parity - 2026-12-09 10:01

`python tools/oracle_parity_check.py `

## 1 Same windows

- Agent test windows (k = 3): 897
- official_v2_test_agent: 897 Oracle windows; agent windows without one 0, Oracle windows the agent never runs 0
- official_v2_test_agent_retest: 60 Oracle windows; agent windows without one 837, Oracle windows the agent never runs 0
- Validation: payload windows = manifest windows for 20/20 patients

## 2 Label attached to the agent's output (status_assessment.oracle_record)

- validation: 60/60 from the official set; other runs: none
- test_k3: 897/897 from the official set; other runs: none

## 3 Same question

| block | Oracle prompt | agent prompt |
|---|---|---|
| RealICU 1A/1B (verbatim) | yes | yes |
| OUTPUT_MAPPING | yes | yes |
| PROBLEM_REPORTING | yes | yes |
| DOMAIN_REPORTING (agent) | no | yes |
| ANSWER_SET, 3 labels (agent) | no | yes |
| ORACLE_ANSWER_SET, 4 labels (Oracle) | yes | no |

## 4 Same record (60 validation windows)

| source | Oracle rows readable at the end | agent has them | agent misses | agent reads before the rule | agent reads after the end | agent only |
|---|---|---|---|---|---|---|
| CHARTEVENTS | 36750 | 36750 | 0 | 0 | 0 | 16922 |
| INPUTEVENTS | 1345 | 1345 | 0 | 3 | 0 | 0 |
| LABEVENTS | 4430 | 4430 | 0 | 0 | 0 | 655 |
| MICROBIOLOGY | 172 | 172 | 0 | 0 | 0 | 0 |
| NOTEEVENTS | 296 | 296 | 0 | 0 | 0 | 0 |
| OUTPUTEVENTS | 667 | 667 | 0 | 0 | 0 | 0 |
| PRESCRIPTIONS | 1214 | 1214 | 0 | 0 | 0 | 0 |
| PROCEDUREEVENTS | 248 | 248 | 0 | 0 | 0 | 0 |
| SERVICES | 69 | 69 | 0 | 0 | 0 | 0 |

Oracle-only at the window end, by reason (rows summed over windows):

- 49118 charted after the window end (hindsight)
- 1031 PRESCRIPTIONS: charted before the end, not yet stored or resulted
- 957 CHARTEVENTS: charted before the end, not yet stored or resulted
- 146 LABEVENTS: charted before the end, not yet stored or resulted
- 35 NOTEEVENTS: charted before the end, not yet stored or resulted
- 29 OUTPUTEVENTS: charted before the end, not yet stored or resulted
- 26 INPUTEVENTS: charted before the end, not yet stored or resulted
- 5 withheld from the agent: Discharge summary
- 2 PROCEDUREEVENTS: charted before the end, not yet stored or resulted
- 1 MICROBIOLOGY: charted before the end, not yet stored or resulted

Agent-only chart items: 269; rows of items the tools print: 3768

| item | rows | windows | printed in |
|---|---|---|---|
| Ectopy Type 1 | 844 | 55 | 55 |
| Less Restrictive Measures | 488 | 16 | 0 |
| Assistance Device | 428 | 57 | 0 |
| Turn | 419 | 57 | 16 |
| Head of Bed | 407 | 57 | 0 |
| Activity | 405 | 57 | 25 |
| Position | 398 | 57 | 57 |
| Activity Tolerance | 394 | 57 | 0 |
| Therapeutic Bed | 313 | 50 | 0 |
| Education Topic | 283 | 41 | 0 |
| Alarms On | 275 | 58 | 0 |
| Parameters Checked | 261 | 58 | 0 |
| Anti Embolic Device | 219 | 37 | 0 |
| Anti Embolic Device Status | 205 | 37 | 0 |
| ST Segment Monitoring On | 195 | 48 | 0 |
| 20 Gauge placed in outside facility | 185 | 41 | 0 |
| Skin Temperature | 183 | 55 | 0 |
| Skin Condition | 183 | 55 | 0 |
| Braden Sensory Perception | 171 | 55 | 0 |
| Braden Moisture | 171 | 55 | 0 |
| Braden Activity | 171 | 55 | 0 |
| Braden Mobility | 171 | 55 | 0 |
| Braden Nutrition | 171 | 55 | 0 |
| Pressure Reducing Device | 171 | 28 | 0 |
| Braden Friction/Shear | 168 | 55 | 0 |

Not compared row by row: the bedside monitor (one renderer for both since payload v3; compared line by line in oracle_text_parity_check.py). The medication orders are compared since 2026-12-06. A chart row counts as the agent's once a tool admits it; whether every admitted row is also printed is checked by item name only (last column) and, for every record, on the printed text by oracle_text_parity_check.py.
