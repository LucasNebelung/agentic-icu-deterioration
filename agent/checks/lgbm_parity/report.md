# LightGBM -> agent input parity

2026-12-06T20:34:18: 100 validation patients, 300 windows, the model's call at t and its three calls before (t-30, t-60, t-90).

| input | used by the model | not in the agent's text |
|---|---|---|
| monitor minutes (Vitals, 150-minute block) | 274,489 | 0 |
| ventilator and oxygen rows (RespiratorySupport table, stay so far) | 3,939 | 0 |
| temperature rows (Vitals flowsheet, 15 min) | 1,488 | 0 |
| vasopressor administrations (CurrentTherapy, whole stay) | 110 | 0 |

Boundary violations while checking: 0.
