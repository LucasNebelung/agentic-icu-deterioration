"""Laboratory reference ranges, as the hospital's own laboratory reported them.

Generated, not written by hand. MIMIC-III's ``LABEVENTS`` has no reference range
at all - only a ``flag`` reading "abnormal" or "delta", which says a value is
outside a range it never prints. MIMIC-IV's ``labevents`` does carry
``ref_range_lower`` and ``ref_range_upper``, and both databases are the same
hospital's laboratory (BIDMC) with the same assays and the same analyte names, so
these are the ranges that were on the report the treating team read - not a
textbook's.

Built 2026-09-16 from the local MIMIC-IV parquet mirror:

    with lab as (
      select lower(d.label) as label, lower(d.fluid) as fluid, p.gender,
             l.ref_range_lower as lo, l.ref_range_upper as hi
      from labevents l join d_labitems d using (itemid)
                       join patients p using (subject_id)
      where l.ref_range_lower is not null and l.ref_range_upper is not null)
    -- most common (lo, hi) per analyte and sex

covering the 185 analytes that appear in the waveform cohort's own admissions;
118 of them have a range and 11 differ by sex. Keys are the lower-cased
``D_LABITEMS.label``; a non-blood fluid is suffixed ``|fluid``. A pair is one
range; a dict is ``{"F": ..., "M": ...}``.

Regenerate with ``tools/build_lab_reference.py`` if the mirror changes.
"""

from __future__ import annotations

LAB_REFERENCE: dict[str, object] = {
    "% hemoglobin a1c": (4.8, 5.9),
    "acetaminophen": (10, 30),
    "alanine aminotransferase (alt)": (0, 40),
    "albumin": (3.5, 5.2),
    "alkaline phosphatase": {"F": (35, 105), "M": (40, 130)},
    "ammonia": (10, 60),
    "amylase": (0, 100),
    "anion gap": (8, 20),
    "asparate aminotransferase (ast)": (0, 40),
    "atypical lymphocytes": (0, 0),
    "bands": (0, 5),
    "basophils": (0, 1),
    "bicarbonate": (22, 32),
    "bilirubin, direct": (0, 0.3),
    "bilirubin, total": (0, 1.5),
    "c-reactive protein": (0, 5),
    "calcium, total": (8.4, 10.3),
    "calculated bicarbonate, whole blood": (21, 30),
    "calculated total co2": (21, 30),
    "carboxyhemoglobin": (0, 5),
    "chloride": (96, 108),
    "chloride, whole blood": (96, 108),
    "cholesterol, hdl": (41, 999),
    "cholesterol, ldl, calculated": (0, 129),
    "cholesterol, total": (0, 199),
    "ck-mb index": (0, 6),
    "cortisol": (2, 20),
    "creatine kinase (ck)": {"F": (29, 201), "M": (47, 322)},
    "creatine kinase, mb isoenzyme": (0, 10),
    "creatinine": {"F": (0.4, 1.1), "M": (0.5, 1.2)},
    "d-dimer": (0, 500),
    "digoxin": (0.9, 2),
    "eosinophils": (1, 7),
    "epithelial cells|urine": (0, 20),
    "ethanol": (10, 10),
    "ferritin": {"F": (13, 150), "M": (30, 400)},
    "fibrin degradation products": (0, 10),
    "fibrinogen, functional": (180, 400),
    "folate": (2, 20),
    "free calcium": (1.12, 1.32),
    "gentamicin": (5, 10),
    "glucose": (70, 100),
    "glucose|urine": (0, 0),
    "granular casts|urine": (0, 0),
    "haptoglobin": (30, 200),
    "hematocrit": {"F": (34, 45), "M": (40, 51)},
    "hemoglobin": {"F": (11.2, 15.7), "M": (13.7, 17.5)},
    "hyaline casts|urine": (0, 0),
    "inr(pt)": (0.9, 1.1),
    "iron": {"F": (30, 160), "M": (45, 160)},
    "iron binding capacity, total": (260, 470),
    "ketone|urine": (0, 0),
    "lactate": (0.5, 2),
    "lactate dehydrogenase (ld)": (94, 250),
    "lipase": (0, 60),
    "lymphocytes": (19, 53),
    "lymphocytes|ascites": (0, 0),
    "lymphocytes|other body fluid": (0, 0),
    "lymphocytes|pleural": (0, 0),
    "macrophage|ascites": (0, 0),
    "magnesium": (1.6, 2.6),
    "mch": (26, 32),
    "mchc": (32, 37),
    "mcv": (82, 98),
    "mesothelial cell|ascites": (0, 0),
    "metamyelocytes": (0, 0),
    "monocytes": (5, 13),
    "monocytes|ascites": (0, 0),
    "monos|other body fluid": (0, 0),
    "monos|pleural": (0, 0),
    "myelocytes": (0, 0),
    "neutrophils": (34, 71),
    "ntprobnp": {"F": (0, 624), "M": (0, 852)},
    "nucleated red cells": (0, 0),
    "osmolality, measured": (275, 310),
    "pco2": (35, 45),
    "ph": (7.35, 7.45),
    "phenytoin": (10, 20),
    "phosphate": (2.7, 4.5),
    "ph|urine": (5, 8),
    "platelet count": (150, 400),
    "po2": (85, 105),
    "polys|ascites": (0, 0),
    "polys|other body fluid": (0, 0),
    "polys|pleural": (0, 0),
    "potassium": (3.3, 5.1),
    "potassium, whole blood": (3.3, 5.1),
    "protein, total": (6.4, 8.3),
    "protein/creatinine ratio|urine": (0, 0.2),
    "protein|urine": (0, 0),
    "pt": (9.4, 12.5),
    "ptt": (25, 36.5),
    "rbc, ascites|ascites": (0, 0),
    "rbc, pleural|pleural": (0, 0),
    "rbc|urine": (0, 2),
    "rdw": (10.5, 15.5),
    "red blood cells": {"F": (3.9, 5.2), "M": (4.6, 6.1)},
    "reticulocyte count, automated": (0.4, 2),
    "sedimentation rate": {"F": (0, 20), "M": (0, 15)},
    "sodium": (133, 145),
    "sodium, whole blood": (133, 145),
    "specific gravity|urine": (1.001, 1.035),
    "tacrofk": (5, 20),
    "thyroid stimulating hormone": (0.27, 4.2),
    "thyroxine (t4)": (4.6, 12),
    "thyroxine (t4), free": (0.93, 1.7),
    "tobramycin": (6, 10),
    "transferrin": (200, 360),
    "triglycerides": (0, 149),
    "troponin t": (0, 0.01),
    "urea nitrogen": (6, 20),
    "uric acid": {"F": (2.4, 5.7), "M": (3.4, 7)},
    "urobilinogen|urine": (0.2, 1),
    "valproic acid": (50, 100),
    "vancomycin": (10, 20),
    "vitamin b12": (240, 900),
    "wbc|urine": (0, 5),
    "white blood cells": (4, 10),
}
