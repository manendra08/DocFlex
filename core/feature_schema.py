"""
Single source of truth for every model input.

Each disease has an ordered list of `InputField`s. A field knows:
  * its form/API key (kept identical to the 6th-semester forms),
  * the column name the *trained model* expects (`model_col`),
  * units, plausible limits, reference range, and UI options.

Important dataset fixes captured here
-------------------------------------
1. Liver (ILPD dataset): the CSV header is shifted against its values.
   The column the model calls `tot_proteins` actually holds Alkaline
   Phosphatase (IU/L), `albumin` holds SGPT/ALT, `ag_ratio` holds SGOT/AST,
   `sgpt` holds Total Proteins, `sgot` holds Albumin and `alkphos` holds the
   A/G ratio.  The `model_col` values below route each real lab value into
   the column the model was actually trained on.
2. Kidney: in the training data `Rbc = 1` means *normal* urine RBC and
   `Rbc = 0` means *abnormal* (all 47 abnormal rows are CKD). The old form
   sent the opposite.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InputField:
    key: str                       # form / API key
    label: str
    model_col: str                 # column name used when the model was trained
    unit: str = ""
    kind: str = "num"              # "num" | "cat"
    options: list = field(default_factory=list)   # [(value, label)] for categorical
    min: Optional[float] = None    # hard plausibility limits (reject outside)
    max: Optional[float] = None
    step: str = "any"
    normal: Optional[tuple] = None # (low, high) adult reference range, for flags
    help: str = ""
    in_reports: bool = True        # usually present on a lab/clinical report?


DISEASES = {
    "diabetes": {
        "title": "Diabetes",
        "specialty": "Endocrinology",
        "icon": "🩸",
        "positive_label": "Diabetes risk",
        "negative_label": "No diabetes indicated",
        "model_name": "Random Forest",
        "fields": [
            InputField("pregnancies", "Pregnancies", "Pregnancies", "", min=0, max=20, step="1",
                       help="Number of times pregnant (0 for men).", in_reports=False),
            InputField("glucose", "Plasma Glucose", "Glucose", "mg/dL", min=20, max=600, normal=(70, 140),
                       help="2-hour OGTT / post-prandial glucose (training data). Fasting or random glucose is used if that is all the report has."),
            InputField("blood_pressure", "Diastolic Blood Pressure", "BloodPressure", "mm Hg", min=20, max=160,
                       normal=(60, 80), help="The lower BP number."),
            InputField("skin_thickness", "Triceps Skin Fold", "SkinThickness", "mm", min=1, max=100,
                       normal=(10, 40), in_reports=False),
            InputField("insulin", "Serum Insulin (2-hour)", "Insulin", "µU/mL", min=1, max=900, normal=(16, 166)),
            InputField("bmi", "BMI", "BMI", "kg/m²", min=10, max=80, normal=(18.5, 24.9)),
            InputField("diabetes_pedigree", "Diabetes Pedigree Function", "DiabetesPedigreeFunction", "",
                       min=0, max=3, step="0.001", help="Family-history score (0.08–2.4).", in_reports=False),
            InputField("age", "Age", "Age", "years", min=1, max=120, step="1"),
        ],
    },
    "heart": {
        "title": "Heart Disease",
        "specialty": "Cardiology",
        "icon": "❤️",
        "positive_label": "Heart disease risk",
        "negative_label": "No heart disease indicated",
        "model_name": "Random Forest",
        "fields": [
            InputField("age", "Age", "Age", "years", min=1, max=120, step="1"),
            InputField("sex", "Sex", "Sex", kind="cat", options=[("M", "Male"), ("F", "Female")]),
            InputField("chest_pain", "Chest Pain Type", "ChestPainType", kind="cat",
                       options=[("ASY", "ASY — Asymptomatic"), ("ATA", "ATA — Atypical angina"),
                                ("NAP", "NAP — Non-anginal pain"), ("TA", "TA — Typical angina")],
                       in_reports=False),
            InputField("resting_bp", "Resting Systolic BP", "RestingBP", "mm Hg", min=60, max=260, normal=(90, 129),
                       help="The upper BP number."),
            InputField("cholesterol", "Total Cholesterol", "Cholesterol", "mg/dL", min=50, max=700, normal=(0, 199)),
            InputField("fasting_bs", "Fasting Blood Sugar > 120 mg/dL", "FastingBS", kind="cat",
                       options=[("0", "No (≤ 120 mg/dL)"), ("1", "Yes (> 120 mg/dL)")]),
            InputField("resting_ecg", "Resting ECG", "RestingECG", kind="cat",
                       options=[("Normal", "Normal"), ("ST", "ST-T wave abnormality"),
                                ("LVH", "Left ventricular hypertrophy")]),
            InputField("max_hr", "Max Heart Rate Achieved", "MaxHR", "bpm", min=50, max=230, step="1",
                       help="From a treadmill / stress test."),
            InputField("exercise_angina", "Exercise-Induced Angina", "ExerciseAngina", kind="cat",
                       options=[("N", "No"), ("Y", "Yes")]),
            InputField("oldpeak", "ST Depression (Oldpeak)", "Oldpeak", "mm", min=-3, max=7, normal=(0, 1)),
            InputField("st_slope", "ST Slope (peak exercise)", "ST_Slope", kind="cat",
                       options=[("Up", "Upsloping"), ("Flat", "Flat"), ("Down", "Downsloping")]),
        ],
    },
    "kidney": {
        "title": "Chronic Kidney Disease",
        "specialty": "Nephrology",
        "icon": "🫘",
        "positive_label": "Chronic kidney disease risk",
        "negative_label": "No CKD indicated",
        "model_name": "Logistic Regression",
        "fields": [
            InputField("bp", "Diastolic Blood Pressure", "Bp", "mm Hg", min=30, max=180, normal=(60, 80)),
            InputField("sg", "Urine Specific Gravity", "Sg", "", min=1.000, max=1.040, step="0.001",
                       normal=(1.005, 1.030)),
            InputField("al", "Urine Albumin (0–5)", "Al", "grade", min=0, max=5, step="0.5", normal=(0, 0),
                       help="Nil=0, Trace≈0.5, +=1 … ++++=4"),
            InputField("su", "Urine Sugar (0–5)", "Su", "grade", min=0, max=5, step="0.5", normal=(0, 0)),
            InputField("rbc", "Urine Red Blood Cells", "Rbc", kind="cat",
                       options=[("1", "Normal"), ("0", "Abnormal")]),
            InputField("bu", "Blood Urea", "Bu", "mg/dL", min=1, max=450, normal=(15, 45)),
            InputField("sc", "Serum Creatinine", "Sc", "mg/dL", min=0.1, max=80, step="0.01", normal=(0.6, 1.3)),
            InputField("sod", "Sodium", "Sod", "mEq/L", min=90, max=180, normal=(135, 145)),
            InputField("pot", "Potassium", "Pot", "mEq/L", min=1.5, max=12, normal=(3.5, 5.1)),
            InputField("hemo", "Hemoglobin", "Hemo", "g/dL", min=2, max=25, normal=(12, 17)),
            InputField("wbcc", "WBC Count", "Wbcc", "cells/µL", min=500, max=60000, step="1", normal=(4000, 11000)),
            InputField("rbcc", "RBC Count", "Rbcc", "million/µL", min=1, max=9, step="0.01", normal=(4.0, 6.0)),
            InputField("htn", "Hypertension", "Htn", kind="cat", options=[("0", "No"), ("1", "Yes")]),
        ],
    },
    "liver": {
        "title": "Liver Disease",
        "specialty": "Hepatology",
        "icon": "🧬",
        "positive_label": "Liver disease risk",
        "negative_label": "No liver disease indicated",
        "model_name": "Random Forest",
        "fields": [
            InputField("age", "Age", "age", "years", min=1, max=120, step="1"),
            InputField("gender", "Gender", "gender", kind="cat", options=[("Male", "Male"), ("Female", "Female")]),
            InputField("tot_bil", "Total Bilirubin", "tot_bilirubin", "mg/dL", min=0.05, max=80, step="0.01",
                       normal=(0.2, 1.2)),
            InputField("direct_bil", "Direct Bilirubin", "direct_bilirubin", "mg/dL", min=0.0, max=40, step="0.01",
                       normal=(0.0, 0.3)),
            # ↓ shifted ILPD columns — see module docstring
            InputField("alkphos", "Alkaline Phosphatase", "tot_proteins", "IU/L", min=10, max=3000, normal=(44, 147)),
            InputField("sgpt", "SGPT / ALT", "albumin", "IU/L", min=1, max=5000, normal=(7, 56)),
            InputField("sgot", "SGOT / AST", "ag_ratio", "IU/L", min=1, max=5000, normal=(8, 48)),
            InputField("tot_proteins", "Total Proteins", "sgpt", "g/dL", min=2, max=12, step="0.1", normal=(6.0, 8.3)),
            InputField("albumin", "Albumin", "sgot", "g/dL", min=0.5, max=7, step="0.1", normal=(3.5, 5.0)),
            InputField("ag_ratio", "A/G Ratio", "alkphos", "", min=0.1, max=4, step="0.01", normal=(1.0, 2.2)),
        ],
    },
}


def fields_for(disease):
    return DISEASES[disease]["fields"]


def field_map(disease):
    return {f.key: f for f in fields_for(disease)}


def coerce_value(f: InputField, raw):
    """Convert a raw form/extracted value to the right python type. None if empty."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    if f.kind == "cat":
        val = str(raw).strip()
        allowed = [o[0] for o in f.options]
        if val in allowed:
            return val
        # tolerate e.g. "male", "m", 1.0
        low = val.lower()
        for o in f.options:
            if low in (o[0].lower(), o[1].lower()) or low == o[1].split(" ")[0].lower():
                return o[0]
        try:
            num = str(int(float(val)))
            if num in allowed:
                return num
        except ValueError:
            pass
        raise ValueError(f"{f.label}: '{raw}' is not one of {allowed}")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{f.label}: '{raw}' is not a number")
    if f.min is not None and v < f.min or f.max is not None and v > f.max:
        raise ValueError(f"{f.label}: {v} is outside the plausible range {f.min}–{f.max} {f.unit}".strip())
    return v


def flag_value(f: InputField, v):
    """'low' | 'high' | 'normal' | None (relative to adult reference range)."""
    if v is None or f.kind != "num" or not f.normal:
        return None
    lo, hi = f.normal
    if v < lo:
        return "low"
    if v > hi:
        return "high"
    return "normal"


def schema_json():
    """Serialisable schema for the front-end (renders forms dynamically)."""
    out = {}
    for d, spec in DISEASES.items():
        out[d] = {k: v for k, v in spec.items() if k != "fields"}
        out[d]["fields"] = [{
            "key": f.key, "label": f.label, "unit": f.unit, "kind": f.kind,
            "options": [{"value": o[0], "label": o[1]} for o in f.options],
            "min": f.min, "max": f.max, "step": f.step, "normal": f.normal,
            "help": f.help, "in_reports": f.in_reports,
        } for f in spec["fields"]]
    return out
