"""
Maps canonical report measurements → the exact inputs of each disease model,
including clinically sensible derivations (BMI from height/weight, A/G ratio
from albumin & globulin, urea from BUN, fasting-sugar flag, …) and decides
which diseases have enough data to be predicted.
"""
from core.feature_schema import DISEASES, field_map, coerce_value

# Minimum evidence needed before we run a model on report data
READINESS = {
    "diabetes": {"any_of": [["glucose"]], "min_present": 3},
    "heart": {"any_of": [["age"], ["resting_bp", "cholesterol", "max_hr", "oldpeak", "resting_ecg"]], "min_present": 4},
    "kidney": {"any_of": [["sc", "bu"]], "min_present": 5},
    "liver": {"any_of": [["tot_bil", "direct_bil"], ["sgpt", "sgot", "alkphos"]], "min_present": 5},
}


def _v(m, k):
    e = m.get(k)
    return None if e is None else e.get("value")


def build_model_inputs(measures: dict):
    """
    measures: {canonical_key: {"value", "source", "method", ...}}
    returns:  {disease: {field_key: {"value", "origin", "note"}}}
    origin ∈ report | derived | llm
    """
    out = {d: {} for d in DISEASES}

    def put(d, key, value, origin_key=None, note=None, derived=False):
        if value is None or key in out[d]:
            return
        origin = "derived" if derived else (measures.get(origin_key, {}).get("method", "rules")
                                            if origin_key else "rules")
        out[d][key] = {"value": value, "origin": "llm" if origin == "llm" else ("derived" if derived else "report"),
                       "note": note or (measures.get(origin_key, {}).get("note") if origin_key else None)}

    age, sex = _v(measures, "age"), _v(measures, "sex")
    sbp, dbp = _v(measures, "systolic_bp"), _v(measures, "diastolic_bp")

    # ── diabetes ──
    if _v(measures, "glucose_pp") is not None:
        put("diabetes", "glucose", _v(measures, "glucose_pp"), "glucose_pp")
    elif _v(measures, "glucose_random") is not None:
        put("diabetes", "glucose", _v(measures, "glucose_random"), "glucose_random",
            note="Random glucose used (model was trained on 2-hour glucose).")
    elif _v(measures, "glucose_fasting") is not None:
        put("diabetes", "glucose", _v(measures, "glucose_fasting"), "glucose_fasting",
            note="Fasting glucose used as a proxy; the model was trained on 2-hour glucose, so risk may be under-estimated.")
    put("diabetes", "blood_pressure", dbp, "diastolic_bp")
    put("diabetes", "insulin", _v(measures, "insulin"), "insulin")
    bmi = _v(measures, "bmi")
    if bmi is not None:
        put("diabetes", "bmi", bmi, "bmi")
    elif _v(measures, "height_cm") and _v(measures, "weight_kg"):
        h = _v(measures, "height_cm") / 100
        put("diabetes", "bmi", round(_v(measures, "weight_kg") / (h * h), 1), derived=True,
            note="Calculated from height and weight.")
    put("diabetes", "age", age, "age")
    if _v(measures, "pregnancies") is not None:
        put("diabetes", "pregnancies", _v(measures, "pregnancies"), "pregnancies")
    elif sex == "Male":
        put("diabetes", "pregnancies", 0.0, derived=True, note="Set to 0 for male patient.")
    put("diabetes", "diabetes_pedigree", _v(measures, "diabetes_pedigree"), "diabetes_pedigree")

    # ── heart ──
    put("heart", "age", age, "age")
    if sex:
        put("heart", "sex", "M" if sex == "Male" else "F", "sex")
    put("heart", "chest_pain", _v(measures, "chest_pain"), "chest_pain")
    put("heart", "resting_bp", sbp, "systolic_bp")
    put("heart", "cholesterol", _v(measures, "total_cholesterol"), "total_cholesterol")
    fg = _v(measures, "glucose_fasting")
    if fg is not None:
        put("heart", "fasting_bs", "1" if fg > 120 else "0", derived=True,
            note=f"From fasting glucose {fg:g} mg/dL.")
    for k in ("resting_ecg", "max_hr", "exercise_angina", "oldpeak", "st_slope"):
        put("heart", k, _v(measures, k), k)

    # ── kidney ──
    put("kidney", "bp", dbp, "diastolic_bp")
    put("kidney", "sg", _v(measures, "urine_sg"), "urine_sg")
    put("kidney", "al", _v(measures, "urine_albumin"), "urine_albumin")
    put("kidney", "su", _v(measures, "urine_sugar"), "urine_sugar")
    put("kidney", "rbc", _v(measures, "urine_rbc"), "urine_rbc")
    if _v(measures, "blood_urea") is not None:
        put("kidney", "bu", _v(measures, "blood_urea"), "blood_urea")
    elif _v(measures, "bun") is not None:
        put("kidney", "bu", round(_v(measures, "bun") * 2.14, 1), derived=True, note="Blood urea = BUN × 2.14.")
    put("kidney", "sc", _v(measures, "serum_creatinine"), "serum_creatinine")
    put("kidney", "sod", _v(measures, "sodium"), "sodium")
    put("kidney", "pot", _v(measures, "potassium"), "potassium")
    put("kidney", "hemo", _v(measures, "hemoglobin"), "hemoglobin")
    put("kidney", "wbcc", _v(measures, "wbc_count"), "wbc_count")
    put("kidney", "rbcc", _v(measures, "rbc_count"), "rbc_count")
    if _v(measures, "hypertension") is not None:
        put("kidney", "htn", str(_v(measures, "hypertension")), "hypertension")
    elif sbp is not None and dbp is not None:
        htn = "1" if (sbp >= 140 or dbp >= 90) else "0"
        put("kidney", "htn", htn, derived=True,
            note=f"From BP {sbp:g}/{dbp:g} mm Hg (single reading — confirm with your doctor).")

    # ── liver ──
    put("liver", "age", age, "age")
    put("liver", "gender", sex, "sex")
    put("liver", "tot_bil", _v(measures, "total_bilirubin"), "total_bilirubin")
    if _v(measures, "direct_bilirubin") is not None:
        put("liver", "direct_bil", _v(measures, "direct_bilirubin"), "direct_bilirubin")
    elif _v(measures, "total_bilirubin") is not None and _v(measures, "indirect_bilirubin") is not None:
        put("liver", "direct_bil", round(_v(measures, "total_bilirubin") - _v(measures, "indirect_bilirubin"), 2),
            derived=True, note="Total − indirect bilirubin.")
    put("liver", "alkphos", _v(measures, "alkaline_phosphatase"), "alkaline_phosphatase")
    put("liver", "sgpt", _v(measures, "sgpt_alt"), "sgpt_alt")
    put("liver", "sgot", _v(measures, "sgot_ast"), "sgot_ast")
    tp, alb, glob = _v(measures, "total_protein"), _v(measures, "albumin"), _v(measures, "globulin")
    if tp is not None:
        put("liver", "tot_proteins", tp, "total_protein")
    elif alb is not None and glob is not None:
        put("liver", "tot_proteins", round(alb + glob, 2), derived=True, note="Albumin + globulin.")
    put("liver", "albumin", alb, "albumin")
    if _v(measures, "ag_ratio") is not None:
        put("liver", "ag_ratio", _v(measures, "ag_ratio"), "ag_ratio")
    elif alb is not None and glob:
        put("liver", "ag_ratio", round(alb / glob, 2), derived=True, note="Albumin ÷ globulin.")
    elif alb is not None and tp is not None and tp > alb:
        put("liver", "ag_ratio", round(alb / (tp - alb), 2), derived=True, note="Albumin ÷ (total protein − albumin).")

    # final validation against model limits
    issues = []
    for d, vals in out.items():
        fm = field_map(d)
        for k in list(vals):
            try:
                vals[k]["value"] = coerce_value(fm[k], vals[k]["value"])
            except ValueError as e:
                issues.append(f"{DISEASES[d]['title']}: {e} — ignored.")
                del vals[k]
    return out, issues


def readiness(disease, inputs: dict):
    fields = DISEASES[disease]["fields"]
    present = [f.key for f in fields if f.key in inputs]
    rule = READINESS[disease]
    groups_ok = all(any(k in inputs for k in grp) for grp in rule["any_of"])
    enough = len(present) >= rule["min_present"]
    if len(present) == len(fields):
        status = "complete"
    elif groups_ok and enough:
        status = "partial"
    else:
        status = "insufficient"
    return {
        "status": status,
        "present": present,
        "missing": [f.key for f in fields if f.key not in inputs],
        "coverage": round(len(present) / len(fields) * 100),
    }
