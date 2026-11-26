"""
LLM-based structured extraction (Ollama structured outputs / JSON schema).

Used to fill gaps left by the rule-based extractor — unusual layouts,
narrative clinical notes ("known hypertensive, complains of exertional
chest pain"), discharge summaries, etc.

Hallucination guard: every numeric value returned by the LLM is checked
against the source text ("grounded") and against plausibility limits.
Ungrounded values are kept but flagged so the user must confirm them.
"""
import json
import logging
import re

from extraction.lab_catalog import MEASURE_INFO
from genai import llm

log = logging.getLogger(__name__)

MAX_CHARS = 9000

# canonical keys the LLM is asked for (+ a few clinical-history items regex can't find)
NUMERIC_KEYS = [
    "glucose_fasting", "glucose_pp", "glucose_random", "hba1c", "insulin", "bmi", "height_cm", "weight_kg",
    "total_cholesterol", "hdl", "ldl", "triglycerides", "max_hr", "oldpeak",
    "blood_urea", "bun", "serum_creatinine", "egfr", "sodium", "potassium", "hemoglobin", "wbc_count", "rbc_count",
    "total_bilirubin", "direct_bilirubin", "alkaline_phosphatase", "sgpt_alt", "sgot_ast", "total_protein",
    "albumin", "globulin", "ag_ratio", "urine_sg", "urine_albumin", "urine_sugar",
]
EXTRA = {
    "age": ("number", "patient age in years"),
    "sex": ("string", "'Male' or 'Female'"),
    "systolic_bp": ("number", "systolic blood pressure mm Hg"),
    "diastolic_bp": ("number", "diastolic blood pressure mm Hg"),
    "pregnancies": ("number", "number of pregnancies, if stated"),
    "chest_pain": ("string", "chest pain type: 'TA' typical angina, 'ATA' atypical angina, 'NAP' non-anginal pain, 'ASY' asymptomatic/no chest pain — only if described"),
    "resting_ecg": ("string", "resting ECG: 'Normal', 'ST' (ST-T abnormality) or 'LVH'"),
    "st_slope": ("string", "peak-exercise ST slope: 'Up', 'Flat' or 'Down'"),
    "exercise_angina": ("string", "angina during exercise test: 'Y' or 'N'"),
    "hypertension": ("string", "'1' if patient is a known hypertensive / on BP medicines, '0' if explicitly not"),
    "urine_rbc": ("string", "urine microscopy red cells: '1' if normal (0-2/hpf, nil), '0' if abnormal (>=3/hpf)"),
}
EXTRA_LIMITS = {"age": (1, 120), "systolic_bp": (60, 260), "diastolic_bp": (30, 160), "pregnancies": (0, 20)}
ENUMS = {
    "sex": ["Male", "Female"], "chest_pain": ["TA", "ATA", "NAP", "ASY"], "resting_ecg": ["Normal", "ST", "LVH"],
    "st_slope": ["Up", "Flat", "Down"], "exercise_angina": ["Y", "N"], "hypertension": ["0", "1"],
    "urine_rbc": ["0", "1"],
}


def _schema():
    props = {}
    for k in NUMERIC_KEYS:
        props[k] = {"type": ["number", "null"]}
    for k, (t, _) in EXTRA.items():
        props[k] = {"type": [t, "null"]}
        if k in ENUMS:
            props[k]["enum"] = ENUMS[k] + [None]
    return {"type": "object", "properties": props, "required": list(props)}


def _field_guide():
    lines = []
    for k in NUMERIC_KEYS:
        m = MEASURE_INFO[k]
        hint = m.llm_hint or f"{m.label} in {m.unit}".strip()
        lines.append(f"- {k}: {hint}")
    for k, (_, hint) in EXTRA.items():
        lines.append(f"- {k}: {hint}")
    return "\n".join(lines)


SYSTEM = (
    "You are a meticulous medical data-extraction engine. You read laboratory reports, "
    "clinical notes and test results and return ONLY a JSON object. "
    "Rules: (1) Copy values exactly as reported; convert to the unit requested only when the report uses a different unit. "
    "(2) If a value is not explicitly present, return null — never guess, never use reference ranges as results. "
    "(3) Use the patient's result column, not the reference/normal range column. "
    "(4) Urine dipstick: Nil/Negative=0, Trace=0.5, +=1, ++=2, +++=3, ++++=4."
)


def _grounded(value, text):
    """Does the number (or a common unit-conversion of it) appear in the source text?"""
    if not isinstance(value, (int, float)):
        return True
    nums = {float(x.replace(",", "")) for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}
    cands = {value, value / 1000, value * 1000, value / 18.016, value / 6.006, value / 2.801,
             value * 88.4, value * 17.1, value * 10, value / 38.67}
    return any(abs(c - n) <= max(0.011, abs(n) * 0.01) for c in cands for n in nums)


def extract_with_llm(text: str):
    """Returns {key: entry} like the rule extractor, method='llm'. Empty dict if LLM unavailable."""
    if not llm.available():
        return {}, "LLM extraction skipped (Ollama not running)."
    snippet = text[:MAX_CHARS]
    prompt = (f"Extract these fields from the medical document below.\n\nFIELDS:\n{_field_guide()}\n\n"
              f"DOCUMENT:\n\"\"\"\n{snippet}\n\"\"\"\n\nReturn the JSON object now.")
    try:
        raw = llm.chat(SYSTEM, [{"role": "user", "content": prompt}], purpose="extract",
                       temperature=0, json_schema=_schema())
        data = json.loads(raw)
    except Exception as e:
        log.warning("LLM extraction failed: %s", e)
        return {}, f"LLM extraction failed: {e}"

    out = {}
    for k, v in (data or {}).items():
        if v is None or v == "" or (k not in NUMERIC_KEYS and k not in EXTRA):
            continue
        if k in ENUMS:
            v = str(v)
            if v not in ENUMS[k]:
                continue
            out[k] = {"value": v, "label": k.replace("_", " ").title(), "unit": "", "source": "report",
                      "method": "llm", "grounded": True}
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        info = MEASURE_INFO.get(k)
        lo, hi = info.plausible if info else EXTRA_LIMITS.get(k, (None, None))
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            continue
        g = _grounded(v, snippet)
        out[k] = {"value": v, "label": info.label if info else k.replace("_", " ").title(),
                  "unit": info.unit if info else "", "source": "report", "method": "llm", "grounded": g,
                  "note": None if g else "AI-extracted value not found verbatim in the report — please verify."}
    return out, None
