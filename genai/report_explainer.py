"""
Generative explanation of a medical report + DocFlex predictions.

Pipeline:  patient data block  +  RAG context (queries built from the
abnormal values and assessed diseases)  →  MedGemma (Ollama)  → streamed
Markdown with inline citations.  If Ollama is unavailable, a deterministic
template explanation is produced from the same data and retrieved sources.
"""
import logging

from core.feature_schema import DISEASES
from extraction.lab_catalog import MEASURE_INFO
from genai import llm
from genai.prompts import SYSTEM_ASSISTANT, REPORT_EXPLAIN_INSTRUCTIONS
from genai.safety import DISCLAIMER
from rag.retriever import format_context

log = logging.getLogger(__name__)

SPECIALIST = {"diabetes": "an endocrinologist / diabetologist", "heart": "a cardiologist",
              "kidney": "a nephrologist", "liver": "a gastroenterologist / hepatologist"}

MEANING = {  # short plain-language meanings for the offline fallback: (high, low)
    "glucose_fasting": ("can indicate prediabetes (100–125) or diabetes (126+, if confirmed on repeat)", "can cause shakiness or confusion (hypoglycaemia)"),
    "glucose_pp": ("suggests the body is not clearing sugar well after meals", "is unusually low"),
    "glucose_random": ("high random sugar, especially 200+ with symptoms, suggests diabetes", "can indicate hypoglycaemia"),
    "hba1c": ("reflects high average sugar over 2–3 months (5.7–6.4 % prediabetes, 6.5 %+ diabetes range)", "is low"),
    "total_cholesterol": ("raises the risk of artery disease", "is low"),
    "ldl": ("('bad' cholesterol) builds up in arteries and raises heart risk", "is low"),
    "hdl": ("is protective", "('good' cholesterol) is low, which raises heart risk"),
    "triglycerides": ("raise heart risk and are linked to diabetes and fatty liver", "are low"),
    "blood_urea": ("can reflect reduced kidney filtering, dehydration or high protein intake", "is usually not significant"),
    "bun": ("can reflect reduced kidney filtering or dehydration", "is usually not significant"),
    "serum_creatinine": ("suggests the kidneys are filtering less than normal", "may reflect low muscle mass"),
    "sodium": ("can reflect dehydration", "(hyponatraemia) can cause weakness or confusion"),
    "potassium": ("can disturb heart rhythm — needs prompt medical review if markedly high", "can cause weakness and rhythm problems"),
    "hemoglobin": ("can be seen with dehydration or smoking", "means anaemia, which can come from iron deficiency, blood loss or kidney disease"),
    "wbc_count": ("often reflects infection or inflammation", "can follow viral infections or some medicines"),
    "rbc_count": ("can reflect dehydration", "is consistent with anaemia"),
    "total_bilirubin": ("can cause jaundice and points to liver, bile-duct or red-cell problems", "is not usually significant"),
    "direct_bilirubin": ("points to liver-cell injury or blocked bile flow", "is not significant"),
    "sgpt_alt": ("indicates liver-cell irritation or injury (e.g. fatty liver, hepatitis, medicines)", "is not significant"),
    "sgot_ast": ("indicates liver (or muscle) cell injury", "is not significant"),
    "alkaline_phosphatase": ("can indicate a bile-flow problem or bone activity", "is rarely significant"),
    "albumin": ("is usually from dehydration", "can reflect chronic liver disease, malnutrition or protein loss in urine"),
    "total_protein": ("can reflect dehydration or high globulins", "can reflect liver disease or malnutrition"),
    "ag_ratio": ("is rarely significant", "below 1 can be seen in chronic liver disease or inflammation"),
    "urine_sg": ("means concentrated urine (often low fluid intake)", "means dilute urine; a fixed ~1.010 can suggest reduced kidney concentrating ability"),
    "uric_acid": ("is linked to gout and kidney stones", "is rarely significant"),
    "bmi": ("indicates overweight/obesity (for Asian Indians ≥23 is overweight)", "indicates underweight"),
}
URINE_TEXT = {
    "urine_albumin": "Protein/albumin in urine is a sign the kidney filters may be leaking and should be confirmed with a urine albumin-to-creatinine test.",
    "urine_sugar": "Sugar in urine usually means blood glucose is high.",
    "urine_rbc": "Red blood cells in urine (3+/hpf) can come from kidney disease, stones or infection and need follow-up.",
}


def abnormal_findings(measurements):
    out = []
    for k, m in measurements.items():
        v = m.get("value")
        if k in URINE_TEXT:
            if (k == "urine_rbc" and str(v) == "0") or (k != "urine_rbc" and isinstance(v, (int, float)) and v > 0):
                out.append((k, m, "abnormal"))
        elif m.get("flag") in ("high", "low"):
            out.append((k, m, m["flag"]))
    return out


def _fmt_measure(k, m):
    v = m.get("value")
    if k == "urine_rbc":
        v = "abnormal" if str(v) == "0" else "normal"
    elif k in ("urine_albumin", "urine_sugar"):
        v = {0: "nil", 0.5: "trace"}.get(v, "+" * int(v) if isinstance(v, (int, float)) else v)
    elif isinstance(v, float):
        v = f"{v:g}"
    unit = m.get("unit") or ""
    flag = m.get("flag")
    rng = m.get("normal")
    extra = f" [{flag.upper()}; normal {rng[0]:g}–{rng[1]:g}]" if flag in ("high", "low") and rng else ""
    return f"- {m.get('label', k)}: {v} {unit}{extra}".rstrip()


def patient_block(measurements, predictions):
    lines = []
    age, sex = measurements.get("age", {}).get("value"), measurements.get("sex", {}).get("value")
    if age or sex:
        lines.append(f"PATIENT: {('Age ' + format(age, 'g')) if age else ''} {sex or ''}".strip())
    if measurements:
        lines.append("LAB AND CLINICAL VALUES:")
        for k, m in measurements.items():
            if k in ("age", "sex"):
                continue
            lines.append(_fmt_measure(k, m))
    if predictions:
        lines.append("\nDOCFLEX RISK PREDICTIONS (machine-learning screening estimates):")
        for p in predictions:
            lines.append(f"* {p['title']}: {p['probability'] * 100:.0f}% ({p['risk_level']}) — {p['model']} model")
            sh = p.get("shap", {}).get("contributions") or []
            tops = [c for c in sh if not c["imputed"]][:4]
            if tops:
                fac = "; ".join(f"{c['label']} = {c['display_value']} {c['unit']} {'raised' if c['shap'] > 0 else 'lowered'} risk"
                                .replace("  ", " ") for c in tops)
                lines.append(f"  Top SHAP factors: {fac}")
            if p.get("imputed"):
                labels = [c["label"] for c in sh if c["imputed"]] or p["imputed"]
                lines.append(f"  Estimated (not in report): {', '.join(labels)} — uncertainty ±{p.get('uncertainty', 0) * 50:.0f} points")
    return "\n".join(lines)


def retrieval_plan(measurements, predictions):
    queries, diseases = [], []
    for k, m, flag in abnormal_findings(measurements)[:6]:
        queries.append(f"{flag} {m.get('label', k)} meaning causes")
    for p in predictions:
        diseases.append(p["disease"])
        queries.append(f"{p['title']} risk factors next steps")
    if predictions:
        queries.append("what SHAP values and risk percentage mean")
    if not queries:
        queries.append("how to read a lab report reference range")
    return queries, diseases


def gather_context(retriever, measurements, predictions, max_chunks=8):
    queries, diseases = retrieval_plan(measurements, predictions)
    seen, chunks = set(), []
    per_q = max(2, max_chunks // max(1, len(queries)) + 1)
    for q in queries:
        for c in retriever.retrieve(q, diseases, k=per_q):
            if c["id"] not in seen:
                seen.add(c["id"])
                chunks.append(c)
    return chunks[:max_chunks]


def explain_stream(retriever, measurements, predictions):
    """Yields dict events: sources → token* → done (or error)."""
    chunks = gather_context(retriever, measurements, predictions)
    context, sources = format_context(chunks)
    yield {"type": "sources", "sources": sources}
    data = patient_block(measurements, predictions)

    if not llm.available():
        yield {"type": "notice", "message": "Ollama is not running — showing a template explanation. "
                                            "Start Ollama for an AI-written explanation."}
        yield {"type": "token", "text": fallback_explanation(measurements, predictions, sources)}
        yield {"type": "done", "model": "template"}
        return

    prompt = f"PATIENT DATA\n{data}\n\nCONTEXT\n{context}\n\nTASK\n{REPORT_EXPLAIN_INSTRUCTIONS}"
    try:
        for piece in llm.stream(SYSTEM_ASSISTANT, [{"role": "user", "content": prompt}]):
            yield {"type": "token", "text": piece}
        yield {"type": "done", "model": llm.resolve_model(*_chat_models())}
    except Exception as e:
        log.exception("LLM explanation failed")
        yield {"type": "notice", "message": f"AI model error ({e}); showing a template explanation instead."}
        yield {"type": "token", "text": fallback_explanation(measurements, predictions, sources)}
        yield {"type": "done", "model": "template"}


def _chat_models():
    from config import config
    return config.CHAT_MODEL, config.CHAT_MODEL_FALLBACKS


def fallback_explanation(measurements, predictions, sources):
    """Deterministic, rule-based explanation (no LLM)."""
    ab = abnormal_findings(measurements)
    cite = {}
    for s in sources:
        cite.setdefault(s["file"], s["n"])

    def ref(disease):
        files = {"diabetes": "diabetes.md", "heart": "heart_disease.md", "kidney": "chronic_kidney_disease.md",
                 "liver": "liver_disease.md", "lab": "lab_tests_reference.md", "ai": "understanding_ai_results.md"}
        n = cite.get(files.get(disease, ""))
        return f" [{n}]" if n else ""

    out = ["## Summary"]
    at_risk = [p for p in predictions if p["risk"]]
    n_ab = len(ab)
    s = f"Your report has **{n_ab} value{'s' if n_ab != 1 else ''} outside the usual range**"
    s += (". DocFlex's screening models flagged possible risk for: " + ", ".join(p["title"] for p in at_risk) + "."
          if at_risk else "." if not predictions else ", and none of the assessed models flagged high risk.")
    out.append(s + " These are screening results to discuss with a doctor, not a diagnosis.")

    out.append("\n## Key findings")
    if not ab:
        out.append("- All recognised values are within the usual reference ranges.")
    for k, m, flag in ab:
        if k in URINE_TEXT:
            out.append(f"{_fmt_measure(k, m)} — {URINE_TEXT[k]}{ref('kidney')}")
            continue
        hi, lo = MEANING.get(k, ("is above the usual range", "is below the usual range"))
        out.append(f"{_fmt_measure(k, m)} — this {hi if flag == 'high' else lo}.{ref('lab')}")

    if predictions:
        out.append("\n## What the risk results mean")
        for p in predictions:
            sh = [c for c in (p.get("shap", {}).get("contributions") or []) if not c["imputed"]][:3]
            fac = ", ".join(f"{c['label']} ({c['display_value']} {c['unit']}".rstrip() + f", {'↑' if c['shap'] > 0 else '↓'})"
                            for c in sh)
            line = f"- **{p['title']}: {p['probability'] * 100:.0f}% ({p['risk_level']})**."
            if fac:
                line += f" Biggest influences on the model: {fac}."
            if p.get("imputed"):
                line += (f" {len(p['imputed'])} input(s) were not in the report and were estimated, so treat "
                         f"this result with extra caution.")
            out.append(line + ref(p["disease"]))
        out.append(f"- The percentages come from models trained on published datasets; SHAP shows what pushed each "
                   f"estimate up (↑) or down (↓).{ref('ai')}")

    out.append("\n## Suggested next steps")
    specs = [SPECIALIST[p["disease"]] for p in at_risk]
    if specs:
        out.append(f"- Book a consultation with {', '.join(dict.fromkeys(specs))} (or a general physician first) "
                   f"and take this report with you.")
    else:
        out.append("- Share this report with your doctor at your next visit, especially any flagged values.")
    out.append("- Ask whether repeat or confirmatory tests are needed for the flagged values.")
    out.append("- Keep up healthy habits: regular activity (150 min/week), balanced diet with less salt and sugar, "
               "no tobacco, limited alcohol.")
    if any(k == "potassium" and m.get("value", 0) >= 6 for k, m, _ in ab):
        out.append("- **Potassium is markedly high — contact a doctor today.**")

    out.append("\n## Questions to ask your doctor")
    qs = ["Which of these results need treatment and which just need monitoring?",
          "Should any test be repeated, and when?"]
    if at_risk:
        qs.append(f"Do I need further tests to confirm or rule out {at_risk[0]['title'].lower()}?")
    qs.append("Are any of my current medicines affecting these results?")
    out += [f"- {q}" for q in qs]
    out.append(f"\n{DISCLAIMER}")
    return "\n".join(out)
