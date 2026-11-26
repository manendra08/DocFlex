"""
End-to-end report processing:

    file bytes
      → document_loader (digital text / OCR)
      → rule_extractor  (regex + units + sections)
      → llm_extractor   (Ollama JSON, fills gaps, grounding check)
      → merge + validate
      → mapper          (canonical measurements → model inputs, readiness)
"""
import logging

from core.feature_schema import DISEASES
from extraction.document_loader import load_document
from extraction.lab_catalog import MEASURE_INFO
from extraction.mapper import build_model_inputs, readiness
from extraction.rule_extractor import (extract_measures, extract_demographics,
                                       extract_cardiac_findings)

log = logging.getLogger(__name__)


def _flag(key, value):
    info = MEASURE_INFO.get(key)
    if not info or not info.normal or not isinstance(value, (int, float)):
        return None
    lo, hi = info.normal
    return "low" if value < lo else "high" if value > hi else "normal"


def extract_from_text(text: str, use_llm=True):
    warnings = []
    measures = {}
    measures.update(extract_demographics(text))
    measures.update(extract_cardiac_findings(text))
    for k, v in extract_measures(text).items():
        measures.setdefault(k, v)
    rule_keys = set(measures)

    if use_llm:
        from genai.llm_extractor import extract_with_llm
        llm_vals, note = extract_with_llm(text)
        if note:
            warnings.append(note)
        for k, v in llm_vals.items():
            if k in measures:
                continue                          # rules win when both found a value
            if not v.get("grounded", True):
                warnings.append(f"AI suggested {v['label']} = {v['value']:g}, but it does not appear in the "
                                f"report text, so it was not used. Add it manually if correct.")
                continue
            measures[k] = v

    for k, v in measures.items():
        v["flag"] = _flag(k, v.get("value"))
        info = MEASURE_INFO.get(k)
        if info and info.normal:
            v["normal"] = list(info.normal)

    inputs, issues = build_model_inputs(measures)
    warnings.extend(issues)
    ready = {d: readiness(d, inputs[d]) for d in DISEASES}
    return {
        "measurements": measures,
        "model_inputs": inputs,
        "readiness": ready,
        "warnings": warnings,
        "stats": {"rules": len(rule_keys), "llm": len(set(measures) - rule_keys)},
    }


def process_report(data: bytes, filename: str, use_llm=True):
    doc = load_document(data, filename)
    result = extract_from_text(doc.text, use_llm=use_llm)
    result["document"] = doc.summary()
    result["document"]["warnings"] = doc.warnings
    result["text"] = doc.text
    if not result["measurements"]:
        result["warnings"].append("No recognisable lab values were found. Is this a medical lab report?")
    return result
