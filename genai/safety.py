"""Lightweight guardrails that run before/after the LLM."""
import re

EMERGENCY = re.compile(
    r"chest\s+(pain|tightness|pressure)|heart\s+attack|can'?t\s+breathe|cannot\s+breathe|short(ness)?\s+of\s+breath|"
    r"breathless|stroke|face\s+droop|slurred\s+speech|faint(ed|ing)?|unconscious|seizure|vomiting\s+blood|"
    r"black\s+(tarry\s+)?stool|suicid|kill\s+myself|end\s+my\s+life|self[\s-]?harm|severe\s+bleeding|"
    r"seene\s+(me|mein)\s+dard|saans\s+(nahi|lene)", re.I)

EMERGENCY_NOTE = (
    "⚠️ **If you are having these symptoms right now, please call 112 or 108 (India) or go to the nearest "
    "emergency department immediately.** If you are thinking about harming yourself, you can also call the "
    "Tele-MANAS helpline at 14416.\n\n")

DISCLAIMER = ("*DocFlex provides educational information and screening estimates only — it is not a medical "
              "diagnosis. Please consult a qualified doctor about your results.*")


def emergency_prefix(text: str) -> str:
    return EMERGENCY_NOTE if EMERGENCY.search(text or "") else ""
