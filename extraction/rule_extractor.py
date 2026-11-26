"""
Deterministic (regex) extraction of lab values from row-preserving report text.

Why rules first?  They are fast, explainable, never hallucinate, and work
offline. The LLM extractor (genai/llm_extractor.py) only fills the gaps.
"""
import re

from extraction.lab_catalog import (MEASURES, URINE_HEADER, BLOOD_HEADER,
                                    grade_from_text, urine_rbc_status)

NUM = re.compile(r"(?<![\w.])([<>≤≥]?)\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d])")
RANGE = re.compile(r"^\s*\d+(?:\.\d+)?\s*(?:-|–|to)\s*\d+(?:\.\d+)?")
# things in the label area that contain digits but are NOT results
NOISE = re.compile(
    r"\((?=[^)]*[a-zA-Z])[^)]*\)"                     # parenthetical text, e.g. "(2 hrs after meal)", "(GOD-POD)"
    r"|\b\d+\s*(?:st|nd|rd|th)?\s*(?:hrs?|hours?|h)\b"  # time expressions
    r"|(?:x|×)?\s*10\s*(?:\^|\*\*|\*)?\s*[369](?!\d)|10[³⁶⁹]"  # ×10^3 multipliers
    r"|\b(?:mm3|cumm|cmm)\b", re.I)


def _section_of(line, current):
    if re.search(r"\d", line):        # headers rarely contain numbers
        return current
    if URINE_HEADER.search(line):
        return "urine"
    if BLOOD_HEADER.search(line):
        return "blood"
    return current


def _allowed(measure, section):
    if measure.section == "any":
        return True
    if section == "urine":
        return measure.section == "urine"
    return measure.section == "blood"


def _find_matches(line, section):
    """All alias matches on a line, overlap-resolved (longest wins, then catalogue order)."""
    cands = []
    for m in MEASURES:
        if not _allowed(m, section):
            continue
        for mt in m.regex.finditer(line):
            if mt.end() > mt.start():
                cands.append((mt.start(), mt.end(), m))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[2].order))
    chosen = []
    for s, e, m in cands:
        if all(e <= cs or s >= ce for cs, ce, _ in chosen):
            chosen.append((s, e, m))
    chosen.sort(key=lambda c: c[0])
    return chosen


def _parse_number(region):
    """First result-like number in the region (skips reference ranges & noise)."""
    clean = NOISE.sub(" ", region)
    pos = 0
    while True:
        mt = NUM.search(clean, pos)
        if not mt:
            return None, None
        # a leading "70 - 100" is a reference interval, not a result → skip it
        if RANGE.match(clean[mt.start():]):
            rng = RANGE.match(clean[mt.start():])
            pos = mt.start() + rng.end()
            continue
        raw = mt.group(2)
        if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
            raw = raw.replace(",", "")
        try:
            return float(raw), clean[mt.end(): mt.end() + 25]
        except ValueError:
            pos = mt.end()


def extract_measures(text: str):
    """
    Returns {key: {value, unit, label, source, line, note}} — first plausible
    occurrence of each measurement wins.
    """
    found = {}
    lines = [l.strip() for l in text.splitlines()]
    section = None
    for i, line in enumerate(lines):
        if not line or line.startswith("--- Page"):
            continue
        section = _section_of(line, section)
        line_section = "urine" if re.search(r"\burine\b", line, re.I) else section
        matches = _find_matches(line, line_section)
        for j, (s, e, m) in enumerate(matches):
            if m.kind == "ignore" or m.key in found:
                continue
            end = matches[j + 1][0] if j + 1 < len(matches) else len(line)
            region = line[e:end]
            # value may be on the next line in some layouts
            if not re.search(r"\d|nil|neg|abs|trace|present|\+|occasional|plenty|numerous|normal", region, re.I) \
                    and i + 1 < len(lines) and len(matches) == 1:
                region = lines[i + 1]
            entry = _value_for(m, region, line)
            if entry:
                found[m.key] = entry
    return found


def _value_for(m, region, line):
    base = {"label": m.label, "unit": m.unit, "source": "report", "method": "rules", "line": line[:160]}
    if m.kind == "grade":
        g = grade_from_text(region)
        if g is None:
            return None
        return {**base, "value": g, "raw": region.strip()[:40]}
    if m.kind == "urine_rbc":
        st = urine_rbc_status(region)
        if st is None:
            return None
        return {**base, "value": st, "raw": region.strip()[:40],
                "display": "Normal" if st == "1" else "Abnormal"}
    v, unit_text = _parse_number(region)
    if v is None:
        return None
    note = None
    if m.convert:
        v, note = m.convert(v, region)
    lo, hi = m.plausible
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        return None                     # implausible → probably not the result
    return {**base, "value": v, "note": note}


# ───────────────────────── demographics & vitals ─────────────────────────
AGE_SEX = re.compile(r"\bage\s*(?:/|&|and)\s*(?:sex|gender)\s*[:\-]?\s*(\d{1,3})\s*(?:y(?:ea)?r?s?\.?|y)?\s*(?:\d+\s*m(?:onths?)?\s*)?[/,\s]\s*(male|female|m|f)\b", re.I)
SEX_AGE = re.compile(r"\b(?:sex|gender)\s*(?:/|&)\s*age\s*[:\-]?\s*(male|female|m|f)\s*[/,\s]\s*(\d{1,3})", re.I)
AGE = re.compile(r"\bage\b\s*(?:\(?\s*(?:yrs?|years)\s*\)?)?\s*[:\-]?\s*(\d{1,3})\s*(?:y(?:ea)?r?s?\b|y\b)?", re.I)
AGE_INLINE = re.compile(r"\b(\d{1,3})\s*(?:y(?:ea)?rs?|y)\s*(?:/|,|\s)\s*(male|female|m|f)\b", re.I)
SEX = re.compile(r"\b(?:sex|gender)\b\s*[:\-]?\s*(male|female|m|f)\b", re.I)
BP = re.compile(r"(?:\bb\.?\s?p\.?\b|blood\s+pressure)[^\d\n]{0,25}(\d{2,3})\s*/\s*(\d{2,3})", re.I)
SYS = re.compile(r"\bsystolic(?:\s+b\.?p\.?)?\b[^\d\n]{0,15}(\d{2,3})", re.I)
DIA = re.compile(r"\bdiastolic(?:\s+b\.?p\.?)?\b[^\d\n]{0,15}(\d{2,3})", re.I)


def _sex(s):
    return "Male" if s.lower().startswith("m") else "Female"


def extract_demographics(text: str):
    out = {}

    def put(k, v, label, unit="", line=""):
        if k not in out:
            out[k] = {"value": v, "label": label, "unit": unit, "source": "report", "method": "rules", "line": line[:160]}

    for line in text.splitlines():
        for rx, order in ((AGE_SEX, "as"), (SEX_AGE, "sa"), (AGE_INLINE, "as")):
            mt = rx.search(line)
            if mt:
                a, s = (mt.group(1), mt.group(2)) if order == "as" else (mt.group(2), mt.group(1))
                if 0 < int(a) < 120:
                    put("age", float(a), "Age", "years", line)
                put("sex", _sex(s), "Sex", "", line)
        if "age" not in out:
            mt = AGE.search(line)
            if mt and 0 < int(mt.group(1)) < 120:
                put("age", float(mt.group(1)), "Age", "years", line)
        if "sex" not in out:
            mt = SEX.search(line)
            if mt:
                put("sex", _sex(mt.group(1)), "Sex", "", line)
        mt = BP.search(line)
        if mt:
            s, d = int(mt.group(1)), int(mt.group(2))
            if 60 <= s <= 260 and 30 <= d <= 160 and s > d:
                put("systolic_bp", float(s), "Systolic BP", "mm Hg", line)
                put("diastolic_bp", float(d), "Diastolic BP", "mm Hg", line)
        mt = SYS.search(line)
        if mt and 60 <= int(mt.group(1)) <= 260:
            put("systolic_bp", float(mt.group(1)), "Systolic BP", "mm Hg", line)
        mt = DIA.search(line)
        if mt and 30 <= int(mt.group(1)) <= 160:
            put("diastolic_bp", float(mt.group(1)), "Diastolic BP", "mm Hg", line)
    return out


# ───────────────────────── ECG / stress-test findings ─────────────────────────
def extract_cardiac_findings(text: str):
    out = {}
    t = text.lower()

    def put(k, v, label, line):
        out.setdefault(k, {"value": v, "label": label, "unit": "", "source": "report", "method": "rules",
                           "line": line[:160]})

    has_ecg = re.search(r"\b(ecg|ekg|electrocardiogram)\b", t)
    if has_ecg:
        if re.search(r"left\s+ventricular\s+hypertrophy|\blvh\b", t):
            put("resting_ecg", "LVH", "Resting ECG", "LVH mentioned in report")
        elif re.search(r"st[\s\-]*t\s+(?:wave\s+)?(?:changes|abnormalit)|t[\s\-]wave\s+inversion|st\s+(?:segment\s+)?(?:elevation|depression)", t):
            put("resting_ecg", "ST", "Resting ECG", "ST-T abnormality mentioned in report")
        elif re.search(r"normal\s+(?:sinus\s+rhythm|ecg)|ecg[^.\n]{0,40}(?:within\s+normal\s+limits|normal)", t):
            put("resting_ecg", "Normal", "Resting ECG", "Normal ECG mentioned in report")
    m = re.search(r"\b(up|down)[\s\-]?sloping\b|\b(horizontal|flat)\s+st\b|st\s+slope\s*[:\-]?\s*(up|flat|down)", t)
    if m:
        word = next(g for g in m.groups() if g)
        put("st_slope", {"up": "Up", "down": "Down", "horizontal": "Flat", "flat": "Flat"}[word], "ST slope", m.group(0))
    m = re.search(r"(?:exercise[\s\-]induced\s+)?angina\s*(?:during\s+exercise)?\s*[:\-]\s*(yes|no|present|absent)", t)
    if m:
        put("exercise_angina", "Y" if m.group(1) in ("yes", "present") else "N", "Exercise angina", m.group(0))
    m = re.search(r"\b(?:known\s+case\s+of|k/?c/?o|history\s+of|h/o)\s+[^.\n]{0,40}\b(hypertension|htn)\b", t) or \
        re.search(r"\bhypertension\s*[:\-]\s*(yes|present)\b", t)
    if m:
        put("hypertension", "1", "Hypertension (history)", m.group(0))
    return out
