"""
Catalogue of lab measurements DocFlex understands, with:
  * regex aliases as they appear on Indian / international lab reports,
  * the report section they belong to (blood vs urine),
  * canonical unit + unit conversions,
  * plausibility limits (values outside are rejected as OCR/parse errors),
  * adult reference ranges (for High/Low flags and explanations).

Canonical measurements are later mapped onto the four models' inputs in
`extraction/mapper.py`.
"""
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

GLUCOSE_MMOL = 18.016


@dataclass
class Measure:
    key: str
    label: str
    unit: str
    pattern: str
    section: str = "blood"         # "blood" | "urine" | "any"
    kind: str = "num"              # "num" | "grade" (urine dipstick 0-5) | "urine_rbc" | "ignore"
    plausible: tuple = (None, None)
    normal: Optional[tuple] = None
    convert: Optional[Callable] = None   # (value, unit_text) -> (value, note|None)
    llm_hint: str = ""
    regex: re.Pattern = field(init=False, repr=False)

    def __post_init__(self):
        self.regex = re.compile(self.pattern, re.I)


# ───────────────────────── unit converters ─────────────────────────
def _has(u, *needles):
    u = u.lower().replace("μ", "u").replace("µ", "u")
    return any(n in u for n in needles)


def conv_glucose(v, u):
    if _has(u, "mmol"):
        return round(v * GLUCOSE_MMOL, 1), "converted from mmol/L"
    if not _has(u, "mg") and v < 30:
        return round(v * GLUCOSE_MMOL, 1), "assumed mmol/L (value < 30)"
    return v, None


def conv_lipid(factor):
    def f(v, u):
        if _has(u, "mmol") or (not _has(u, "mg") and v < 20):
            return round(v * factor, 1), "converted from mmol/L"
        return v, None
    return f


def conv_hba1c(v, u):
    if _has(u, "mmol/mol") or v > 20:
        return round(v / 10.929 + 2.15, 1), "converted from mmol/mol (IFCC)"
    return v, None


def conv_urea(v, u):
    if _has(u, "mmol"):
        return round(v * 6.006, 1), "converted from mmol/L"
    return v, None


def conv_bun(v, u):
    if _has(u, "mmol"):
        return round(v * 2.801, 1), "converted from mmol/L"
    return v, None


def conv_creatinine(v, u):
    if _has(u, "umol", "µmol", "micromol") or (not _has(u, "mg") and v > 25):
        return round(v / 88.4, 2), "converted from µmol/L"
    return v, None


def conv_bilirubin(v, u):
    if _has(u, "umol", "µmol", "micromol"):
        return round(v / 17.1, 2), "converted from µmol/L"
    return v, None


def conv_g_per_l(limit):
    def f(v, u):
        lu = u.lower()
        if re.search(r"\bg\s*/\s*l\b", lu) or (not _has(u, "dl") and v > limit):
            return round(v / 10, 2), "converted from g/L"
        return v, None
    return f


def conv_wbc(v, u):
    if _has(u, "10^3", "10*3", "10³", "10^9", "10*9", "10⁹", "thou", "k/", "x10", "×10") or v < 200:
        return round(v * 1000), "converted from ×10³/µL"
    return v, None


def conv_rbc(v, u):
    if v > 1000:                       # given as cells/µL
        return round(v / 1e6, 2), "converted from cells/µL"
    return v, None


def conv_insulin(v, u):
    if _has(u, "pmol"):
        return round(v / 6.0, 1), "converted from pmol/L"
    return v, None


def conv_height(v, u):
    if v < 3:                          # metres
        return round(v * 100, 1), "converted from m"
    if _has(u, "in") and v < 100:
        return round(v * 2.54, 1), "converted from inches"
    return v, None


def conv_weight(v, u):
    if _has(u, "lb"):
        return round(v * 0.4536, 1), "converted from lb"
    return v, None


# ───────────────────────── catalogue ─────────────────────────
SEP = r"[\s,\-:(]*"
MEASURES = [
    # ── glucose / diabetes ──
    Measure("glucose_fasting", "Fasting Glucose", "mg/dL",
            r"\bfasting\s+(?:blood\s+|plasma\s+)?(?:sugar|glucose)\b|\b(?:blood\s+|plasma\s+)?(?:sugar|glucose)" + SEP +
            r"fasting\b|\bf\.?b\.?s\b|\bfpg\b|\bglucose\s*\(?\s*f\s*\)?(?=\s)", plausible=(20, 700),
            normal=(70, 99), convert=conv_glucose, llm_hint="fasting blood/plasma glucose in mg/dL"),
    Measure("glucose_pp", "Post-prandial / 2-h Glucose", "mg/dL",
            r"\bpost[\s\-]?prandial(?:\s+(?:blood|plasma))?(?:\s+(?:sugar|glucose))?|\bp\.?p\.?\s*b\.?s\b|\bppbs\b|"
            r"\b(?:blood\s+|plasma\s+)?(?:sugar|glucose)" + SEP + r"(?:pp|post[\s\-]?prandial|2\s*-?\s*h(?:ou)?rs?)\b|"
            r"\b2\s*-?\s*h(?:ou)?r?s?\.?\s+(?:post[\s\-]?(?:prandial|meal|glucose)|pp|plasma\s+glucose|glucose)|\bogtt(?:\s*\(?2\s*h(?:ou)?rs?\)?)?",
            plausible=(20, 800), normal=(70, 139), convert=conv_glucose,
            llm_hint="2-hour post-prandial or OGTT glucose in mg/dL"),
    Measure("glucose_random", "Random Glucose", "mg/dL",
            r"\brandom\s+(?:blood\s+|plasma\s+)?(?:sugar|glucose)\b|\b(?:sugar|glucose)" + SEP + r"random\b|\br\.?b\.?s\b|"
            r"\b(?:plasma|blood|serum)\s+(?:glucose|sugar)\b|\bglucose\b|\bblood\s+sugar\b",
            plausible=(20, 800), normal=(70, 139), convert=conv_glucose,
            llm_hint="random / unspecified blood glucose in mg/dL"),
    Measure("hba1c", "HbA1c", "%",
            r"\bhb\s*a\s*1\s*c\b|\bglyc(?:at|osyl)ated\s+ha?emoglobin\b|\ba1c\b",
            plausible=(3, 20), normal=(4.0, 5.6), convert=conv_hba1c, llm_hint="HbA1c in %"),
    Measure("insulin", "Serum Insulin", "µU/mL",
            r"\b(?:fasting\s+|serum\s+|plasma\s+)?insulin\b(?:" + SEP + r"(?:fasting|serum))?",
            plausible=(0.5, 1000), normal=(2, 25), convert=conv_insulin, llm_hint="serum insulin in µU/mL"),
    # ── vitals / anthropometry ──
    Measure("bmi", "BMI", "kg/m²", r"\bb\.?m\.?i\b|body\s+mass\s+index", "any", plausible=(10, 80),
            normal=(18.5, 24.9), llm_hint="body-mass index"),
    Measure("height_cm", "Height", "cm", r"\bheight\b", "any", plausible=(50, 250), convert=conv_height),
    Measure("weight_kg", "Weight", "kg", r"\b(?:body\s+)?weight\b", "any", plausible=(10, 300),
            convert=conv_weight),
    Measure("pulse", "Pulse / Heart rate", "bpm", r"\bpulse(?:\s+rate)?\b|\bresting\s+heart\s+rate\b", "any",
            plausible=(30, 220), normal=(60, 100)),
    # ── lipids ──
    Measure("hdl", "HDL Cholesterol", "mg/dL", r"\bhdl\b(?:" + SEP + r"cholesterol)?|high\s+density\s+lipoprotein",
            plausible=(5, 200), normal=(40, 200), convert=conv_lipid(38.67)),
    Measure("ldl", "LDL Cholesterol", "mg/dL", r"\bldl\b(?:" + SEP + r"cholesterol)?(?:" + SEP + r"(?:direct|calculated))?|low\s+density\s+lipoprotein",
            plausible=(5, 500), normal=(0, 99), convert=conv_lipid(38.67)),
    Measure("vldl", "VLDL", "mg/dL", r"\bvldl\b(?:" + SEP + r"cholesterol)?", plausible=(1, 300), convert=conv_lipid(38.67)),
    Measure("triglycerides", "Triglycerides", "mg/dL", r"\btriglycerides?\b|\btg\b", plausible=(10, 5000),
            normal=(0, 149), convert=conv_lipid(88.57)),
    Measure("chol_ratio", "Cholesterol ratio", "", r"(?:total\s+)?(?:cholesterol|chol|tc|ldl)\s*/\s*hdl(?:\s+(?:cholesterol\s+)?ratio)?|chol(?:esterol)?\s*:\s*hdl",
            kind="ignore"),
    Measure("total_cholesterol", "Total Cholesterol", "mg/dL",
            r"\b(?:total|serum)\s+cholesterol\b|\bcholesterol" + SEP + r"(?:total|serum)\b|\bcholesterol\b|\bt\.?\s*chol\b",
            plausible=(50, 700), normal=(0, 199), convert=conv_lipid(38.67), llm_hint="total cholesterol in mg/dL"),
    # ── cardiac test (ECG / TMT) numerics ──
    Measure("max_hr", "Max Heart Rate", "bpm",
            r"\b(?:max(?:imum)?|peak)\.?\s+(?:heart\s+rate|h\.?r\.?)(?:\s+achieved)?\b|\bmax\s*hr\b|\bthr\s+achieved\b",
            "any", plausible=(50, 230), llm_hint="maximum heart rate achieved during exercise test"),
    Measure("oldpeak", "ST depression", "mm", r"\bst\s*(?:segment\s*)?depression\b|\boldpeak\b", "any",
            plausible=(-3, 7), normal=(0, 1), llm_hint="ST-segment depression in mm (oldpeak)"),
    # ── kidney ──
    Measure("bun_creat_ratio", "BUN/Creatinine ratio", "", r"\b(?:bun|urea)\s*/\s*creatinine(?:\s+ratio)?", kind="ignore"),
    Measure("bun", "Blood Urea Nitrogen", "mg/dL", r"\bblood\s+urea\s+nitrogen\b|\bb\.?u\.?n\b|\burea\s+nitrogen\b",
            plausible=(1, 200), normal=(7, 20), convert=conv_bun),
    Measure("blood_urea", "Blood Urea", "mg/dL", r"\b(?:blood|serum|plasma)\s+urea\b|\burea\b|\bb\.?\s?urea\b",
            plausible=(2, 450), normal=(15, 45), convert=conv_urea, llm_hint="blood urea (not BUN) in mg/dL"),
    Measure("creat_clearance", "Creatinine clearance", "", r"\bcreatinine\s+clearance\b", kind="ignore"),
    Measure("serum_creatinine", "Serum Creatinine", "mg/dL",
            r"\b(?:serum|s\.|plasma|blood)?\s*creatinine\b(?:" + SEP + r"serum)?", plausible=(0.1, 30),
            normal=(0.6, 1.3), convert=conv_creatinine, llm_hint="serum creatinine in mg/dL"),
    Measure("egfr", "eGFR", "mL/min/1.73m²", r"\be\s*-?\s*gfr\b|\bestimated\s+gfr\b|\bglomerular\s+filtration\s+rate\b",
            "any", plausible=(1, 200), normal=(90, 200)),
    Measure("uric_acid", "Uric Acid", "mg/dL", r"\buric\s+acid\b", plausible=(0.5, 25), normal=(3.4, 7.0)),
    Measure("sodium", "Sodium", "mEq/L", r"\b(?:serum\s+)?sodium\b|\bs\.?\s*na\+?(?=\s)|\bna\+(?=\s)", plausible=(90, 190),
            normal=(135, 145)),
    Measure("potassium", "Potassium", "mEq/L", r"\b(?:serum\s+)?potassium\b|\bs\.?\s*k\+?(?=\s)|\bk\+(?=\s)", plausible=(1.5, 12),
            normal=(3.5, 5.1)),
    Measure("chloride", "Chloride", "mEq/L", r"\b(?:serum\s+)?chloride\b", plausible=(60, 150), normal=(98, 107)),
    # ── haematology ──
    Measure("hemoglobin", "Hemoglobin", "g/dL", r"\bha?emoglobin\b|\bhb\b|\bhgb\b", plausible=(2, 25),
            normal=(12, 17), convert=conv_g_per_l(30), llm_hint="blood haemoglobin in g/dL"),
    Measure("wbc_count", "WBC Count", "cells/µL",
            r"\btotal\s+(?:wbc|leu[ck]ocyte)\s+count\b|\b(?:total\s+)?(?:w\.?b\.?c\.?|white\s+blood\s+cells?|leu[ck]ocytes?)(?:\s+count)?\b|\bt\.?l\.?c\b",
            plausible=(300, 100000), normal=(4000, 11000), convert=conv_wbc, llm_hint="total WBC count in cells/µL"),
    Measure("rbc_count", "RBC Count", "million/µL",
            r"\b(?:total\s+)?(?:r\.?b\.?c\.?|red\s+blood\s+cells?|erythrocytes?)(?:\s+count)?\b",
            plausible=(1, 9), normal=(4.0, 6.0), convert=conv_rbc, llm_hint="RBC count in million/µL"),
    Measure("platelets", "Platelet Count", "/µL", r"\bplatelet(?:s|\s+count)?\b|\bplt\b", kind="ignore"),
    Measure("pcv", "PCV / Haematocrit", "%", r"\bp\.?c\.?v\b|\bha?ematocrit\b|\bhct\b", kind="ignore"),
    # ── liver ──
    Measure("indirect_bilirubin", "Indirect Bilirubin", "mg/dL",
            r"\bindirect\s+bilirubin\b|\bbilirubin" + SEP + r"indirect\b|\bunconjugated\s+bilirubin\b", plausible=(0, 40),
            convert=conv_bilirubin),
    Measure("direct_bilirubin", "Direct Bilirubin", "mg/dL",
            r"\bdirect\s+bilirubin\b|\bbilirubin" + SEP + r"direct\b|\bconjugated\s+bilirubin\b|\bd\.?\s*bil\b",
            plausible=(0, 40), normal=(0, 0.3), convert=conv_bilirubin, llm_hint="direct (conjugated) bilirubin in mg/dL"),
    Measure("total_bilirubin", "Total Bilirubin", "mg/dL",
            r"\btotal\s+bilirubin\b|\bbilirubin" + SEP + r"total\b|\b(?:serum|s\.)\s*bilirubin\b|\bbilirubin\b|\bt\.?\s*bil\b",
            plausible=(0.05, 80), normal=(0.2, 1.2), convert=conv_bilirubin, llm_hint="total bilirubin in mg/dL"),
    Measure("alkaline_phosphatase", "Alkaline Phosphatase", "IU/L",
            r"\balk(?:aline)?\.?\s*phos(?:phatase)?\b|\ba\.?l\.?p\b|\bs\.?a\.?p\b", plausible=(10, 3000),
            normal=(44, 147), llm_hint="alkaline phosphatase in IU/L"),
    Measure("ast_alt_ratio", "AST/ALT ratio", "", r"\b(?:ast|sgot)\s*/\s*(?:alt|sgpt)(?:\s+ratio)?", kind="ignore"),
    Measure("sgpt_alt", "SGPT / ALT", "IU/L",
            r"\bs\.?g\.?p\.?t\b(?:\s*/?\s*\(?\s*alt\s*\)?)?|\balt\b(?:\s*/?\s*\(?\s*sgpt\s*\)?)?|\balanine\s+(?:amino)?transferase\b|\balanine\s+transaminase\b",
            plausible=(1, 5000), normal=(7, 56), llm_hint="SGPT / ALT in IU/L"),
    Measure("sgot_ast", "SGOT / AST", "IU/L",
            r"\bs\.?g\.?o\.?t\b(?:\s*/?\s*\(?\s*ast\s*\)?)?|\bast\b(?:\s*/?\s*\(?\s*sgot\s*\)?)?|\baspartate\s+(?:amino)?transferase\b|\baspartate\s+transaminase\b",
            plausible=(1, 5000), normal=(8, 48), llm_hint="SGOT / AST in IU/L"),
    Measure("ggt", "GGT", "IU/L", r"\bg\.?g\.?t\.?p?\b|gamma[\s\-]glutamyl", plausible=(1, 3000), normal=(8, 61)),
    Measure("ag_ratio", "A/G Ratio", "",
            r"\ba\s*/\s*g\s+ratio\b|\ba\s*:\s*g\s+ratio\b|\balbumin\s*/\s*globulin(?:\s+ratio)?|\ba\s*/\s*g\b",
            plausible=(0.1, 4), normal=(1.0, 2.2), llm_hint="albumin/globulin ratio"),
    Measure("total_protein", "Total Protein", "g/dL",
            r"\btotal\s+proteins?\b|\bproteins?" + SEP + r"total\b|\bserum\s+proteins?\b", plausible=(2, 12),
            normal=(6.0, 8.3), convert=conv_g_per_l(15), llm_hint="serum total protein in g/dL"),
    Measure("microalbumin", "Urine Microalbumin", "mg/L", r"\bmicro\s*-?\s*albumin(?:uria)?\b", "any", kind="ignore"),
    Measure("albumin", "Serum Albumin", "g/dL", r"\b(?:serum\s+)?albumin\b(?:" + SEP + r"serum)?", plausible=(0.5, 7),
            normal=(3.5, 5.0), convert=conv_g_per_l(10), llm_hint="serum albumin in g/dL"),
    Measure("globulin", "Globulin", "g/dL", r"\b(?:serum\s+)?globulin\b", plausible=(0.5, 8), normal=(2.0, 3.5),
            convert=conv_g_per_l(10)),
    # ── urine (routine / dipstick) ──
    Measure("urine_sg", "Urine Specific Gravity", "", r"\bspecific\s+gravity\b|\bsp\.?\s*gr(?:avity)?\.?\b|\bs\.?g\.?(?=\s+1\.)",
            "any", plausible=(1.000, 1.040), normal=(1.005, 1.030), llm_hint="urine specific gravity e.g. 1.020"),
    Measure("urine_albumin", "Urine Albumin", "grade", r"\burine\s+(?:albumin|proteins?)\b|\b(?:albumin|proteins?)" + SEP + r"urine\b",
            "any", kind="grade", llm_hint="urine albumin/protein dipstick grade: 0=nil,0.5=trace,1-4 for +..++++"),
    Measure("urine_albumin", "Urine Albumin", "grade", r"\b(?:albumin|proteins?)\b", "urine", kind="grade"),
    Measure("urine_sugar", "Urine Sugar", "grade", r"\burine\s+(?:sugar|glucose)\b|\b(?:sugar|glucose)" + SEP + r"urine\b",
            "any", kind="grade", llm_hint="urine sugar dipstick grade: 0=nil,0.5=trace,1-4 for +..++++"),
    Measure("urine_sugar", "Urine Sugar", "grade", r"\b(?:sugar|glucose)\b", "urine", kind="grade"),
    Measure("urine_rbc", "Urine RBC", "/hpf", r"\burine\s+(?:rbc|red\s+blood\s+cells)\b", "any", kind="urine_rbc"),
    Measure("urine_rbc", "Urine RBC", "/hpf", r"\b(?:r\.?b\.?c\.?s?|red\s+blood\s+cells|erythrocytes)\b", "urine", kind="urine_rbc"),
    Measure("urine_pus", "Urine Pus cells", "/hpf", r"\bpus\s+cells?\b|\b(?:w\.?b\.?c\.?s?|leu[ck]ocytes)\b", "urine", kind="ignore"),
    Measure("urine_ketones", "Urine Ketones", "", r"\bketones?(?:\s+bodies)?\b", "urine", kind="ignore"),
]

# precedence order for ties — earlier wins
for i, m in enumerate(MEASURES):
    m.order = i

MEASURE_INFO = {}
for m in MEASURES:
    MEASURE_INFO.setdefault(m.key, m)

URINE_HEADER = re.compile(r"\burine\b|urinalysis|\bcue\b|\bu\s*/?\s*r\s*/?\s*e\b|routine\s+&?\s*microscopy|"
                          r"microscopic\s+examination|chemical\s+examination|physical\s+examination", re.I)
BLOOD_HEADER = re.compile(r"ha?ematology|complete\s+blood\s+count|\bc\.?b\.?c\b|biochemistry|liver\s+function|\bl\.?f\.?t\b|"
                          r"kidney\s+function|renal\s+function|\bk\.?f\.?t\b|\br\.?f\.?t\b|lipid\s+profile|electrolytes|"
                          r"blood\s+sugar|glucose\s+(?:fasting|tests?)|diabetic\s+profile|thyroid|serum|blood\s+counts?", re.I)


_GRADE_TOKENS = [
    (re.compile(r"\b(nil|negative|neg|absent|not\s+detected|none)\b"), lambda m: 0.0),
    (re.compile(r"\btraces?\b"), lambda m: 0.5),
    (re.compile(r"\b([1-4])\s*\+"), lambda m: float(m.group(1))),
    (re.compile(r"\(?(\+{1,4})\)?"), lambda m: float(len(m.group(1)))),
    (re.compile(r"\b(present|positive)\b"), lambda m: 1.0),
    (re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)"), None),
]


def grade_from_text(t: str):
    """Urine dipstick → 0..5 grade used by the CKD dataset.
    The EARLIEST token wins, so a result '++' beats a reference column 'Nil'."""
    s = t.lower().strip()
    best = None
    for rx, fn in _GRADE_TOKENS:
        m = rx.search(s)
        if m and (best is None or m.start() < best[0].start()):
            best = (m, fn)
    if not best:
        return None
    m, fn = best
    if fn:
        return fn(m)
    v = float(m.group(1))       # semi-quantitative mg/dL dipstick
    if v <= 5:
        return v                # already a grade
    return 0.0 if v < 10 else 0.5 if v < 30 else 1.0 if v < 100 else 2.0 if v < 300 else 3.0 if v < 1000 else 4.0


def urine_rbc_status(t: str):
    """'1' = normal, '0' = abnormal  (CKD dataset coding)."""
    s = t.lower()
    if re.search(r"\b(nil|absent|not\s+seen|none|negative|occasional|rare)\b", s):
        return "1"
    if re.search(r"\b(plenty|numerous|many|full\s+field|packed|abundant)\b", s):
        return "0"
    m = re.search(r"(\d+)\s*(?:-|to)\s*(\d+)", s)
    if m:
        return "1" if (int(m.group(1)) + int(m.group(2))) / 2 < 3 else "0"
    m = re.search(r"\b(\d+)\b", s)
    if m:
        return "1" if int(m.group(1)) < 3 else "0"
    if "abnormal" in s:
        return "0"
    if "normal" in s:
        return "1"
    return None
