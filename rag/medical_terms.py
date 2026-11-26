"""
Medical vocabulary helpers for retrieval.

Lab reports and patients use many aliases for the same thing
("SGPT" = "ALT", "sugar" = "glucose", "KFT" = "kidney function test").
Expanding the query with these synonyms helps BOTH the dense retriever and,
especially, the BM25 keyword retriever.
"""
import re

SYNONYMS = {
    "sgpt": "ALT alanine aminotransferase", "alt": "SGPT alanine aminotransferase",
    "sgot": "AST aspartate aminotransferase", "ast": "SGOT aspartate aminotransferase",
    "alp": "alkaline phosphatase", "alk phos": "alkaline phosphatase",
    "ggt": "gamma glutamyl transferase",
    "lft": "liver function test bilirubin ALT AST", "kft": "kidney function test creatinine urea",
    "rft": "renal kidney function test creatinine urea", "cbc": "complete blood count haemoglobin",
    "hba1c": "glycated haemoglobin A1C average blood sugar", "a1c": "HbA1c glycated haemoglobin",
    "fbs": "fasting blood sugar glucose", "ppbs": "post-prandial blood sugar glucose",
    "rbs": "random blood sugar glucose", "ogtt": "oral glucose tolerance test",
    "bun": "blood urea nitrogen", "egfr": "estimated glomerular filtration rate kidney",
    "gfr": "glomerular filtration rate", "ckd": "chronic kidney disease",
    "bp": "blood pressure", "htn": "hypertension high blood pressure",
    "ldl": "LDL bad cholesterol", "hdl": "HDL good cholesterol", "tg": "triglycerides",
    "ecg": "electrocardiogram", "ekg": "electrocardiogram", "tmt": "treadmill exercise stress test",
    "lvh": "left ventricular hypertrophy", "oldpeak": "ST depression exercise",
    "cad": "coronary artery disease", "mi": "heart attack myocardial infarction",
    "nafld": "fatty liver MASLD", "masld": "fatty liver NAFLD",
    "a/g": "albumin globulin ratio", "hb": "haemoglobin hemoglobin", "tlc": "total leucocyte count WBC",
    "shap": "SHAP explanation feature contribution", "sugar": "glucose diabetes",
    "jaundice": "bilirubin yellow eyes liver", "creatinine": "kidney function",
    "urea": "kidney function", "anemia": "anaemia low haemoglobin", "anaemia": "anemia low hemoglobin",
    "cholesterol": "lipid profile", "kidney": "renal", "liver": "hepatic", "heart": "cardiac",
}

_DISEASE_HINTS = {
    "diabetes": r"diabet|sugar|glucose|hba1c|a1c|insulin|fbs|ppbs|ogtt|pedigree",
    "heart": r"heart|cardi|chest|angina|ecg|ekg|tmt|cholesterol|ldl|hdl|lipid|blood pressure|\bbp\b|st slope|oldpeak",
    "kidney": r"kidney|renal|ckd|creatinine|urea|bun|egfr|gfr|urine|albumin|potassium|sodium|dialysis",
    "liver": r"liver|hepat|bilirubin|jaundice|sgpt|sgot|alt\b|ast\b|alp|alkaline|albumin|globulin|fatty",
}


def expand_query(q: str) -> str:
    low = q.lower()
    extra = []
    for term, exp in SYNONYMS.items():
        if re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", low):
            extra.append(exp)
    return q if not extra else f"{q} ({'; '.join(dict.fromkeys(extra))})"


def guess_diseases(q: str):
    low = q.lower()
    return [d for d, rx in _DISEASE_HINTS.items() if re.search(rx, low)]


def tokenize(text: str):
    """BM25 tokenizer that keeps lab tokens like 'hba1c', 'a/g', 'k+' intact-ish."""
    text = text.lower().replace("a/g", "ag_ratio")
    return re.findall(r"[a-z0-9_]+", text)
