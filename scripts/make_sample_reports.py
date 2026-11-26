"""
Generates realistic demo reports in sample_reports/ (fictional patients):

  1. lab_report_digital.pdf      – multi-panel lab report with a text layer
  2. lab_report_scanned.pdf      – same report as a skewed, noisy image-only scan
  3. lab_report_si_units.pdf     – healthy patient, SI units (mmol/L, µmol/L, g/L)
  4. cardiology_tmt_report.pdf   – ECG + treadmill test + lipid profile
  5. lab_report_photo.jpg        – phone-photo style image of report 1

Run:  python scripts/make_sample_reports.py
"""
import io
import random
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "sample_reports"
OUT.mkdir(exist_ok=True)
ss = getSampleStyleSheet()


def header(lab, patient):
    rows = [[Paragraph(f"<b>{lab}</b>", ss["Title"])],
            [Paragraph("NABL-style Diagnostic Laboratory • Jaipur • Tel 0141-000000 (demo)", ss["Normal"])]]
    t = Table(rows, colWidths=[180 * mm])
    info = Table(patient, colWidths=[30 * mm, 60 * mm, 30 * mm, 60 * mm])
    info.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("BOX", (0, 0), (-1, -1), 0.5, colors.grey)]))
    return [t, info, Spacer(1, 6)]


def panel(title, rows):
    data = [["Test", "Result", "Unit", "Reference Range"]] + rows
    t = Table(data, colWidths=[70 * mm, 30 * mm, 30 * mm, 50 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eefc")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
    ]))
    return [Paragraph(f"<b>{title}</b>", ss["Heading4"]), t, Spacer(1, 4)]


def build(path, story):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm)
    doc.build(story)


def report1():
    s = header("CityCare Diagnostics", [
        ["Patient", "Mr. Ramesh Kumar (demo)", "Age/Sex", "56 Y / Male"],
        ["Ref. By", "Dr. A. Sharma", "Date", "12-Nov-2026"],
        ["BP", "148/94 mmHg", "Height/Weight", "Height 170 cm, Weight 84 kg"],
    ])
    s += panel("HAEMATOLOGY - COMPLETE BLOOD COUNT", [
        ["Haemoglobin", "10.8", "g/dL", "13.0 - 17.0"],
        ["Total Leucocyte Count (TLC)", "9,600", "cells/cumm", "4000 - 11000"],
        ["RBC Count", "3.82", "mill/cumm", "4.5 - 5.5"],
        ["Platelet Count", "2.1", "lakh/cumm", "1.5 - 4.1"],
    ])
    s += panel("BIOCHEMISTRY - BLOOD SUGAR", [
        ["Glucose Fasting (FBS)", "146", "mg/dL", "70 - 100"],
        ["Glucose PP (2 hrs after meal)", "232", "mg/dL", "70 - 140"],
        ["HbA1c (Glycated Haemoglobin)", "7.9", "%", "4.0 - 5.6"],
    ])
    s += panel("KIDNEY FUNCTION TEST (KFT)", [
        ["Blood Urea", "72", "mg/dL", "15 - 45"],
        ["Serum Creatinine", "2.6", "mg/dL", "0.7 - 1.3"],
        ["Sodium (Na+)", "133", "mmol/L", "135 - 145"],
        ["Potassium (K+)", "5.4", "mmol/L", "3.5 - 5.1"],
        ["Uric Acid", "7.8", "mg/dL", "3.4 - 7.0"],
    ])
    s += panel("LIVER FUNCTION TEST (LFT)", [
        ["Bilirubin Total", "1.9", "mg/dL", "0.2 - 1.2"],
        ["Bilirubin Direct", "0.8", "mg/dL", "0.0 - 0.3"],
        ["Bilirubin Indirect", "1.1", "mg/dL", "0.2 - 0.9"],
        ["SGOT (AST)", "64", "U/L", "8 - 48"],
        ["SGPT (ALT)", "81", "U/L", "7 - 56"],
        ["Alkaline Phosphatase", "168", "U/L", "44 - 147"],
        ["Total Protein", "6.3", "g/dL", "6.0 - 8.3"],
        ["Albumin", "3.2", "g/dL", "3.5 - 5.0"],
        ["Globulin", "3.1", "g/dL", "2.0 - 3.5"],
        ["A/G Ratio", "1.03", "", "1.0 - 2.2"],
    ])
    s += panel("LIPID PROFILE", [
        ["Total Cholesterol", "252", "mg/dL", "< 200"],
        ["Triglycerides", "214", "mg/dL", "< 150"],
        ["HDL Cholesterol", "35", "mg/dL", "> 40"],
        ["LDL Cholesterol", "174", "mg/dL", "< 100"],
        ["Cholesterol/HDL Ratio", "7.2", "", "< 5.0"],
    ])
    s += panel("URINE ROUTINE EXAMINATION", [
        ["Specific Gravity", "1.010", "", "1.005 - 1.030"],
        ["Albumin", "++", "", "Nil"],
        ["Sugar", "+", "", "Nil"],
        ["RBCs", "6-8", "/hpf", "0 - 2"],
        ["Pus Cells", "2-3", "/hpf", "0 - 5"],
    ])
    s.append(Paragraph("Clinical note: Known case of hypertension, on amlodipine.", ss["Normal"]))
    s.append(Paragraph("*** End of report — demo data, not a real patient ***", ss["Italic"]))
    build(OUT / "lab_report_digital.pdf", s)


def report_si():
    s = header("Sunrise Pathology Lab", [
        ["Name", "Ms. Priya Verma (demo)", "Age", "34 Years"],
        ["Gender", "Female", "Collected", "05-Nov-2026"],
        ["Blood Pressure", "118/76 mm Hg", "BMI", "22.4"],
    ])
    s += panel("BIOCHEMISTRY", [
        ["Fasting Plasma Glucose", "5.0", "mmol/L", "3.9 - 5.5"],
        ["Serum Creatinine", "70", "umol/L", "45 - 90"],
        ["Blood Urea", "4.5", "mmol/L", "2.5 - 7.1"],
        ["Serum Sodium", "140", "mmol/L", "135 - 145"],
        ["Serum Potassium", "4.2", "mmol/L", "3.5 - 5.1"],
        ["Total Bilirubin", "10", "umol/L", "3 - 21"],
        ["Direct Bilirubin", "2.5", "umol/L", "0 - 5"],
        ["ALT (SGPT)", "18", "IU/L", "7 - 56"],
        ["AST (SGOT)", "21", "IU/L", "8 - 48"],
        ["Alkaline Phosphatase", "82", "IU/L", "44 - 147"],
        ["Total Protein", "72", "g/L", "60 - 83"],
        ["Albumin", "45", "g/L", "35 - 50"],
        ["Total Cholesterol", "4.6", "mmol/L", "< 5.2"],
    ])
    s += panel("HAEMATOLOGY", [
        ["Hemoglobin", "13.4", "g/dL", "12.0 - 15.5"],
        ["WBC Count", "6.8", "x10^3/uL", "4.0 - 11.0"],
        ["RBC Count", "4.6", "x10^6/uL", "4.0 - 5.2"],
    ])
    s += panel("URINALYSIS", [
        ["Specific Gravity", "1.020", "", "1.005 - 1.030"],
        ["Protein", "Negative", "", "Negative"],
        ["Glucose", "Negative", "", "Negative"],
        ["Red Blood Cells", "0-1", "/hpf", "0 - 2"],
    ])
    s.append(Paragraph("*** Demo data, not a real patient ***", ss["Italic"]))
    build(OUT / "lab_report_si_units.pdf", s)


def report_cardiac():
    s = header("HeartLine Cardiac Centre", [
        ["Patient", "Mr. Vikram Singh (demo)", "Age/Sex", "61/M"],
        ["Ref. By", "Dr. N. Mehta", "Date", "18-Nov-2026"],
        ["Resting BP", "152/88 mmHg", "Resting HR", "78 bpm"],
    ])
    s.append(Paragraph("<b>RESTING 12-LEAD ECG</b>", ss["Heading4"]))
    s.append(Paragraph("Sinus rhythm, rate 78/min. ST-T wave changes in leads V4-V6. No Q waves.", ss["Normal"]))
    s.append(Paragraph("<b>TREADMILL STRESS TEST (Bruce protocol)</b>", ss["Heading4"]))
    s += panel("TMT FINDINGS", [
        ["Max Heart Rate Achieved", "118", "bpm", "Target 135"],
        ["ST Depression", "2.0", "mm", "< 1.0"],
        ["ST Slope", "Flat", "", "Upsloping"],
        ["Exercise Duration", "5:40", "min", ""],
    ])
    s.append(Paragraph("Exercise induced angina: Yes (typical chest discomfort at stage 2).", ss["Normal"]))
    s.append(Paragraph("Impression: TMT positive for inducible ischaemia. Horizontal ST depression in lateral leads.", ss["Normal"]))
    s += panel("LIPID PROFILE & SUGAR", [
        ["Total Cholesterol", "268", "mg/dL", "< 200"],
        ["HDL Cholesterol", "34", "mg/dL", "> 40"],
        ["LDL Cholesterol", "186", "mg/dL", "< 100"],
        ["Fasting Blood Sugar", "128", "mg/dL", "70 - 100"],
    ])
    s.append(Paragraph("*** Demo data, not a real patient ***", ss["Italic"]))
    build(OUT / "cardiology_tmt_report.pdf", s)


def scanned_versions():
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        import fitz
    import numpy as np
    from PIL import Image, ImageFilter
    src = fitz.open(OUT / "lab_report_digital.pdf")
    out = fitz.open()
    random.seed(1)
    for page in src:
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
        img = img.rotate(1.3, expand=True, fillcolor=255, resample=Image.BICUBIC)
        arr = np.array(img).astype(np.int16)
        arr = np.clip(arr + np.random.default_rng(0).normal(0, 18, arr.shape), 0, 255).astype("uint8")
        img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.6))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        if page.number == 0:
            img.convert("RGB").save(OUT / "lab_report_photo.jpg", quality=75)
        p = out.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=buf.getvalue())
    out.save(OUT / "lab_report_scanned.pdf")


if __name__ == "__main__":
    report1()
    report_si()
    report_cardiac()
    try:
        scanned_versions()
    except ImportError as e:
        print("Skipping scanned version:", e, file=sys.stderr)
    print("Sample reports written to", OUT)
