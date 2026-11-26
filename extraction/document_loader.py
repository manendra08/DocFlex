"""
Turn an uploaded medical report (digital PDF, scanned PDF, or photo) into
clean, row-preserving text.

Strategy (per page)
-------------------
1. Digital text layer via PyMuPDF. Words are re-assembled into visual rows
   using their y-coordinates so that table rows like
   "Glucose Fasting | 98 | mg/dL | 70-100" stay on ONE line — this is what
   makes rule-based value extraction reliable.
2. If a page has (almost) no text layer it is a scan → render at 300 DPI,
   clean it with OpenCV (grayscale → denoise → deskew → adaptive threshold)
   and OCR it with Tesseract (LSTM engine). OCR words are rebuilt into rows
   the same way and a mean confidence score is kept.
"""
import io
import logging
import re
from dataclasses import dataclass, field

import numpy as np

from config import config

log = logging.getLogger(__name__)


@dataclass
class PageText:
    number: int
    text: str
    method: str                 # "digital" | "ocr"
    ocr_confidence: float = None


@dataclass
class ExtractedDocument:
    filename: str
    pages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def text(self):
        return "\n".join(f"--- Page {p.number} ---\n{p.text}" for p in self.pages)

    @property
    def method(self):
        kinds = {p.method for p in self.pages}
        return "mixed" if len(kinds) > 1 else (kinds.pop() if kinds else "none")

    @property
    def ocr_confidence(self):
        confs = [p.ocr_confidence for p in self.pages if p.ocr_confidence is not None]
        return round(sum(confs) / len(confs), 1) if confs else None

    def summary(self):
        return {"filename": self.filename, "pages": len(self.pages), "method": self.method,
                "ocr_confidence": self.ocr_confidence, "characters": len(self.text),
                "warnings": self.warnings}


# ───────────────────────── row reconstruction ─────────────────────────
def _rows_from_words(words, y_tol=None):
    """
    words: list of (x0, y0, x1, y1, text). Groups words whose vertical centres
    are close into one row, sorts by x and inserts wide gaps as '  '.
    """
    if not words:
        return ""
    heights = [w[3] - w[1] for w in words if w[3] > w[1]]
    h = float(np.median(heights)) if heights else 10.0
    y_tol = y_tol or max(2.0, h * 0.5)
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, current, cy = [], [], None
    for w in words:
        c = (w[1] + w[3]) / 2
        if cy is None or abs(c - cy) <= y_tol:
            current.append(w)
            cy = c if cy is None else (cy * (len(current) - 1) + c) / len(current)
        else:
            rows.append(current)
            current, cy = [w], c
    if current:
        rows.append(current)

    lines = []
    for r in rows:
        r.sort(key=lambda w: w[0])
        parts, prev_x1 = [], None
        for w in r:
            if prev_x1 is not None:
                parts.append("   " if (w[0] - prev_x1) > h * 1.2 else " ")
            parts.append(w[4])
            prev_x1 = w[2]
        lines.append("".join(parts).strip())
    return "\n".join(l for l in lines if l)


# ───────────────────────── OCR ─────────────────────────
def _tesseract():
    import pytesseract
    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    return pytesseract


def preprocess_for_ocr(img_rgb: np.ndarray) -> np.ndarray:
    """OpenCV clean-up that noticeably improves Tesseract on phone photos / scans."""
    import cv2
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb
    # upscale small images (Tesseract likes ~30px tall capitals)
    if gray.shape[1] < 1600:
        scale = 1600 / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, h=12)
    gray = _deskew(gray)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    return th


def estimate_skew(gray, max_angle=6.0, step=0.1):
    """
    Projection-profile skew estimate: rotate a small binarised copy over a
    range of angles and keep the one whose horizontal row-sums are 'peakiest'
    (text lines perfectly horizontal ⇒ maximum variance).
    """
    import cv2
    small = cv2.resize(gray, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    best_angle, best_score = 0.0, -1.0
    coarse = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    for stage in (coarse, None):
        angles = stage if stage is not None else np.arange(best_angle - 0.5, best_angle + 0.5 + 1e-6, step)
        for a in angles:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
            rot = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
            if score > best_score:
                best_angle, best_score = float(a), score
    return best_angle


def _deskew(gray):
    import cv2
    angle = estimate_skew(gray)
    if abs(angle) < 0.15:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def ocr_image(img_rgb: np.ndarray):
    """Returns (row-preserving text, mean word confidence 0-100)."""
    pt = _tesseract()
    clean = preprocess_for_ocr(img_rgb)
    data = pt.image_to_data(clean, lang=config.OCR_LANG, config="--oem 3 --psm 6",
                            output_type=pt.Output.DICT)
    words, confs = [], []
    for i, txt in enumerate(data["text"]):
        txt = (txt or "").strip()
        conf = float(data["conf"][i])
        if not txt or conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append((x, y, x + w, y + h, txt))
        confs.append(conf)
    text = _rows_from_words(words)
    return text, (round(float(np.mean(confs)), 1) if confs else 0.0)


# ───────────────────────── loaders ─────────────────────────
def load_pdf(data: bytes, filename: str) -> ExtractedDocument:
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        import fitz
    doc = ExtractedDocument(filename)
    pdf = fitz.open(stream=data, filetype="pdf")
    if pdf.needs_pass:
        raise ValueError("This PDF is password-protected. Please upload an unlocked copy.")
    for i, page in enumerate(pdf, start=1):
        words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]
        text = _rows_from_words(words)
        if len(re.sub(r"\s", "", text)) >= config.MIN_TEXT_CHARS_PER_PAGE:
            doc.pages.append(PageText(i, text, "digital"))
            continue
        # scanned page → OCR
        try:
            pix = page.get_pixmap(dpi=config.OCR_DPI)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                img = img[:, :, :3]
            ocr_text, conf = ocr_image(img)
            doc.pages.append(PageText(i, ocr_text, "ocr", conf))
            if conf < 60:
                doc.warnings.append(f"Page {i}: low OCR confidence ({conf:.0f}%). Please double-check extracted values.")
        except Exception as e:
            log.exception("OCR failed")
            doc.warnings.append(f"Page {i}: OCR failed ({e}). Is Tesseract installed?")
    pdf.close()
    return doc


def load_image(data: bytes, filename: str) -> ExtractedDocument:
    from PIL import Image, ImageOps
    doc = ExtractedDocument(filename)
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    text, conf = ocr_image(np.array(img))
    doc.pages.append(PageText(1, text, "ocr", conf))
    if conf < 60:
        doc.warnings.append(f"Low OCR confidence ({conf:.0f}%). A clearer, well-lit photo will give better results.")
    return doc


def load_document(data: bytes, filename: str) -> ExtractedDocument:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf" or data[:5] == b"%PDF-":
        doc = load_pdf(data, filename)
    elif ext in config.ALLOWED_EXTENSIONS:
        doc = load_image(data, filename)
    else:
        raise ValueError(f"Unsupported file type '.{ext}'. Upload a PDF or an image.")
    if not doc.text.strip() or all(not p.text.strip() for p in doc.pages):
        doc.warnings.append("No readable text was found in this file.")
    return doc
