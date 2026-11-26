"""
Central configuration for DocFlex.

Every value can be overridden with an environment variable (or a `.env` file
if python-dotenv is installed), so you can switch LLMs / embedding models
without touching code.
"""
import os
from pathlib import Path

try:  # optional
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent


def _env(name, default):
    return os.environ.get(name, default)


def _find_dir(*candidates):
    """Return the first existing directory (handles Models/ vs models/ on Linux/Mac)."""
    for c in candidates:
        p = BASE_DIR / c
        if p.is_dir():
            return p
    return BASE_DIR / candidates[0]


class Config:
    BASE_DIR = BASE_DIR
    # ── Flask ──────────────────────────────────────────────
    SECRET_KEY = _env("SECRET_KEY", "change-me-in-production-docflex")
    MAX_CONTENT_LENGTH = int(_env("MAX_UPLOAD_MB", "15")) * 1024 * 1024
    DATABASE_PATH = Path(_env("DATABASE_PATH", str(BASE_DIR / "data" / "docflex.db")))
    UPLOAD_DIR = Path(_env("UPLOAD_DIR", str(BASE_DIR / "data" / "uploads")))
    ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}

    # ── ML artefacts ───────────────────────────────────────
    MODELS_DIR = _find_dir("Models", "models")
    DATASETS_DIR = _find_dir("Datasets", "datasets")

    # ── Ollama (local LLMs) ────────────────────────────────
    OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    # Medical chat / explanation model (Google MedGemma 4B — Gemma-3 tuned on medical text)
    CHAT_MODEL = _env("CHAT_MODEL", "medgemma:4b")
    # Used automatically if CHAT_MODEL is not pulled
    CHAT_MODEL_FALLBACKS = [m.strip() for m in _env(
        "CHAT_MODEL_FALLBACKS", "qwen2.5:3b,llama3.2:3b,gemma3:4b").split(",") if m.strip()]
    # Small model that is very reliable at JSON / structured output (field extraction)
    EXTRACT_MODEL = _env("EXTRACT_MODEL", "qwen2.5:3b")
    LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.2"))
    LLM_NUM_CTX = int(_env("LLM_NUM_CTX", "8192"))
    LLM_TIMEOUT = int(_env("LLM_TIMEOUT", "180"))
    USE_LLM_EXTRACTION = _env("USE_LLM_EXTRACTION", "1") == "1"

    # ── RAG ────────────────────────────────────────────────
    KNOWLEDGE_BASE_DIR = Path(_env("KNOWLEDGE_BASE_DIR", str(BASE_DIR / "knowledge_base")))
    CHROMA_DIR = Path(_env("CHROMA_DIR", str(BASE_DIR / "data" / "chroma")))
    CHROMA_COLLECTION = _env("CHROMA_COLLECTION", "docflex_medical_kb")
    # Medical-domain embedding model (bge-small fine-tuned on clinical/PubMed retrieval, 33M params, 384-d)
    EMBED_MODEL = _env("EMBED_MODEL", "abhinand/MedEmbed-small-v0.1")
    EMBED_FALLBACK = _env("EMBED_FALLBACK", "BAAI/bge-small-en-v1.5")
    # Query-side instruction. "auto" → BGE instruction only for BAAI/bge-* models.
    EMBED_QUERY_INSTRUCTION = _env("EMBED_QUERY_INSTRUCTION", "auto")
    # Biomedical cross-encoder re-ranker from NCBI (trained on PubMed search logs)
    RERANK_MODEL = _env("RERANK_MODEL", "ncbi/MedCPT-Cross-Encoder")
    RERANK_FALLBACK = _env("RERANK_FALLBACK", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    USE_RERANKER = _env("USE_RERANKER", "1") == "1"
    CHUNK_SIZE = int(_env("CHUNK_SIZE", "900"))
    CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "150"))
    RETRIEVE_K = int(_env("RETRIEVE_K", "12"))      # candidates per retriever
    FINAL_K = int(_env("FINAL_K", "5"))             # chunks sent to the LLM

    # ── OCR ────────────────────────────────────────────────
    TESSERACT_CMD = _env("TESSERACT_CMD", "") or next((p for p in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ) if os.path.isfile(p)), "")       # e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe
    OCR_DPI = int(_env("OCR_DPI", "300"))
    OCR_LANG = _env("OCR_LANG", "eng")
    MIN_TEXT_CHARS_PER_PAGE = int(_env("MIN_TEXT_CHARS_PER_PAGE", "40"))

    # ── Chat memory ────────────────────────────────────────
    CHAT_HISTORY_TURNS = int(_env("CHAT_HISTORY_TURNS", "6"))


config = Config()
