"""
Knowledge-base ingestion → ChromaDB.

  knowledge_base/*.md     curated, referenced medical guides (front-matter:
                          title / disease / sources)
  knowledge_base/pdfs/*   optional: drop authoritative PDFs here (WHO, ICMR,
                          KDIGO guideline PDFs …) — they are ingested too.

Chunking strategy (why it suits medical docs):
  1. Markdown header-aware split → every chunk stays inside ONE topic
     (e.g. "Chronic Kidney Disease > Stages by eGFR"), so tables of
     thresholds are not cut mid-way from their heading.
  2. Recursive character split for long sections (≈900 chars, 150 overlap —
     within MedEmbed's 512-token window).
  3. Contextual chunk header: the heading path is prepended to the text that
     gets embedded, so a chunk like "below 15 — kidney failure" still knows
     it is about CKD staging.

Run manually:  python -m rag.ingest  (also runs automatically when the KB changes)
"""
import hashlib
import json
import logging
import re
import shutil
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from config import config

log = logging.getLogger(__name__)
MANIFEST = "manifest.json"
CHUNKS = "chunks.json"


def parse_front_matter(text):
    meta = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            text = text[end + 4:].lstrip()
    refs = []
    for part in meta.get("sources", "").split(" ; "):
        if "|" in part:
            name, url = part.split("|", 1)
            refs.append({"name": name.strip(), "url": url.strip()})
        elif part.strip():
            refs.append({"name": part.strip(), "url": ""})
    meta["references"] = refs
    return meta, text


def _splitter():
    return RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
                                          separators=["\n\n", "\n| ", "\n- ", "\n", ". ", " "])


def load_markdown(path: Path):
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    header_split = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=True)
    sections = header_split.split_text(body)
    docs = []
    for sec in sections:
        path_parts = [sec.metadata.get(h) for h in ("h1", "h2", "h3") if sec.metadata.get(h)]
        section = " > ".join(path_parts) or meta.get("title", path.stem)
        for piece in _splitter().split_text(sec.page_content):
            if len(piece.strip()) < 40:
                continue
            docs.append(Document(
                page_content=f"[{meta.get('title', path.stem)} — {section}]\n{piece.strip()}",
                metadata={
                    "source": path.name,
                    "title": meta.get("title", path.stem),
                    "disease": meta.get("disease", "general"),
                    "section": section,
                    "references": json.dumps(meta["references"]),
                    "doc_type": "curated_guide",
                }))
    return docs


_DISEASE_KEYWORDS = {
    "diabetes": r"diabet|glyc|insulin|hba1c",
    "heart": r"cardi|coronary|heart|hypertens|cholesterol",
    "kidney": r"kidney|renal|ckd|nephro|glomerul",
    "liver": r"liver|hepat|cirrho|bilirubin",
}


def load_pdf(path: Path):
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        import fitz
    docs = []
    pdf = fitz.open(path)
    full = " ".join(p.get_text()[:2000] for p in list(pdf)[:5]).lower()
    scores = {d: len(re.findall(rx, full)) for d, rx in _DISEASE_KEYWORDS.items()}
    disease = max(scores, key=scores.get) if max(scores.values()) >= 5 else "general"
    title = path.stem.replace("_", " ").replace("-", " ").title()
    for page in pdf:
        text = re.sub(r"[ \t]+", " ", page.get_text()).strip()
        for piece in _splitter().split_text(text):
            if len(piece) < 80:
                continue
            docs.append(Document(
                page_content=f"[{title} — page {page.number + 1}]\n{piece}",
                metadata={"source": path.name, "title": title, "disease": disease,
                          "section": f"page {page.number + 1}",
                          "references": json.dumps([{"name": title, "url": ""}]),
                          "doc_type": "pdf"}))
    return docs


def load_all_documents(kb_dir: Path = None):
    kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
    docs = []
    for p in sorted(kb_dir.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        docs.extend(load_markdown(p))
    pdf_dir = kb_dir / "pdfs"
    if pdf_dir.is_dir():
        for p in sorted(pdf_dir.glob("*.pdf")):
            try:
                docs.extend(load_pdf(p))
            except Exception as e:
                log.warning("Skipping %s: %s", p.name, e)
    for i, d in enumerate(docs):
        d.metadata["chunk_id"] = f"{d.metadata['source']}::{i:04d}"
    return docs


def kb_fingerprint(kb_dir: Path = None, embed_name: str = None):
    kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
    h = hashlib.sha256()
    for p in sorted(list(kb_dir.glob("*.md")) + list((kb_dir / "pdfs").glob("*.pdf"))):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    h.update(f"{embed_name}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}".encode())
    return h.hexdigest()


def build_index(embeddings, persist_dir: Path = None, kb_dir: Path = None, force=False):
    """(Re)build the Chroma collection if the KB or embedding model changed."""
    from langchain_chroma import Chroma
    persist_dir = Path(persist_dir or config.CHROMA_DIR)
    embed_name = getattr(embeddings, "model_name", type(embeddings).__name__)
    fp = kb_fingerprint(kb_dir, embed_name)
    manifest = persist_dir / MANIFEST
    if not force and manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") == fp:
        return False
    docs = load_all_documents(kb_dir)
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(collection_name=config.CHROMA_COLLECTION, embedding_function=embeddings,
                   persist_directory=str(persist_dir), collection_metadata={"hnsw:space": "cosine"})
    store.add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
    (persist_dir / CHUNKS).write_text(json.dumps(
        [{"text": d.page_content, "metadata": d.metadata} for d in docs], ensure_ascii=False), encoding="utf-8")
    manifest.write_text(json.dumps({"fingerprint": fp, "chunks": len(docs), "embedding_model": embed_name}), encoding="utf-8")
    log.info("Indexed %d chunks into Chroma at %s", len(docs), persist_dir)
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from rag.embeddings import get_embeddings
    changed = build_index(get_embeddings(), force=True)
    print("Knowledge base indexed:", json.loads((config.CHROMA_DIR / MANIFEST).read_text(encoding="utf-8")))
