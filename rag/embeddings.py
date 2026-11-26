"""
Embedding + re-ranking models for the medical RAG pipeline.

Embedding:  abhinand/MedEmbed-small-v0.1
    bge-small-en-v1.5 fine-tuned on clinical notes / PubMed-derived medical
    retrieval data. 33 M params, 384-d, runs comfortably on a laptop CPU and
    understands lab/clinical vocabulary far better than general embedders.
    Fallback: BAAI/bge-small-en-v1.5.

Re-ranker:  ncbi/MedCPT-Cross-Encoder
    PubMedBERT cross-encoder from NCBI trained on PubMed search logs; scores
    (query, passage) pairs jointly → much better precision on the final
    top-k than vector similarity alone. Fallback: ms-marco-MiniLM-L-6-v2.
"""
import logging
import threading

from langchain_core.embeddings import Embeddings

from config import config

log = logging.getLogger(__name__)
_lock = threading.Lock()
_cache = {}

BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible wrapper with an optional query instruction."""

    def __init__(self, model_name, query_instruction="", device=None):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.query_instruction = query_instruction

    def embed_documents(self, texts):
        return self.model.encode(list(texts), batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode(self.query_instruction + text, normalize_embeddings=True).tolist()


def _instruction_for(name):
    ins = config.EMBED_QUERY_INSTRUCTION
    if ins == "auto":
        return BGE_INSTRUCTION if "bge" in name.lower() else ""
    return ins


def get_embeddings():
    with _lock:
        if "emb" not in _cache:
            last = None
            for name in (config.EMBED_MODEL, config.EMBED_FALLBACK):
                try:
                    _cache["emb"] = SentenceTransformerEmbeddings(name, _instruction_for(name))
                    log.info("Embedding model loaded: %s", name)
                    break
                except Exception as e:   # offline / not downloaded
                    last = e
                    log.warning("Could not load embedding model %s: %s", name, e)
            else:
                raise RuntimeError(f"No embedding model could be loaded: {last}")
        return _cache["emb"]


def get_reranker():
    """Returns a CrossEncoder or None (re-ranking is an optional precision boost)."""
    if not config.USE_RERANKER:
        return None
    with _lock:
        if "rerank" not in _cache:
            _cache["rerank"] = None
            from sentence_transformers import CrossEncoder
            for name in (config.RERANK_MODEL, config.RERANK_FALLBACK):
                try:
                    _cache["rerank"] = CrossEncoder(name, max_length=512)
                    log.info("Re-ranker loaded: %s", name)
                    break
                except Exception as e:
                    log.warning("Could not load re-ranker %s: %s", name, e)
        return _cache["rerank"]
