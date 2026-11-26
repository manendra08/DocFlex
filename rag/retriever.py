"""
Hybrid medical retriever.

    query
      → medical synonym expansion (SGPT ⇄ ALT, FBS ⇄ fasting glucose …)
      → dense search   (MedEmbed vectors in ChromaDB, cosine)
      → sparse search  (BM25 — exact lab abbreviations & numbers)
      → Reciprocal Rank Fusion + disease-aware boost
      → cross-encoder re-rank (MedCPT)  → top-k chunks with citations

If the embedding model cannot be loaded (e.g. first run offline) the
retriever degrades to BM25-only instead of failing.
"""
import json
import logging
import threading

from langchain_core.documents import Document

from config import config
from rag.ingest import build_index, load_all_documents, CHUNKS
from rag.medical_terms import expand_query, guess_diseases, tokenize

log = logging.getLogger(__name__)
RRF_K = 60


class MedicalRetriever:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def __init__(self, embeddings=None, reranker="auto", persist_dir=None, kb_dir=None):
        from rank_bm25 import BM25Okapi
        self.persist_dir = persist_dir or config.CHROMA_DIR
        self.kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
        self.mode = "hybrid"
        self.store = None
        if embeddings is None:
            try:
                from rag.embeddings import get_embeddings
                embeddings = get_embeddings()
            except Exception as e:
                log.warning("Dense retrieval disabled (%s). Using BM25 only.", e)
                self.mode = "bm25"
        if embeddings is not None:
            from langchain_chroma import Chroma
            build_index(embeddings, self.persist_dir, self.kb_dir)
            self.store = Chroma(collection_name=config.CHROMA_COLLECTION, embedding_function=embeddings,
                                persist_directory=str(self.persist_dir),
                                collection_metadata={"hnsw:space": "cosine"})
            chunks = json.loads((self.persist_dir / CHUNKS).read_text(encoding="utf-8"))
            self.docs = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks]
        else:
            self.docs = load_all_documents(self.kb_dir)
        self.by_id = {d.metadata["chunk_id"]: d for d in self.docs}
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])
        if reranker == "auto":
            from rag.embeddings import get_reranker
            try:
                reranker = get_reranker()
            except Exception as e:
                log.warning("Re-ranker unavailable: %s", e)
                reranker = None
        self.reranker = reranker

    # ───────────────────────────────────────────────
    def _dense(self, q, k):
        if self.store is None:
            return []
        hits = self.store.similarity_search_with_score(q, k=k)
        return [h[0].metadata["chunk_id"] for h in hits]

    def _sparse(self, q, k):
        scores = self.bm25.get_scores(tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.docs[i].metadata["chunk_id"] for i in order if scores[i] > 0]

    def retrieve(self, query: str, diseases=None, k: int = None):
        k = k or config.FINAL_K
        expanded = expand_query(query)
        target = set(diseases or []) | set(guess_diseases(query))
        dense = self._dense(expanded, config.RETRIEVE_K)
        sparse = self._sparse(expanded, config.RETRIEVE_K)

        fused = {}
        for ranking in (dense, sparse):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        for cid in fused:
            d = self.by_id[cid].metadata.get("disease", "general")
            if target and d in target:
                fused[cid] += 0.004          # ≈ moving up a few ranks
        candidates = sorted(fused, key=fused.get, reverse=True)[: max(k * 3, 10)]

        scores = {cid: fused[cid] for cid in candidates}
        reranked = False
        if self.reranker is not None and candidates:
            try:
                pairs = [(query, self.by_id[c].page_content) for c in candidates]
                ce = self.reranker.predict(pairs)
                scores = {c: float(s) for c, s in zip(candidates, ce)}
                candidates = sorted(candidates, key=scores.get, reverse=True)
                reranked = True
            except Exception as e:
                log.warning("Re-ranking failed: %s", e)

        results = []
        for cid in candidates[:k]:
            d = self.by_id[cid]
            results.append({
                "id": cid,
                "text": d.page_content,
                "title": d.metadata.get("title"),
                "section": d.metadata.get("section"),
                "disease": d.metadata.get("disease"),
                "source": d.metadata.get("source"),
                "references": json.loads(d.metadata.get("references", "[]")),
                "score": round(scores[cid], 4),
                "reranked": reranked,
            })
        return results

    def info(self):
        return {"mode": self.mode, "chunks": len(self.docs),
                "reranker": bool(self.reranker), "embedding_model": config.EMBED_MODEL if self.store else None}


def format_context(chunks):
    """Numbered context block for the LLM prompt + a source list for the UI."""
    blocks, sources = [], []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] {c['text']}")
        refs = c.get("references") or []
        sources.append({"n": i, "title": c["title"], "section": c["section"], "file": c["source"],
                        "references": refs})
    return "\n\n".join(blocks), sources
