"""The complete retrieval pipeline: hybrid recall -> cross-encoder precision.

This is the one function downstream layers should call. It hides the
funnel's internals and returns citation-ready, precision-ranked chunks.
"""

from langchain_core.documents import Document

from app.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import hybrid_search
from app.retrieval.reranker import rerank


def retrieve(
    query: str,
    bm25_index: BM25Index,
    top_k: int | None = None,
    collection: str | None = None,
) -> list[tuple[Document, float]]:
    """Hybrid-retrieve a candidate pool, then rerank it. Returns
    (chunk, cross-encoder score) pairs, best first."""
    candidates = [
        doc
        for doc, _ in hybrid_search(
            query, bm25_index, top_n=settings.hybrid_top_n, collection=collection
        )
    ]
    return rerank(query, candidates, top_k=top_k)


def retrieve_with_rewrites(
    question: str,
    rephrasings: list[str],
    bm25_index: BM25Index,
    top_k: int | None = None,
    collection: str | None = None,
) -> list[tuple[Document, float]]:
    """Second pass after a rewrite: search with the original question AND each
    rephrasing, merge the candidate pools (a chunk found twice counts once), then
    rerank everything against the ORIGINAL question.

    Rephrasings only decide where to look. The scores the gate sees always
    measure how well a chunk answers what the user actually asked.
    """
    pool: dict[str, Document] = {}
    for query in [question, *rephrasings]:
        for doc, _ in hybrid_search(
            query, bm25_index, top_n=settings.hybrid_top_n, collection=collection
        ):
            pool.setdefault(doc.metadata["chunk_id"], doc)
    return rerank(question, list(pool.values()), top_k=top_k)
