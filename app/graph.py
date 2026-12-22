"""The RAG flow as an explicit LangGraph state machine.

    retrieve ──► gate ──► generate ──► END
                   │ ▲
                   │ └──── retrieve_rewrites ◄── rewrite   (near miss, once)
                   │                                │
                   └────► refuse ◄─────── (no usable rephrasings)

The gate makes refusal STRUCTURAL: if the best reranked evidence scores below
the threshold, the answering model is never invoked. A near miss gets ONE
rewrite: a small model proposes rephrasings, retrieval runs again, and the gate
re-scores the merged evidence against the ORIGINAL question. The model decides
where to look; the threshold alone decides whether to answer.
"""

import logging
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from openai import APIConnectionError, InternalServerError, RateLimitError

from app.config import settings
from app.generation.answer import generate_answer
from app.generation.rewrite import request_rephrasings
from app.retrieval.bm25 import BM25Index
from app.retrieval.pipeline import retrieve, retrieve_with_rewrites


class RAGState(TypedDict, total=False):
    question: str
    docs: list[Document]
    scores: list[float]
    top_score: float
    refused: bool
    answer: str
    sources: list[dict]
    provider: str
    attempts: int  # rewrites tried: 0 or 1
    rephrasings: list[str]
    # gate | rewrite_failed | gate_after_rewrite | model_unavailable
    refusal_reason: str
    first_top_score: float  # before any rewrite: what the gate saw on the first pass
    rewrite_tokens: int  # cost of the rewrite call


log = logging.getLogger(__name__)

Route = Literal["generate", "rewrite", "refuse"]


def should_refuse(top_score: float) -> bool:
    """The gate's decision: refuse when the best evidence scores below the threshold."""
    return not top_score >= settings.refusal_threshold  # NaN refuses too


def route(top_score: float, attempts: int) -> Route:
    """Where a question goes after the gate. The single place the limits live.

    - generate: the best evidence clears the threshold
    - rewrite:  a near miss (rewrite_floor <= score < threshold), rewriting is on,
                and no rewrite has been tried yet (max 1 rewrite per question)
    - refuse:   everything else, including -inf (nothing retrieved) and NaN
    """
    if top_score >= settings.refusal_threshold:
        return "generate"
    if settings.rewrite_enabled and attempts == 0 and top_score >= settings.rewrite_floor:
        return "rewrite"
    return "refuse"


def make_graph(bm25_index: BM25Index):
    """Build and compile the RAG graph around a ready BM25 index."""

    def _scored(results) -> RAGState:
        docs = [doc for doc, _ in results]
        scores = [score for _, score in results]
        return {
            "docs": docs,
            "scores": scores,
            "top_score": max(scores) if scores else float("-inf"),
        }

    def retrieve_node(state: RAGState) -> RAGState:
        scored = _scored(retrieve(state["question"], bm25_index))
        return {**scored, "attempts": 0, "first_top_score": scored["top_score"]}

    def gate(state: RAGState) -> str:
        return route(state["top_score"], state.get("attempts", 0))

    def rewrite_node(state: RAGState) -> RAGState:
        # attempts goes to 1 whatever happens, so route() can never send us back here
        result = request_rephrasings(state["question"], provider=state.get("provider"))
        return {
            "attempts": 1,
            "rephrasings": result.rephrasings or [],
            "rewrite_tokens": result.tokens,
        }

    def rewrite_check(state: RAGState) -> str:
        return "retrieve_rewrites" if state.get("rephrasings") else "refuse"

    def retrieve_rewrites_node(state: RAGState) -> RAGState:
        return _scored(retrieve_with_rewrites(state["question"], state["rephrasings"], bm25_index))

    def generate_node(state: RAGState) -> RAGState:
        # Always the ORIGINAL question: the rewrite only changed where we looked.
        try:
            result = generate_answer(
                state["question"], state["docs"], provider=state.get("provider")
            )
        except (RateLimitError, APIConnectionError, InternalServerError) as exc:
            # Transient only: rate limit, timeout (a kind of connection error) or a
            # provider outage. A limit was hit, so refuse clearly instead of failing
            # the request. Configuration errors (bad key 401, unknown model 404,
            # bad request 400) are NOT caught: they must fail loudly, not look busy.
            log.warning("answer model unavailable: %s: %s", type(exc).__name__, str(exc)[:200])
            return {
                "answer": settings.unavailable_message,
                "sources": [],
                "refused": True,
                "refusal_reason": "model_unavailable",
            }
        return {"answer": result.answer, "sources": result.sources, "refused": False}

    def refuse_node(state: RAGState) -> RAGState:
        if not state.get("attempts"):
            reason = "gate"
        elif not state.get("rephrasings"):
            reason = "rewrite_failed"
        else:
            reason = "gate_after_rewrite"
        return {
            "answer": settings.refusal_message,
            "sources": [],
            "refused": True,
            "refusal_reason": reason,
        }

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve_rewrites", retrieve_rewrites_node)
    graph.add_node("generate", generate_node)
    graph.add_node("refuse", refuse_node)

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve", gate, {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"}
    )
    graph.add_conditional_edges(
        "rewrite", rewrite_check, {"retrieve_rewrites": "retrieve_rewrites", "refuse": "refuse"}
    )
    # route() never returns "rewrite" once attempts == 1; mapping it to refuse
    # anyway means even a future bug there cannot create a loop.
    graph.add_conditional_edges(
        "retrieve_rewrites", gate, {"generate": "generate", "rewrite": "refuse", "refuse": "refuse"}
    )
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    return graph.compile()


def build_graph(bm25_index: BM25Index):
    """The graph the app serves: the agent (feature 2) when AGENT_ENABLED, otherwise
    the pipeline above. Both return the same keys (answer, refused, sources, docs,
    top_score, refusal_reason), so the API, the UI and the evaluation need no
    special cases."""
    if settings.agent_enabled:
        from app.agent.loop import make_agent_graph  # imported only when used

        return make_agent_graph(bm25_index)
    return make_graph(bm25_index)
