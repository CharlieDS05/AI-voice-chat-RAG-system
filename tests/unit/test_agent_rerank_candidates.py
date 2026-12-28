"""AGENT_RERANK_CANDIDATES: how many passages each agent search scores. It may change
what the agent sees first, never how the gate scores."""

import inspect

import pytest
from langchain_core.documents import Document

import app.agent.tools as tools
from app.agent.loop import make_agent_graph
from app.config import settings
from app.retrieval.pipeline import retrieve


def doc(i):
    meta = {"source": "a.pdf", "page": i, "chunk_id": f"a.pdf:p{i}:c{i}", "chunk_index": i}
    return Document(page_content=f"passage {i}", metadata=meta)


class Index:
    chunks = [doc(i) for i in range(1, 11)]


@pytest.fixture
def scored(monkeypatch):
    """Record how many passages the cross-encoder was given; it reverses their order."""
    calls = []

    def fake_hybrid(query, index, top_n=None):
        return [(d, 0.03) for d in Index.chunks[:top_n]]

    def fake_rerank(query, docs, top_k=None):
        calls.append(len(docs))
        return [(d, 5.0) for d in reversed(docs)][:top_k]

    monkeypatch.setattr(tools, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(tools, "rerank", fake_rerank)
    return calls


def run_search():
    box = tools.Toolbox(Index())
    return box, box.call("search", {"query": "incident response"})


@pytest.mark.parametrize(("candidates", "first_page"), [(10, 10), (5, 5)])
def test_only_that_many_passages_are_scored(monkeypatch, scored, candidates, first_page):
    monkeypatch.setattr(settings, "agent_rerank_candidates", candidates)
    box, result = run_search()
    assert scored == [candidates]
    assert len(result.content["results"]) == settings.agent_search_top_k
    assert result.content["results"][0]["page"] == first_page
    assert result.content["results"][0]["score"] == 5.0


def test_zero_skips_scoring_and_hides_the_meaningless_fusion_score(monkeypatch, scored):
    monkeypatch.setattr(settings, "agent_rerank_candidates", 0)
    box, result = run_search()
    assert scored == []
    assert [r["page"] for r in result.content["results"]] == [1, 2, 3]  # the fused order
    assert all("score" not in r for r in result.content["results"])
    assert len(box.pool) == 3  # the evidence still reaches the gate


def test_the_gate_still_uses_the_full_reranker():
    parameters = inspect.signature(make_agent_graph).parameters
    from app.retrieval.reranker import rerank

    assert parameters["rerank_fn"].default is rerank
    assert parameters["retrieve_fn"].default is tools.agent_retrieve


def test_mcp_clients_keep_the_fully_scored_search():
    from app.mcp_server import build_server

    assert inspect.signature(build_server).parameters["retrieve_fn"].default is retrieve
