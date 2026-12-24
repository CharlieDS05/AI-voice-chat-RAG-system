"""Wiring the agent in (feature 2, step 6): the switch, the startup check, and the
evaluation's agent mode with its pacing and metrics. No models, no vector store."""

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

import evaluation.run_eval as run_eval
from app.config import Settings, settings
from app.graph import build_graph


class FakeIndex:
    chunks = [
        Document(
            page_content="text",
            metadata={"source": "a.pdf", "page": 1, "chunk_index": 0, "chunk_id": "a.pdf:p1:c0"},
        )
    ]


def node_names(graph) -> set[str]:
    return set(graph.get_graph().nodes)


# --- the switch -----------------------------------------------------------------------


def test_the_pipeline_is_served_by_default(monkeypatch):
    monkeypatch.setattr(settings, "agent_enabled", False)
    nodes = node_names(build_graph(FakeIndex()))
    assert {"retrieve", "rewrite", "generate"} <= nodes and "tools" not in nodes


def test_agent_enabled_serves_the_agent(monkeypatch):
    monkeypatch.setattr(settings, "agent_enabled", True)
    nodes = node_names(build_graph(FakeIndex()))
    assert {"agent", "tools", "gate", "check_citations"} <= nodes


def test_the_agent_cannot_be_enabled_without_a_hosted_key():
    with pytest.raises(ValidationError, match="HOSTED_API_KEY"):
        Settings(agent_enabled=True, hosted_api_key="")
    assert Settings(agent_enabled=True, hosted_api_key="test-key").agent_enabled


# --- the evaluation's agent mode ----------------------------------------------------------


def agent_state(answer="Yes [source: a.pdf, p.1].", reason="", **extra):
    return {
        "answer": answer,
        "refused": bool(reason),
        "refusal_reason": reason,
        "top_score": 1.5,
        "sources": [{"source": "a.pdf", "page": 1}],
        "docs": FakeIndex.chunks,
        "tool_calls": 3,
        "model_calls": 4,
        "agent_tokens": 3449,
        "stop_reason": "done",
        "trajectory": ['search("pii")', "read_page(a.pdf, p.1)"],
        "selected_ids": ["a.pdf:p1:c0"],
        **extra,
    }


class Graph:
    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, state):
        return self.replies.pop(0)


CASES = [
    {"id": f"c{i}", "question": "q", "answerable": True, "expected_pages": [1]} for i in range(3)
]


@pytest.fixture
def harness(monkeypatch):
    waits = []
    monkeypatch.setattr(run_eval, "build_bm25_index", lambda: None)
    monkeypatch.setattr(run_eval.time, "sleep", waits.append)

    def run(replies, questions=None, **kwargs):
        graph = Graph(replies)
        monkeypatch.setattr(run_eval, "make_agent_graph", lambda index: graph)
        monkeypatch.setattr(run_eval, "make_graph", lambda index: pytest.fail("pipeline used"))
        cases = CASES[: questions or len(replies)]
        return run_eval.run_system(cases, **kwargs), waits

    return run


def test_agent_mode_records_what_the_agent_did(harness):
    records, _ = harness([agent_state()], agent=True)
    rec = records[0]
    assert rec["mode"] == "agent" and rec["outcome"] == "answered"
    assert rec["tool_calls"] == 3 and rec["agent_tokens"] == 3449
    assert rec["steps"] == 7  # 4 model calls + 3 tool calls
    assert rec["stop_reason"] == "done" and rec["selected_ids"] == ["a.pdf:p1:c0"]
    assert rec["first_top_score"] is None  # no "first pass" for the agent


def test_agent_questions_are_paced(harness):
    _, waits = harness([agent_state()] * 3, agent=True, pause=60)
    assert waits == [60, 60]  # between questions, not before the first


def test_an_unavailable_model_is_retried_after_a_full_pause(harness):
    busy = agent_state(answer=settings.unavailable_message, reason="model_unavailable")
    records, waits = harness([busy, agent_state()], questions=1, agent=True, pause=60)
    assert len(records) == 1 and records[0]["outcome"] == "answered"
    assert waits == [60]  # max(RETRY_WAIT_S, pause): a 20 s wait would hit the same minute


def test_agent_metrics():
    def rec(tools, tokens, reason="", stop=""):
        return {
            "mode": "agent",
            "outcome": "gate" if reason else "answered",
            "tool_calls": tools,
            "agent_tokens": tokens,
            "refusal_reason": reason,
            "stop_reason": stop or reason or "done",
        }

    records = [
        rec(2, 2500, stop="limit_tool_calls"),  # AGENT_ON_LIMIT=gate: searched out, answered
        rec(5, 6300, "limit_tokens"),
        rec(3, 3400, "citation_outside_gate"),
        rec(1, 900, "agent_error"),
    ]
    assert run_eval.agent_metrics(records) == {
        "avg_tool_calls": 2.75,
        "max_tool_calls": 5,
        "avg_agent_tokens": 3275,
        "max_agent_tokens": 6300,
        "loop_limit_hits": 2,
        "answered_after_limit": 1,
        "agent_errors": 1,
        "citation_refusals": 1,
    }
    assert run_eval.agent_metrics([{"mode": "pipeline", "outcome": "answered"}]) == {}


def test_rewrite_recovery_is_not_computed_for_agent_records():
    records = [
        {
            "answerable": True,
            "outcome": "answered",
            "first_top_score": None,
            "attempts": 0,
            "steps": 7,
            "rewrite_tokens": 0,
            "seconds": 5.0,
        }
    ]
    metrics = run_eval.agentic_metrics(records)
    assert metrics["first_pass_refusals"] == 0 and metrics["recovery_rate"] is None


def test_the_category_table_shows_tool_calls_only_for_the_agent():
    base = {
        "answerable": True,
        "outcome": "answered",
        "retrieved_pages": [1],
        "expected_pages": [1],
    }
    agent = [{**base, "category": "synonym", "mode": "agent", "tool_calls": 3}]
    pipeline = [{**base, "category": "synonym", "mode": "pipeline"}]
    assert run_eval.category_breakdown(agent)["synonym"]["tools"] == 3.0
    assert run_eval.category_breakdown(pipeline)["synonym"]["tools"] is None
    assert "tools" in run_eval.format_breakdown(run_eval.category_breakdown(agent))
