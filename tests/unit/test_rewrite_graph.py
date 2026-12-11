"""The rewrite route, end to end through the graph, with every model stubbed.

Checks the trajectory LangSmith will show, that the gate re-scores against the
original question, that generation gets the original question, and that every
failure path refuses without calling the answering model.
"""

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document

import app.graph as graph_module
from app.config import settings
from app.generation.rewrite import RewriteResult

QUESTION = "Who decides how much danger from AI is acceptable?"
DOC = Document(page_content="stub", metadata={"source": "a.pdf", "page": 12, "chunk_id": "c12"})


class Steps(BaseCallbackHandler):
    def __init__(self):
        self.names = []

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        if parent_run_id is not None:
            self.names.append(kwargs.get("name") or (serialized or {}).get("name"))


@pytest.fixture
def wired(monkeypatch):
    """Stub retrieval and models; record what each one was called with."""
    monkeypatch.setattr(settings, "rewrite_enabled", True)
    monkeypatch.setattr(settings, "refusal_threshold", -5.0)
    monkeypatch.setattr(settings, "rewrite_floor", -10.5)
    calls = {"rewrite": [], "second_pass": [], "generate": []}

    def setup(first_score, rephrasings, second_score=None):
        monkeypatch.setattr(graph_module, "retrieve", lambda q, index: [(DOC, first_score)])

        def fake_rewrite(question, provider=None):
            calls["rewrite"].append(question)
            return RewriteResult(rephrasings, tokens=180)

        def fake_second_pass(question, found, index):
            calls["second_pass"].append((question, found))
            return [(DOC, second_score)]

        def fake_generate(question, docs, provider=None):
            calls["generate"].append(question)

            class Answer:
                answer = "Leadership sets risk tolerance [source: a.pdf, p.12]."
                sources = [DOC.metadata]

            return Answer()

        monkeypatch.setattr(graph_module, "request_rephrasings", fake_rewrite)
        monkeypatch.setattr(graph_module, "retrieve_with_rewrites", fake_second_pass)
        monkeypatch.setattr(graph_module, "generate_answer", fake_generate)
        steps = Steps()
        state = graph_module.make_graph(bm25_index=None).invoke(
            {"question": QUESTION}, config={"callbacks": [steps]}
        )
        return state, steps.names, calls

    return setup


def test_rescued_question_is_answered(wired):
    state, steps, calls = wired(-7.2, ["AI risk tolerance"], second_score=+1.8)
    assert steps == [
        "retrieve",
        "gate",
        "rewrite",
        "rewrite_check",
        "retrieve_rewrites",
        "gate",
        "generate",
    ]
    assert not state["refused"] and state["attempts"] == 1
    assert state["first_top_score"] == -7.2 and state["top_score"] == 1.8  # the lift
    assert state["rewrite_tokens"] == 180
    assert calls["second_pass"] == [(QUESTION, ["AI risk tolerance"])]  # original + rephrasing
    assert calls["generate"] == [QUESTION]  # never the rephrasing


def test_still_weak_after_rewrite_refuses_without_a_second_rewrite(wired):
    state, steps, calls = wired(-7.2, ["AI risk tolerance"], second_score=-6.0)
    assert state["refused"] and state["refusal_reason"] == "gate_after_rewrite"
    assert len(calls["rewrite"]) == 1 and len(calls["second_pass"]) == 1
    assert calls["generate"] == []
    assert steps[-1] == "refuse"


def test_failed_rewrite_refuses_without_searching_again(wired):
    state, steps, calls = wired(-7.2, None)
    assert state["refused"] and state["refusal_reason"] == "rewrite_failed"
    assert calls["second_pass"] == [] and calls["generate"] == []
    assert "retrieve_rewrites" not in steps


def test_far_off_topic_skips_the_rewrite(wired):
    state, steps, calls = wired(-11.2, ["unused"])
    assert state["refused"] and state["refusal_reason"] == "gate"
    assert calls["rewrite"] == [] and steps == ["retrieve", "gate", "refuse"]


def test_strong_evidence_answers_directly(wired):
    state, steps, calls = wired(+9.4, ["unused"])
    assert not state["refused"] and calls["rewrite"] == []
    assert steps == ["retrieve", "gate", "generate"]


def test_switch_off_means_no_rewrite(wired, monkeypatch):
    monkeypatch.setattr(settings, "rewrite_enabled", False)
    state, _, calls = wired(-7.2, ["unused"])
    assert state["refused"] and state["refusal_reason"] == "gate" and calls["rewrite"] == []


def _error(cls):
    """An SDK exception without its constructor, which needs a real HTTP request."""

    class Stub(cls):
        def __init__(self):
            Exception.__init__(self, cls.__name__)

    return Stub()


@pytest.mark.parametrize("kind", ["RateLimitError", "APITimeoutError", "InternalServerError"])
def test_unreachable_answer_model_refuses_clearly(monkeypatch, kind):
    import openai

    monkeypatch.setattr(graph_module, "retrieve", lambda q, index: [(DOC, +9.4)])

    def model_down(*args, **kwargs):
        raise _error(getattr(openai, kind))

    monkeypatch.setattr(graph_module, "generate_answer", model_down)
    state = graph_module.make_graph(bm25_index=None).invoke({"question": QUESTION})
    assert state["refused"] and state["refusal_reason"] == "model_unavailable"
    assert state["answer"] == settings.unavailable_message


@pytest.mark.parametrize("kind", ["AuthenticationError", "NotFoundError", "BadRequestError"])
def test_configuration_errors_are_not_disguised_as_busy(monkeypatch, kind):
    import openai

    monkeypatch.setattr(graph_module, "retrieve", lambda q, index: [(DOC, +9.4)])

    def misconfigured(*args, **kwargs):
        raise _error(getattr(openai, kind))

    monkeypatch.setattr(graph_module, "generate_answer", misconfigured)
    with pytest.raises(getattr(openai, kind)):
        graph_module.make_graph(bm25_index=None).invoke({"question": QUESTION})
