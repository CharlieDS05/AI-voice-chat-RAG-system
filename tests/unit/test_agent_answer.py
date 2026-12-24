"""The end of the agent's graph (feature 2, step 5): gate, answer, citation check.

The safety rules, tested without a model: the gate scores against the ORIGINAL
question; only chunks that pass reach the answer; an answer citing a page it
wasn't shown is refused; every limit and failure ends in a clear refusal.
"""

import json
from types import SimpleNamespace

import openai
import pytest
from langchain_core.documents import Document

from app.agent.answer import choose_context, citations_outside, cited_locations
from app.agent.loop import make_agent_graph, route_after_check, route_after_gate
from app.config import settings

QUESTION = "Does training an AI on PII change how urgently its risks should be handled?"


def chunk(page: int, index: int, text: str = "text") -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "corpus.pdf",
            "page": page,
            "chunk_index": index,
            "chunk_id": f"corpus.pdf:p{page}:c{index}",
        },
    )


A, B, C, D = chunk(13, 33), chunk(13, 34), chunk(18, 49), chunk(36, 104)


def ids(scored):
    return [doc.metadata["chunk_id"] for doc, _ in scored]


# --- choose_context: which chunks the answer step may see -----------------------------


def test_per_chunk_shows_only_chunks_that_pass_on_their_own():
    scored = [(A, 2.0), (B, -6.0), (C, -4.9), (D, -9.0)]
    chosen = choose_context(scored, [], "per_chunk", threshold=-5.0, limit=6)
    assert ids(chosen) == ["corpus.pdf:p13:c33", "corpus.pdf:p18:c49"]


def test_the_agents_picks_go_first_then_the_rest_by_score():
    scored = [(A, 4.0), (B, 1.0), (C, 3.0), (D, 2.0)]
    chosen = choose_context(scored, ["corpus.pdf:p13:c34"], "per_chunk", -5.0, limit=3)
    assert ids(chosen) == ["corpus.pdf:p13:c34", "corpus.pdf:p13:c33", "corpus.pdf:p18:c49"]


def test_a_pick_that_fails_the_gate_is_not_shown_in_per_chunk_mode():
    scored = [(A, 2.0), (B, -7.0)]
    chosen = choose_context(scored, ["corpus.pdf:p13:c34"], "per_chunk", -5.0, limit=6)
    assert ids(chosen) == ["corpus.pdf:p13:c33"]


def test_top_score_mode_lets_low_scoring_picks_ride_along_with_a_passing_chunk():
    scored = [(A, 2.0), (B, -7.0), (D, -9.0)]
    chosen = choose_context(scored, ["corpus.pdf:p13:c34"], "top_score", -5.0, limit=2)
    assert ids(chosen) == ["corpus.pdf:p13:c34", "corpus.pdf:p13:c33"]


@pytest.mark.parametrize("mode", ["per_chunk", "top_score"])
def test_nothing_is_shown_when_no_chunk_passes(mode):
    scored = [(A, -5.01), (B, -9.0)]
    assert choose_context(scored, ["corpus.pdf:p13:c33"], mode, -5.0, limit=6) == []
    assert choose_context([], [], mode, -5.0, limit=6) == []
    assert choose_context([(A, float("nan"))], [], mode, -5.0, limit=6) == []  # NaN refuses


# --- the citation check ---------------------------------------------------------------


def test_cited_locations():
    answer = (
        "Yes [source: corpus.pdf, p.13]. Also [source: corpus.pdf, p. 36] [source: x.pdf, p.2]."
    )
    assert cited_locations(answer) == {("corpus.pdf", 13), ("corpus.pdf", 36), ("x.pdf", 2)}


def test_citations_outside_the_shown_pages():
    shown = [A, C]  # pages 13 and 18
    assert citations_outside("Ok [source: corpus.pdf, p.13].", shown) == set()
    assert citations_outside("Hmm [source: corpus.pdf, p.40].", shown) == {("corpus.pdf", 40)}
    assert citations_outside("No citation at all.", shown) == set()


# --- the whole graph ------------------------------------------------------------------


class FakeIndex:
    chunks = [A, B, C, D]


def fake_retrieve(query, index, top_k=None):
    return [(doc, 1.0) for doc in index.chunks][:top_k]


def tool_call(name, arguments, call_id="c1"):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments))
    )


def reply(*calls, content=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=list(calls)))],
        usage=SimpleNamespace(prompt_tokens=400, completion_tokens=40, prompt_tokens_details=None),
    )


class ScriptedModel:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def stub_error(cls):
    class Stub(cls):
        def __init__(self):
            Exception.__init__(self, cls.__name__)
            self.code = None

    return Stub()


SEARCH_THEN_DONE = (
    reply(tool_call("search", {"query": "personally identifiable information"})),
    reply(content="DONE corpus.pdf:p13:c33"),
)


class Recorder:
    """A reranker and an answer step that record what they were given."""

    def __init__(self, scores, answer="Yes [source: corpus.pdf, p.13].", fail=None):
        self.scores, self.answer, self.fail = scores, answer, fail
        self.reranked = None
        self.answered = None

    def rerank(self, query, docs, top_k=None):
        self.reranked = (query, [d.metadata["chunk_id"] for d in docs])
        scored = [(d, self.scores[d.metadata["chunk_id"]]) for d in docs]
        return sorted(scored, key=lambda p: p[1], reverse=True)[:top_k]

    def answer_fn(self, question, docs, provider=None):
        if self.fail:
            raise self.fail
        self.answered = (question, [d.metadata["chunk_id"] for d in docs])
        sources = [{"source": d.metadata["source"], "page": d.metadata["page"]} for d in docs]
        return SimpleNamespace(answer=self.answer, sources=sources)


def run(model, recorder, provider=None):
    graph = make_agent_graph(
        FakeIndex(),
        client=model,
        retrieve_fn=fake_retrieve,
        rerank_fn=recorder.rerank,
        answer_fn=recorder.answer_fn,
    )
    question = {"question": QUESTION, **({"provider": provider} if provider else {})}
    return graph.invoke(question)


SCORES = {
    "corpus.pdf:p13:c33": 1.5,  # passes
    "corpus.pdf:p13:c34": -6.2,
    "corpus.pdf:p18:c49": -4.0,  # passes
    "corpus.pdf:p36:c104": -8.0,
}


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.setattr(settings, "agent_gate_mode", "per_chunk")
    monkeypatch.setattr(settings, "agent_max_context_chunks", 6)
    monkeypatch.setattr(settings, "agent_max_tool_calls", 5)


def test_answers_from_gated_chunks_for_the_original_question():
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(*SEARCH_THEN_DONE), recorder, provider="hosted")

    query, pooled = recorder.reranked
    assert query == QUESTION  # scored against the user's words, not the agent's search
    assert len(pooled) == 3  # the whole pool (top_k=3 per search)
    assert recorder.answered == (QUESTION, ["corpus.pdf:p13:c33", "corpus.pdf:p18:c49"])
    assert state["refused"] is False and state["refusal_reason"] == ""
    assert state["answer"] == "Yes [source: corpus.pdf, p.13]."
    assert state["top_score"] == 1.5
    assert state["scores"] == [1.5, -4.0]
    assert [s["page"] for s in state["sources"]] == [13, 18]


def test_nothing_passes_the_gate_so_it_refuses_without_calling_the_answer_model():
    recorder = Recorder({k: -7.0 for k in SCORES})
    state = run(ScriptedModel(*SEARCH_THEN_DONE), recorder)
    assert recorder.answered is None
    assert state["refused"] is True and state["refusal_reason"] == "gate"
    assert state["answer"] == settings.refusal_message
    assert state["top_score"] == -7.0


def test_an_answer_citing_a_page_it_was_not_shown_is_refused():
    recorder = Recorder(SCORES, answer="Yes [source: corpus.pdf, p.36].")  # p.36 failed the gate
    state = run(ScriptedModel(*SEARCH_THEN_DONE), recorder)
    assert state["refused"] is True
    assert state["refusal_reason"] == "citation_outside_gate"
    assert state["answer"] == settings.refusal_message


def test_the_models_own_refusal_sentence_passes_through_as_a_decline():
    recorder = Recorder(SCORES, answer=settings.refusal_message)
    state = run(ScriptedModel(*SEARCH_THEN_DONE), recorder)
    assert state["refused"] is False  # the second layer: counted as 'declined' in metrics
    assert state["answer"] == settings.refusal_message


@pytest.mark.parametrize(
    ("turns", "reason"),
    [
        ((stub_error(openai.RateLimitError),), "model_unavailable"),
        ((stub_error(openai.APITimeoutError),), "model_unavailable"),
        (
            tuple(
                reply(tool_call("search", {"query": f"risk number {i}"}, f"c{i}")) for i in range(6)
            ),
            "limit_tool_calls",  # the final reply ignored tool_choice="none"
        ),
    ],
)
def test_loop_failures_refuse_before_any_scoring(monkeypatch, turns, reason):
    # with AGENT_ON_LIMIT=gate a spent budget is judged instead: test_agent_on_limit.py
    monkeypatch.setattr(settings, "agent_on_limit", "refuse")
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(*turns), recorder)
    assert recorder.reranked is None and recorder.answered is None
    assert state["refused"] is True and state["refusal_reason"] == reason
    expected = (
        settings.unavailable_message
        if reason == "model_unavailable"
        else settings.agent_limit_message
    )
    assert state["answer"] == expected


def test_an_unreachable_answer_model_gives_the_busy_message():
    recorder = Recorder(SCORES, fail=stub_error(openai.RateLimitError))
    state = run(ScriptedModel(*SEARCH_THEN_DONE), recorder)
    assert state["refused"] is True and state["refusal_reason"] == "model_unavailable"
    assert state["answer"] == settings.unavailable_message


def test_a_configuration_error_in_the_answer_step_fails_loudly():
    recorder = Recorder(SCORES, fail=stub_error(openai.AuthenticationError))
    with pytest.raises(openai.AuthenticationError):
        run(ScriptedModel(*SEARCH_THEN_DONE), recorder)


def test_an_empty_pool_refuses_at_the_gate():
    recorder = Recorder(SCORES)
    state = run(ScriptedModel(reply(content="DONE")), recorder)
    assert recorder.answered is None
    assert state["refusal_reason"] == "gate" and state["top_score"] == float("-inf")


def test_routes_after_the_loop():
    assert route_after_gate({"docs": [A]}) == "generate"
    assert route_after_gate({"docs": []}) == "refuse"
    assert route_after_check({"refusal_reason": ""}) == "__end__"
    assert route_after_check({"refusal_reason": "citation_outside_gate"}) == "refuse"
