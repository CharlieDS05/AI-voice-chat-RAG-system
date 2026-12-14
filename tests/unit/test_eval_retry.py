"""The evaluation runner waits out an unavailable answer model instead of crashing."""

import evaluation.run_eval as run_eval
from app.config import settings

UNAVAILABLE = {
    "answer": settings.unavailable_message,
    "refused": True,
    "refusal_reason": "model_unavailable",
    "top_score": 9.0,
    "sources": [],
}
ANSWERED = {
    "answer": "Yes [source: a.pdf, p.1].",
    "refused": False,
    "top_score": 9.0,
    "sources": [{"source": "a.pdf", "page": 1}],
}


class Graph:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, state):
        self.calls += 1
        return self.replies.pop(0)


CASE = {"id": "c", "question": "q", "answerable": True, "expected_pages": [1]}


def run_with(monkeypatch, replies):
    graph = Graph(replies)
    waits = []
    monkeypatch.setattr(run_eval, "make_graph", lambda index: graph)
    monkeypatch.setattr(run_eval, "build_bm25_index", lambda: None)
    monkeypatch.setattr(run_eval.time, "sleep", waits.append)
    return run_eval.run_system([CASE]), graph.calls, waits


def test_a_busy_model_is_retried_until_it_answers(monkeypatch):
    records, calls, waits = run_with(monkeypatch, [UNAVAILABLE, UNAVAILABLE, ANSWERED])
    assert calls == 3 and waits == [run_eval.RETRY_WAIT_S] * 2
    assert records[0]["outcome"] == "answered"


def test_retries_are_capped(monkeypatch):
    replies = [UNAVAILABLE] * (run_eval.UNAVAILABLE_RETRIES + 1)
    records, calls, _ = run_with(monkeypatch, replies)
    assert calls == run_eval.UNAVAILABLE_RETRIES + 1
    assert records[0]["outcome"] == "unavailable"
