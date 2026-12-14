"""The rewrite feature's metrics, on hand-made records (no models)."""

from app.config import settings
from evaluation.run_eval import agentic_metrics


def rec(answerable, outcome, first, attempts=0, rephrased=False, tokens=0):
    return {
        "answerable": answerable,
        "outcome": outcome,
        "first_top_score": first,
        "attempts": attempts,
        "steps": 2 + attempts + (1 if rephrased else 0),
        "rewrite_tokens": tokens,
        "seconds": 1.0,
    }


def test_metrics_separate_safety_from_recovery(monkeypatch):
    monkeypatch.setattr(settings, "refusal_threshold", -5.0)
    records = [
        rec(True, "answered", +4.0),  # answered directly
        rec(True, "answered", -7.0, attempts=1, rephrased=True, tokens=200),  # rescued
        rec(True, "gate", -8.0, attempts=1, rephrased=True, tokens=180),  # not rescued
        rec(True, "declined", -2.0),  # model declined an answerable question
        rec(False, "gate", -11.0),  # off-topic, gate
        rec(False, "declined", -1.0),  # adjacent, model
    ]
    m = agentic_metrics(records)
    assert m["decline_rate"] == 1.0
    assert m["answer_rate"] == 0.5  # 2 of 4
    assert (m["recovered"], m["first_pass_refusals"], m["recovery_rate"]) == (1, 2, 0.5)
    assert m["rewrite_rate"] == round(2 / 6, 3)
    assert m["rewrite_tokens"] == 380
    assert m["avg_steps"] == round((2 + 4 + 4 + 2 + 2 + 2) / 6, 2)


def test_an_answered_unanswerable_question_breaks_safety():
    m = agentic_metrics([rec(False, "answered", +3.0), rec(False, "gate", -11.0)])
    assert m["decline_rate"] == 0.5


def test_old_records_without_outcomes_add_nothing():
    assert agentic_metrics([{"answerable": True}]) == {}


def test_unanswered_cases_are_counted_and_left_out_of_the_rates():
    records = [
        rec(False, "gate", -11.0),
        rec(True, "answered", +3.0),
        rec(True, "unavailable", +2.0),
    ]
    m = agentic_metrics(records)
    assert m["unavailable"] == 1
    assert m["answer_rate"] == 1.0  # the unanswered case doesn't count as a failure
