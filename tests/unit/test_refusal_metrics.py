"""refusal_accuracy counts both refusal layers (gate and model decline)."""

from app.config import settings
from evaluation.run_eval import deterministic_metrics


def rec(answerable, outcome, refused, answer="Yes [source: a.pdf, p.1]."):
    return {
        "answerable": answerable,
        "outcome": outcome,
        "refused": refused,
        "answer": answer,
        "retrieved_pages": [1],
        "expected_pages": [1],
        "first_top_score": 0.0,
        "attempts": 0,
        "steps": 2,
        "rewrite_tokens": 0,
        "seconds": 1.0,
    }


def test_a_model_decline_is_a_correct_refusal_for_an_unanswerable_question():
    records = [
        rec(True, "answered", False),
        rec(False, "gate", True, settings.refusal_message),
        rec(False, "declined", False, settings.refusal_message),  # the CI decline cases
    ]
    m = deterministic_metrics(records)
    assert m["refusal_accuracy"] == 1.0 and m["false_refusals"] == 0


def test_a_model_decline_on_an_answerable_question_is_a_false_refusal():
    records = [rec(True, "declined", False, settings.refusal_message), rec(True, "answered", False)]
    m = deterministic_metrics(records)
    assert m["false_refusals"] == 1 and m["refusal_accuracy"] == 0.5
    assert m["citation_presence"] == 1.0  # the decline is not an uncited answer
