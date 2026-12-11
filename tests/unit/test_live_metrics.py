"""The live-metrics arithmetic, on hand-made runs (no LangSmith needed)."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from app.config import settings
from app.generation.llm import TRUNCATION_NOTE
from evaluation.live_metrics import group_of, outcome, percentile, summarize, to_markdown

T0 = datetime(2026, 12, 1, tzinfo=UTC)
CITED = "Answer [source: corpus.pdf, p.9]."


def run(seconds, tags=(), refused=False, answer=CITED, error=None, tokens=None, finished=True):
    return SimpleNamespace(
        tags=list(tags),
        start_time=T0,
        end_time=T0 + timedelta(seconds=seconds) if finished else None,
        error=error,
        outputs={"refused": refused, "answer": answer},
        total_tokens=tokens,
    )


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile([3.0], 95) == 3.0


def test_traffic_groups():
    assert group_of(["api", "benchmark"]) == "benchmark"
    assert group_of(["api", "smoke-test"]) == "smoke-test"
    assert group_of(["ui"]) == "visitors"
    assert group_of(None) == "visitors"


def test_outcomes_tell_the_two_refusal_layers_apart():
    assert outcome(True, settings.refusal_message) == "gate"
    assert outcome(False, settings.refusal_message) == "declined"
    assert outcome(False, f"Partial [source\n\n{TRUNCATION_NOTE}") == "truncated"
    assert outcome(False, TRUNCATION_NOTE) == "truncated"  # cut off before any text
    assert outcome(False, CITED) == "answered"


def test_summarize_splits_outcomes_and_errors():
    runs = [
        run(1.5, ["ui"], tokens=1200),
        run(2.5, ["ui"], tokens=1400),
        run(0.3, ["ui"], refused=True, answer=settings.refusal_message),
        run(1.8, ["ui"], answer=settings.refusal_message),
        run(3.0, ["ui"], answer=TRUNCATION_NOTE),
        run(9.0, ["ui"], error="boom"),
        run(1.0, ["ui"], finished=False),  # still running: ignored
        run(1.0, ["api", "benchmark"]),
    ]
    s = summarize(runs)["visitors"]
    assert (s.questions, s.refused, s.declined, s.truncated, s.errors) == (6, 1, 1, 1, 1)
    assert s.answer_seconds == [1.5, 2.5]
    assert s.refuse_seconds == [0.3]
    assert s.answer_tokens == [1200, 1400]
    assert summarize(runs)["benchmark"].questions == 1


def test_markdown_hides_p95_for_small_samples():
    table = to_markdown(summarize([run(1.0, ["ui"])]), days=7, versions={"abc123"})
    assert "| visitors | 1 | 0 (0%) | 0 (0%) | 0 (0%) | 0 | 1.00 s / n<20 |" in table
    assert "build abc123" in table


def test_unavailable_model_is_an_error_not_a_refusal():
    assert outcome(True, settings.unavailable_message) == "unavailable"
    s = summarize([run(30.0, ["ui"], refused=True, answer=settings.unavailable_message)])
    assert (s["visitors"].errors, s["visitors"].refused) == (1, 0)
