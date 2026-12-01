"""The live-metrics arithmetic, on hand-made runs (no LangSmith needed)."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from evaluation.live_metrics import group_of, percentile, summarize, to_markdown

T0 = datetime(2026, 12, 1, tzinfo=UTC)


def run(seconds, tags=(), refused=False, error=None, tokens=None, finished=True):
    return SimpleNamespace(
        tags=list(tags),
        start_time=T0,
        end_time=T0 + timedelta(seconds=seconds) if finished else None,
        error=error,
        outputs={"refused": refused},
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


def test_summarize_splits_answers_refusals_and_errors():
    runs = [
        run(1.5, ["ui"], tokens=1200),
        run(2.5, ["ui"], tokens=1400),
        run(0.3, ["ui"], refused=True),
        run(9.0, ["ui"], error="boom"),
        run(1.0, ["ui"], finished=False),  # still running: ignored
        run(1.0, ["api", "benchmark"]),
    ]
    s = summarize(runs)["visitors"]
    assert (s.questions, s.refused, s.errors) == (4, 1, 1)
    assert s.answer_seconds == [1.5, 2.5]
    assert s.refuse_seconds == [0.3]
    assert s.answer_tokens == [1200, 1400]
    assert summarize(runs)["benchmark"].questions == 1


def test_markdown_hides_p95_for_small_samples():
    table = to_markdown(summarize([run(1.0, ["ui"])]), days=7, versions={"abc123"})
    assert "| visitors | 1 | 0 (0%) | 0 | 1.00 s / n<20 |" in table
    assert "build abc123" in table
