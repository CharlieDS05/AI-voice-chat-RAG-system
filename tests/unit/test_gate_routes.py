"""The CI gate's check that the rewrite route still triggers."""

from evaluation.gate import route_misses


def test_cases_expected_to_rewrite_must_have_rewritten():
    records = [
        {"id": "a", "expect_route": "rewrite", "attempts": 1},
        {"id": "b", "expect_route": "rewrite", "attempts": 0},
        {"id": "c", "attempts": 0},  # no expectation: ignored
    ]
    assert route_misses(records) == ["b"]


def test_old_records_without_attempts_count_as_misses():
    assert route_misses([{"id": "x", "expect_route": "rewrite"}]) == ["x"]
