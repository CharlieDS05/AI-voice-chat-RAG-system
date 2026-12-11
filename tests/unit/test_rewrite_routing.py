"""Routing after the gate: three routes, one rewrite at most, safe on odd scores.

Uses the configured defaults: threshold -5.0, rewrite floor -10.5.
"""

import math

import pytest

from app.config import Settings, settings
from app.graph import route


@pytest.fixture
def rewrite_on(monkeypatch):
    monkeypatch.setattr(settings, "rewrite_enabled", True)
    monkeypatch.setattr(settings, "refusal_threshold", -5.0)
    monkeypatch.setattr(settings, "rewrite_floor", -10.5)


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (+9.69, "generate"),  # strong evidence (benchmark)
        (-5.0, "generate"),  # exactly at the threshold answers, as before
        (-6.44, "rewrite"),  # hard-set false refusal, top of the band
        (-10.34, "rewrite"),  # hard-set false refusal, bottom of the band
        (-10.5, "rewrite"),  # floor is inclusive
        (-10.52, "refuse"),  # World Cup question: below the floor
        (-11.27, "refuse"),  # far off-topic
    ],
)
def test_first_pass_routes_by_measured_scores(rewrite_on, score, expected):
    assert route(score, attempts=0) == expected


def test_never_a_second_rewrite(rewrite_on):
    assert route(-6.44, attempts=1) == "refuse"
    assert route(+2.0, attempts=1) == "generate"  # a rescued question still answers


def test_switch_off_restores_the_old_two_routes(rewrite_on, monkeypatch):
    monkeypatch.setattr(settings, "rewrite_enabled", False)
    assert route(-6.44, attempts=0) == "refuse"
    assert route(-1.0, attempts=0) == "generate"


@pytest.mark.parametrize("score", [float("-inf"), math.nan])
def test_nothing_retrieved_or_broken_score_refuses(rewrite_on, score):
    assert route(score, attempts=0) == "refuse"


def test_floor_must_sit_below_the_threshold():
    with pytest.raises(ValueError, match="REWRITE_FLOOR"):
        Settings(_env_file=None, rewrite_floor=-5.0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, rewrite_max_variants=4)  # spec: at most 3


def test_default_floor_comes_from_the_largest_measured_lift():
    defaults = Settings(_env_file=None)
    assert defaults.rewrite_floor == -7.0
    # largest observed lift +1.81: a question starting below -6.81 was never rescued
    assert defaults.refusal_threshold - 1.81 > defaults.rewrite_floor - 0.5
