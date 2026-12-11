"""The rewrite model's JSON is validated; anything off-contract means "refuse"."""

import pytest

from app.generation.rewrite import parse_rephrasings

Q = "Who decides how much danger from AI is acceptable?"


def test_valid_output_is_used():
    raw = '{"rephrasings": ["Who determines AI risk tolerance?", "risk tolerance AI RMF"]}'
    assert parse_rephrasings(raw, Q) == [
        "Who determines AI risk tolerance?",
        "risk tolerance AI RMF",
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "Sure! Here are some rephrasings: ...",  # not JSON
        '{"rephrasings": []}',  # empty list
        '{"rephrasings": "risk tolerance"}',  # string, not a list
        '{"queries": ["risk tolerance"]}',  # wrong key
        '{"rephrasings": ["risk tolerance"], "note": "x"}',  # extra key
        '{"rephrasings": ["a", "b", "c", "d"]}',  # more than 3
        '{"rephrasings": ["ok"]}',  # too short to be a search
        '{"rephrasings": ["' + "x" * 301 + '"]}',  # too long
        "",
    ],
)
def test_off_contract_output_falls_back(raw):
    assert parse_rephrasings(raw, Q) is None


def test_repeats_of_the_question_or_each_other_are_dropped():
    raw = '{"rephrasings": ["' + Q.upper() + '", "AI risk tolerance", "ai risk tolerance"]}'
    assert parse_rephrasings(raw, Q) == ["AI risk tolerance"]


def test_only_repeats_means_no_rewrite():
    assert parse_rephrasings('{"rephrasings": ["' + Q + '"]}', Q) is None


def test_limit_caps_the_variants():
    raw = '{"rephrasings": ["first variant", "second variant", "third variant"]}'
    assert parse_rephrasings(raw, Q, limit=2) == ["first variant", "second variant"]
