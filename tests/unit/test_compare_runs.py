"""Comparing two evaluation runs question by question (feature 2, step 7)."""

from evaluation.compare_runs import classify, compare, report


def rec(qid, outcome, answerable=True, category="synonym", **extra):
    return {
        "id": qid,
        "outcome": outcome,
        "answerable": answerable,
        "category": category,
        "expected_pages": [13] if answerable else [],
        "answer": extra.pop("answer", ""),
        **extra,
    }


def test_classify():
    assert classify(rec("a", "declined"), rec("a", "answered")) == "recovered"
    assert classify(rec("a", "answered"), rec("a", "gate")) == "lost"
    assert classify(rec("a", "answered"), rec("a", "answered")) is None
    assert classify(rec("a", "gate"), rec("a", "declined")) is None  # refused both times
    # an unanswerable question that gets answered is a safety break, the worst outcome
    assert classify(rec("u", "declined", False), rec("u", "answered", False)) == "safety"
    assert classify(rec("u", "answered", False), rec("u", "declined", False)) is None
    assert classify(rec("a", "unavailable"), rec("a", "answered")) == "unavailable"


BASE = [
    rec("pii", "declined"),
    rec("tevv", "answered"),
    rec("hiring", "declined", answerable=False, category="unanswerable-related"),
    rec("roadmap", "declined", answerable=False, category="unanswerable-related"),
]
CAND = [
    rec(
        "pii",
        "answered",
        answer="Yes [source: corpus.pdf, p.13].",
        mode="agent",
        tool_calls=3,
        trajectory=['search("pii")', "read_page(corpus.pdf, p.13)"],
    ),
    rec("tevv", "gate", refusal_reason="gate", mode="agent", tool_calls=5),
    rec(
        "hiring",
        "answered",
        answerable=False,
        category="unanswerable-related",
        mode="agent",
        tool_calls=4,
        answer="[source: corpus.pdf, p.38]",
    ),
    rec("roadmap", "declined", answerable=False, category="unanswerable-related"),
]


def test_compare_finds_every_kind_of_change():
    changes = compare(BASE, CAND)["changes"]
    assert [c["id"] for c in changes["recovered"]] == ["pii"]
    assert [c["id"] for c in changes["lost"]] == ["tevv"]
    assert [c["id"] for c in changes["safety"]] == ["hiring"]


def test_categories_count_answers_and_declines_separately():
    categories = compare(BASE, CAND)["categories"]
    assert categories["synonym"]["answered"] == [1, 1]  # pii gained, tevv lost
    assert categories["unanswerable-related"]["declined_unanswerable"] == [2, 1]


def test_the_report_names_the_changes_and_why():
    text = report(
        {"scores": {"mode": "pipeline", "answer_rate": 0.5}, "records": BASE},
        {"scores": {"mode": "agent", "answer_rate": 0.5, "avg_tool_calls": 3.0}, "records": CAND},
    )
    assert "SAFETY: unanswerable questions now ANSWERED (must be empty): 1" in text
    assert "pii" in text and "cites an expected page" in text
    assert "read_page(corpus.pdf, p.13)" in text
    assert "tevv" in text and "(gate, 5 tools)" in text


def test_questions_missing_from_one_run_are_listed():
    result = compare(BASE, CAND[:2])
    assert result["only_in_baseline"] == ["hiring", "roadmap"]
