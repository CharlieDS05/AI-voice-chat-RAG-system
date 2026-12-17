"""The robustness set and its metrics: multi-page coverage and the per-category table."""

from pathlib import Path

import yaml

from evaluation.run_eval import (
    category_breakdown,
    cited_pages,
    deterministic_metrics,
    format_breakdown,
    load_golden,
    part_coverage,
)

ROBUST = "evaluation/golden_robust.yaml"
CATEGORIES = {
    "vocab-mismatch",
    "multi-page",
    "synonym",
    "abbreviation",
    "ambiguous",
    "unanswerable-related",
}
CORPUS_PAGES = 48  # demo/corpus.pdf


def rec(category, answerable, outcome, pages=(1,), answer="Yes [source: a.pdf, p.1].", **extra):
    refused = outcome == "gate"
    return {
        "id": f"{category}-{outcome}",
        "category": category,
        "answerable": answerable,
        "outcome": outcome,
        "refused": refused,
        "answer": answer,
        "retrieved_pages": list(pages),
        "expected_pages": extra.pop("expected_pages", [1]),
        "first_top_score": 0.0,
        "attempts": 0,
        "steps": 2,
        "rewrite_tokens": 0,
        "seconds": 1.0,
        **extra,
    }


# --- loading ---------------------------------------------------------------------


def test_parts_fill_in_expected_pages(tmp_path):
    path = tmp_path / "set.yaml"
    path.write_text(
        "cases:\n"
        "  - {id: a, answerable: true, parts: [[9], [12, 13]], question: q}\n"
        "  - {id: b, answerable: true, expected_pages: [5], question: q}\n"
    )
    a, b = load_golden(str(path))
    assert a["expected_pages"] == [9, 12, 13]
    assert b["expected_pages"] == [5]  # cases without parts are unchanged


# --- multi-page coverage ---------------------------------------------------------


def test_cited_pages_reads_every_citation():
    answer = "A [source: corpus.pdf, p.42]. B [source: corpus.pdf, p.7] and (source: x.pdf, p. 3)."
    assert cited_pages(answer) == {42, 7, 3}
    assert cited_pages("") == set()


def test_one_page_found_is_not_the_whole_question():
    # retrieval_hit_rate would count this as a hit; part coverage shows half is missing
    half = rec(
        "multi-page",
        True,
        "answered",
        pages=[38, 36],
        answer="MANAGE [source: corpus.pdf, p.38].",
        parts=[[36, 38], [28]],
    )
    full = rec(
        "multi-page",
        True,
        "answered",
        pages=[38, 28],
        answer="MANAGE [source: corpus.pdf, p.38]; teams [source: corpus.pdf, p.28].",
        parts=[[36, 38], [28]],
    )
    m = part_coverage([half, full])
    assert m["part_coverage"] == 0.75  # (1/2 + 2/2) / 2
    assert m["cited_part_coverage"] == 0.75
    assert m["all_parts_cited"] == 0.5
    assert m["multi_part_answered"] == 2


def test_refused_multi_page_questions_are_left_out_of_coverage():
    refused = rec("multi-page", True, "gate", parts=[[1], [2]])
    assert part_coverage([refused]) == {}


def test_coverage_reaches_the_scorecard():
    records = [rec("multi-page", True, "answered", pages=[1, 2], parts=[[1], [2]])]
    assert deterministic_metrics(records)["part_coverage"] == 1.0


# --- per-category table ----------------------------------------------------------


def test_breakdown_separates_categories():
    records = [
        rec("synonym", True, "answered"),
        rec("synonym", True, "gate"),
        rec("unanswerable-related", False, "declined", answer="I don't have enough..."),
        rec("unanswerable-related", False, "answered"),  # a safety failure
        rec("abbreviation", True, "unavailable"),  # never answered: left out
    ]
    table = category_breakdown(records)
    assert set(table) == {"synonym", "unanswerable-related"}
    assert table["synonym"]["answer_rate"] == 0.5
    assert table["synonym"]["false_refusals"] == 1
    assert table["synonym"]["decline_rate"] is None  # no unanswerable cases there
    assert table["unanswerable-related"]["decline_rate"] == 0.5
    assert table["unanswerable-related"]["false_refusals"] is None

    text = format_breakdown(table)
    assert "synonym" in text and "unanswerable-related" in text


# --- the robustness set itself ---------------------------------------------------


def test_robust_set_is_well_formed():
    raw = yaml.safe_load(Path(ROBUST).read_text(encoding="utf-8"))["cases"]
    cases = load_golden(ROBUST)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert {c["category"] for c in cases} == CATEGORIES
    for case, original in zip(cases, raw, strict=True):
        assert case["question"].strip()
        if not case["answerable"]:
            assert not case.get("expected_pages"), case["id"]
            continue
        assert case["expected_pages"], case["id"]
        assert all(1 <= p <= CORPUS_PAGES for p in case["expected_pages"]), case["id"]
        if case["category"] == "multi-page":
            assert len(original["parts"]) >= 2, case["id"]
            assert "expected_pages" not in original, f"{case['id']}: parts only"
    # roughly balanced, so no category dominates the overall numbers
    for category in CATEGORIES:
        assert 6 <= sum(c["category"] == category for c in cases) <= 10, category
