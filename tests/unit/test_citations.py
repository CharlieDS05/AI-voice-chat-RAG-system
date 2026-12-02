"""Citations are normalised to the one form every consumer checks for."""

import pytest

from app.generation.answer import normalize_citations

CANONICAL = "Leaders are responsible [source: corpus.pdf, p.42]."


@pytest.mark.parametrize(
    "raw",
    [
        "Leaders are responsible [source: corpus.pdf, p.42].",  # already correct
        "Leaders are responsible [ source: corpus.pdf, p.42 ].",  # seen live, 1 Dec 2026
        "Leaders are responsible 【source: corpus.pdf, p.42】.",  # gpt-oss brackets
        "Leaders are responsible 【 Source:corpus.pdf, p.42 】.",  # both, plus casing
    ],
)
def test_citation_forms_are_normalised(raw):
    assert normalize_citations(raw) == CANONICAL


def test_every_citation_in_an_answer_is_fixed():
    raw = "A [ source: a.pdf, p.1 ] and B 【source: b.pdf, p.2】."
    assert normalize_citations(raw) == "A [source: a.pdf, p.1] and B [source: b.pdf, p.2]."


def test_other_brackets_are_left_alone():
    text = "See [1] and [Table 2]; GOVERN [is cross-cutting]."
    assert normalize_citations(text) == text
