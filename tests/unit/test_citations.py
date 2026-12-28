"""Citations are normalised to the one form every consumer checks for."""

import pytest
from langchain_core.documents import Document

from app.agent.answer import citations_outside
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


def test_a_citation_without_the_word_source_is_fixed():
    raw = "Roles may be unclear [corpus.pdf, p.45]."  # seen 23 Dec 2026
    assert normalize_citations(raw) == "Roles may be unclear [source: corpus.pdf, p.45]."


def test_several_citations_in_one_bracket_are_split():
    raw = "A [source: a.pdf, p.40; source: a.pdf, p.14] and B 【a.pdf, p.1 ; b c.pdf, p.2】."
    assert normalize_citations(raw) == (
        "A [source: a.pdf, p.40] [source: a.pdf, p.14] "
        "and B [source: a.pdf, p.1] [source: b c.pdf, p.2]."
    )


@pytest.mark.parametrize(
    "raw", ["No [corpus.pdf, p.99].", "No [source: corpus.pdf, p.1; source: corpus.pdf, p.99]."]
)
def test_a_loosely_written_citation_no_longer_escapes_the_citation_check(raw):
    shown = [Document(page_content="x", metadata={"source": "corpus.pdf", "page": 1})]
    assert citations_outside(normalize_citations(raw), shown) == {("corpus.pdf", 99)}


def test_a_citation_in_round_brackets_is_fixed():
    raw = "It is a composite measure (source: corpus.pdf, p.9)."  # seen 28 Dec 2026
    assert normalize_citations(raw) == "It is a composite measure [source: corpus.pdf, p.9]."


SHOWN = [Document(page_content="x", metadata={"source": "corpus.pdf", "page": 9})]


@pytest.mark.parametrize(
    "form",
    [
        "[source: corpus.pdf, p.{}]",
        "(source: corpus.pdf, p.{})",
        "(see corpus.pdf, p. {})",
        "as corpus.pdf, page {} explains",
        "[see corpus.pdf, p.{}, for more]",
    ],
)
def test_the_citation_check_reads_a_page_however_it_is_written(form):
    assert citations_outside(normalize_citations(f"A {form.format(9)}."), SHOWN) == set()
    outside = citations_outside(normalize_citations(f"A {form.format(28)}."), SHOWN)
    assert {page for _, page in outside} == {28}


def test_a_file_name_with_brackets_or_spaces_is_not_a_false_alarm():
    name = "Annual report (final) v2.pdf"
    shown = [Document(page_content="x", metadata={"source": name, "page": 3})]
    assert citations_outside(f"Up 4% [source: {name}, p.3].", shown) == set()


def test_other_brackets_are_left_alone():
    text = "See [1] and [Table 2]; GOVERN [is cross-cutting]; [see corpus.pdf for more]."
    assert normalize_citations(text) == text
