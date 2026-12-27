"""Models must see one page number per excerpt: ours, not the one printed on the page."""

import pytest
from langchain_core.documents import Document

from app.agent.tools import format_page, format_search
from app.generation.answer import format_context
from app.retrieval.text import for_model

# The end of page 33 of the demo PDF, as it is in the index
TEXT = "risks, and impacts evolve over time.\nPage 28"
META = {"source": "corpus.pdf", "page": 33, "chunk_id": "corpus.pdf:p33:c98"}


def chunk():
    return Document(page_content=TEXT, metadata=dict(META))


@pytest.mark.parametrize("footer", ["Page 28", "  page 28  ", "Page ii", "Page 3 of 48"])
def test_a_printed_page_number_is_removed(footer):
    assert for_model(f"Some text.\n{footer}") == "Some text."
    assert for_model(f"{footer}\nSome text.") == "Some text."
    assert for_model(f"One.\n{footer}\nTwo.") == "One.\nTwo."


@pytest.mark.parametrize(
    "text",
    [
        "As shown on Page 28, risk is managed.",  # a real reference inside a sentence
        "Page layout\nis explained here.",
        "Page civil rights",
        "Table 3\n28\n29",
    ],
)
def test_other_text_is_left_alone(text):
    assert for_model(text) == text


def test_the_answer_step_sees_only_the_pdf_page():
    context = format_context([chunk()])
    assert "[source: corpus.pdf, p.33]" in context and "Page 28" not in context


def test_the_agent_sees_only_the_pdf_page():
    assert "Page 28" not in format_search([(chunk(), 1.0)], 200)["results"][0]["text"]
    assert "Page 28" not in format_page([chunk()], 2500)["text"]


def test_the_chunk_itself_is_not_changed():
    # Search, reranking and the gate must keep scoring the text they were measured on
    doc = chunk()
    format_context([doc])
    format_search([(doc, 1.0)], 200)
    format_page([doc], 2500)
    assert doc.page_content == TEXT
