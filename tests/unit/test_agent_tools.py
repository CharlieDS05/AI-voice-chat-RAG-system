"""The agent's read-only tools (feature 2, step 2): schemas, results, safe failures.

A hand-made corpus and a fake retriever: no models are loaded, no API is called.
"""

import copy
import json

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.agent.tools import (
    TOOL_ARGS,
    Corpus,
    SearchArgs,
    Toolbox,
    _trace_inputs,
    _trace_outputs,
    list_documents,
    normalize_query,
    tool_specs,
)
from app.config import Settings, settings


def chunk(source: str, page: int, index: int, text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page,
            "chunk_index": index,
            "chunk_id": f"{source}:p{page}:c{index}",
        },
    )


class FakeIndex:
    """Stands in for BM25Index: the tools only read `chunks`."""

    def __init__(self, chunks):
        self.chunks = chunks


class FakeRetriever:
    """Returns chunks containing the query's first word, and records each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, query, index, top_k=None):
        self.calls.append((query, top_k))
        word = query.split()[0].lower()
        hits = [c for c in index.chunks if word in c.page_content.lower()]
        return [(c, 5.0 - i * 1.234) for i, c in enumerate(hits[:top_k])]


@pytest.fixture
def chunks():
    return [
        chunk("a.pdf", 1, 0, "Governance sets the tone for risk culture."),
        # page 2's chunks are stored out of order: read_page must restore reading order
        chunk("a.pdf", 2, 2, "Second half of page two: risk tolerance is contextual."),
        chunk("a.pdf", 2, 1, "First half of page two: risk is probability times impact."),
        chunk("a.pdf", 4, 3, "Page four: third-party risk and supply chains."),  # p3 empty
        chunk("b.pdf", 1, 0, "Another document about risk."),
    ]


@pytest.fixture
def retriever():
    return FakeRetriever()


@pytest.fixture
def box(chunks, retriever):
    return Toolbox(FakeIndex(chunks), retrieve_fn=retriever)


# --- what the model is told -----------------------------------------------------------


def test_tool_specs_come_from_the_schemas():
    specs = {s["function"]["name"]: s["function"] for s in tool_specs()}
    assert set(specs) == {"search", "read_page", "list_documents"}
    assert specs["search"]["parameters"]["required"] == ["query"]
    assert specs["read_page"]["parameters"]["required"] == ["source", "page"]
    for spec in specs.values():
        params = spec["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False  # no extra arguments accepted
        assert "title" not in params
        assert spec["description"]


def test_corpus_describes_itself_for_the_instructions(chunks):
    assert Corpus(chunks).describe() == "- a.pdf (4 pages)\n- b.pdf (1 pages)"


def test_list_documents(chunks):
    assert list_documents(Corpus(chunks)) == [
        {"source": "a.pdf", "pages": 4, "chunks": 4},
        {"source": "b.pdf", "pages": 1, "chunks": 1},
    ]


# --- search -------------------------------------------------------------------------


def test_search_returns_excerpts_and_fills_the_pool(box, retriever, monkeypatch):
    monkeypatch.setattr(settings, "agent_snippet_chars", 12)
    monkeypatch.setattr(settings, "agent_search_top_k", 3)
    result = box.call("search", '{"query": "risk tolerance"}')

    assert result.ok and result.label == 'search("risk tolerance")'
    assert retriever.calls == [("risk tolerance", 3)]
    first = result.content["results"][0]
    assert first == {
        "chunk_id": "a.pdf:p1:c0",
        "source": "a.pdf",
        "page": 1,
        "score": 5.0,
        "text": "Governance s",  # cut to agent_snippet_chars
    }
    assert result.content["results"][1]["score"] == 3.77  # rounded
    assert list(box.pool) == [c.metadata["chunk_id"] for c in result.new_chunks]
    assert len(box.pool) == 3


def test_a_repeated_search_is_refused_even_with_different_punctuation(box, retriever):
    assert box.call("search", {"query": "risk tolerance"}).ok
    again = box.call("search", {"query": '  "Risk   TOLERANCE"!! '})
    assert not again.ok and "already" in again.content["error"]
    assert len(retriever.calls) == 1  # the repeat never reached the retriever
    assert box.call("search", {"query": "risk culture"}).ok  # other words are fine


def test_search_with_no_results_says_so(box):
    result = box.call("search", {"query": "kubernetes clusters"})
    assert result.ok and result.content == {"results": [], "note": "No matching passages."}
    assert result.new_chunks == []


def test_new_chunks_lists_only_chunks_not_seen_before(box, monkeypatch):
    monkeypatch.setattr(settings, "agent_search_top_k", 4)

    def ids(result):
        return [c.metadata["chunk_id"] for c in result.new_chunks]

    assert ids(box.call("search", {"query": "governance"})) == ["a.pdf:p1:c0"]
    assert ids(box.call("read_page", {"source": "a.pdf", "page": 2})) == [
        "a.pdf:p2:c1",
        "a.pdf:p2:c2",
    ]
    # "risk" matches p1, both halves of p2 and p4: only p4 is new
    assert ids(box.call("search", {"query": "risk"})) == ["a.pdf:p4:c3"]
    assert list(box.pool) == ["a.pdf:p1:c0", "a.pdf:p2:c1", "a.pdf:p2:c2", "a.pdf:p4:c3"]


# --- read_page ----------------------------------------------------------------------


def test_read_page_returns_the_page_in_reading_order(box):
    result = box.call("read_page", {"source": "a.pdf", "page": 2})
    assert result.ok and result.label == "read_page(a.pdf, p.2)"
    assert result.content["chunk_ids"] == ["a.pdf:p2:c1", "a.pdf:p2:c2"]
    assert result.content["text"].startswith("First half")
    assert result.content["truncated"] is False
    assert set(box.pool) == {"a.pdf:p2:c1", "a.pdf:p2:c2"}


def test_read_page_is_cut_at_the_configured_length(box, monkeypatch):
    monkeypatch.setattr(settings, "agent_page_max_chars", 10)
    result = box.call("read_page", {"source": "a.pdf", "page": 2})
    assert result.content["text"] == "First half"
    assert result.content["truncated"] is True


@pytest.mark.parametrize(
    ("arguments", "says"),
    [
        ({"source": "c.pdf", "page": 1}, "Available: a.pdf, b.pdf"),
        ({"source": "a.pdf", "page": 9}, "pages 1 to 4"),
        ({"source": "a.pdf", "page": 3}, "no text"),
    ],
)
def test_read_page_explains_what_went_wrong(box, arguments, says):
    result = box.call("read_page", arguments)
    assert not result.ok and says in result.content["error"]
    assert result.new_chunks == [] and box.pool == {}


def test_reading_the_same_page_twice_is_refused(box):
    assert box.call("read_page", {"source": "a.pdf", "page": 1}).ok
    again = box.call("read_page", {"source": "a.pdf", "page": 1})
    assert not again.ok and "already" in again.content["error"]


# --- every malformed call becomes an error result, never an exception -----------------


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("delete_document", {"source": "a.pdf"}),  # not a tool: nothing can write
        ("search", "{not json"),
        ("search", "[1, 2]"),  # JSON, but not an object
        ("search", {}),  # missing query
        ("search", {"query": "ab"}),  # too short
        ("search", {"query": "x" * 301}),  # too long
        ("search", {"query": "risk", "top_k": 50}),  # extra argument
        ("read_page", {"source": "a.pdf"}),  # missing page
        ("read_page", {"source": "a.pdf", "page": 0}),
        ("read_page", {"source": "a.pdf", "page": "two"}),
        ("list_documents", {"verbose": True}),
    ],
)
def test_bad_calls_are_answered_with_an_error(box, retriever, name, arguments):
    result = box.call(name, arguments)
    assert not result.ok
    assert "error" in result.content
    assert json.loads(result.message())["error"]  # the model gets readable JSON
    assert retriever.calls == [] and box.pool == {}


def test_list_documents_takes_no_arguments(box):
    for arguments in (None, "", "{}", {}):
        result = box.call("list_documents", arguments)
        assert result.ok and len(result.content["documents"]) == 2


# --- read-only ----------------------------------------------------------------------


def test_tools_never_change_the_corpus(chunks, retriever):
    before = copy.deepcopy([(c.page_content, c.metadata) for c in chunks])
    box = Toolbox(FakeIndex(chunks), retrieve_fn=retriever)
    box.call("search", {"query": "risk"})
    box.call("read_page", {"source": "a.pdf", "page": 2})
    box.call("list_documents", None)
    assert [(c.page_content, c.metadata) for c in chunks] == before
    assert set(TOOL_ARGS) == {"search", "read_page", "list_documents"}  # no write tool


# --- tracing -----------------------------------------------------------------------


def test_traces_show_the_arguments_and_what_the_model_saw(box):
    inputs = _trace_inputs({"self": box, "args": SearchArgs(query="risk tiers")})
    assert inputs == {"query": "risk tiers"}  # not the Toolbox object
    result = box.call("read_page", {"source": "a.pdf", "page": 1})
    assert _trace_outputs(result) == {
        "ok": True,
        "call": "read_page(a.pdf, p.1)",
        "shown_to_model": result.content,
    }


# --- helpers and settings -----------------------------------------------------------


def test_normalize_query():
    assert normalize_query('  "Third-party"  AI risk?! ') == "ai party risk third"
    assert normalize_query("business process") == "business process"  # 'ss' is kept


def test_reordered_repeated_or_plural_words_count_as_the_same_search():
    # the three searches gpt-oss-20b actually made in one question (20 Dec 2026)
    seen = {
        normalize_query("PII training AI risks urgency"),
        normalize_query("PII training AI risk urgency"),
        normalize_query("PII training AI risk urgency PII"),
    }
    assert len(seen) == 1
    assert normalize_query("personally identifiable information") not in seen


@pytest.mark.parametrize(
    "override",
    [
        {"agent_search_top_k": 0},
        {"agent_search_top_k": 11},
        {"agent_snippet_chars": 50},
        {"agent_page_max_chars": 100_000},
    ],
)
def test_out_of_range_agent_settings_fail_at_startup(override):
    with pytest.raises(ValidationError):
        Settings(**override)
