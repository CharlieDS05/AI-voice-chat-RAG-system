"""The agent's three read-only tools: search, read_page, list_documents.

One implementation serves two callers:
  - the agent loop (feature 2), through Toolbox, which adds per-question state:
    argument checks, a block on repeated calls, and the evidence pool
  - the MCP server (step 3), through the plain functions below

Every tool only READS the in-memory index that the API already builds at startup.
None of them writes, deletes or calls out to anything except the retriever.

Safety rule (feature 2): tools decide WHERE to look. Whether the system answers is
decided later by the score gate, against the user's original question, using only
chunks that went into the evidence pool here.
"""

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import hybrid_search
from app.retrieval.pipeline import retrieve
from app.retrieval.reranker import rerank
from app.retrieval.text import for_model

# --- Argument schemas: every tool call the model makes is checked against these ----


class SearchArgs(BaseModel):
    """Search the documents for passages about a topic."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=300, description="What to look for")


class ReadPageArgs(BaseModel):
    """Read the full text of one page."""

    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1, max_length=200, description="File name, e.g. corpus.pdf")
    page: int = Field(ge=1, description="Page number")


class ListDocumentsArgs(BaseModel):
    """List the available documents."""

    model_config = ConfigDict(extra="forbid")


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "search": SearchArgs,
    "read_page": ReadPageArgs,
    "list_documents": ListDocumentsArgs,
}

# Kept short on purpose: the agent re-sends these on every call (measured 20 Dec 2026:
# the tool descriptions were the largest fixed part of each prompt).
TOOL_DESCRIPTIONS = {
    "search": "Search the documents. Returns passages: chunk_id, page, score, excerpt.",
    "read_page": "Read the full text of one page.",
    "list_documents": "List the documents and their page counts.",
}


def tool_specs() -> list[dict]:
    """The tools in the OpenAI function-calling format, generated from the schemas
    above, so the description the model sees and the check it must pass are one thing."""
    specs = []
    for name, model in TOOL_ARGS.items():
        schema = model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": TOOL_DESCRIPTIONS[name],
                    "parameters": schema,
                },
            }
        )
    return specs


# --- The corpus, as the tools see it -----------------------------------------------


class ToolError(ValueError):
    """A tool call that can't be served (unknown document, page out of range).
    The message is shown to the model so it can correct the call."""


class Corpus:
    """Page lookup over the chunks the BM25 index already holds in memory."""

    def __init__(self, chunks: list[Document]):
        self._pages: dict[tuple[str, int], list[Document]] = {}
        self.page_counts: dict[str, int] = {}
        self.chunk_counts: dict[str, int] = {}
        for chunk in chunks:
            source, page = chunk.metadata["source"], int(chunk.metadata["page"])
            self._pages.setdefault((source, page), []).append(chunk)
            self.page_counts[source] = max(self.page_counts.get(source, 0), page)
            self.chunk_counts[source] = self.chunk_counts.get(source, 0) + 1
        for page_chunks in self._pages.values():
            page_chunks.sort(key=lambda c: c.metadata["chunk_index"])

    def page(self, source: str, page: int) -> list[Document]:
        if source not in self.page_counts:
            known = ", ".join(sorted(self.page_counts))
            raise ToolError(f"Unknown document '{source}'. Available: {known}")
        last = self.page_counts[source]
        if not 1 <= page <= last:
            raise ToolError(f"'{source}' has pages 1 to {last}; page {page} doesn't exist.")
        chunks = self._pages.get((source, page))
        if not chunks:
            raise ToolError(f"Page {page} of '{source}' has no text.")
        return list(chunks)

    def describe(self) -> str:
        """One line per document, for the agent's instructions, so it never needs to
        spend a tool call on list_documents."""
        return "\n".join(
            f"- {source} ({self.page_counts[source]} pages)" for source in sorted(self.page_counts)
        )


# --- The three tools as plain functions (the MCP server calls these) ---------------

RetrieveFn = Callable[..., list[tuple[Document, float]]]


def agent_retrieve(
    query: str, index: BM25Index, top_k: int | None = None
) -> list[tuple[Document, float]]:
    """retrieve(), with fewer passages scored (AGENT_RERANK_CANDIDATES), or none. The
    order here only decides what the agent reads next, never what may be answered."""
    candidates = settings.agent_rerank_candidates
    if candidates == 0:
        return hybrid_search(query, index, top_n=top_k)
    docs = [doc for doc, _ in hybrid_search(query, index, top_n=candidates)]
    return rerank(query, docs, top_k=top_k)


def search(
    query: str,
    index: BM25Index,
    top_k: int | None = None,
    retrieve_fn: RetrieveFn = retrieve,
) -> list[tuple[Document, float]]:
    """The normal retrieval pipeline (hybrid search + rerank), for the given query.
    Scores are against THAT query; the gate re-scores against the original question."""
    return retrieve_fn(query, index, top_k=top_k or settings.agent_search_top_k)


def read_page(corpus: Corpus, source: str, page: int) -> list[Document]:
    """All chunks of one page, in reading order."""
    return corpus.page(source, page)


def list_documents(corpus: Corpus) -> list[dict]:
    return [
        {
            "source": source,
            "pages": corpus.page_counts[source],
            "chunks": corpus.chunk_counts[source],
        }
        for source in sorted(corpus.page_counts)
    ]


# --- What the model is shown ---------------------------------------------------------


def format_search(
    results: list[tuple[Document, float]], snippet_chars: int, scored: bool = True
) -> dict:
    """scored=False leaves the score out: a fusion score (about 0.03) says nothing about
    relevance, and the model would read it as "irrelevant"."""
    if not results:
        return {"results": [], "note": "No matching passages."}
    return {
        "results": [
            {
                "chunk_id": doc.metadata["chunk_id"],
                "source": doc.metadata["source"],
                "page": doc.metadata["page"],
                **({"score": round(score, 2)} if scored else {}),
                "text": for_model(doc.page_content)[:snippet_chars],
            }
            for doc, score in results
        ]
    }


def format_page(chunks: list[Document], max_chars: int) -> dict:
    text = "\n".join(for_model(chunk.page_content) for chunk in chunks)
    return {
        "source": chunks[0].metadata["source"],
        "page": chunks[0].metadata["page"],
        "chunk_ids": [chunk.metadata["chunk_id"] for chunk in chunks],
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


# --- The agent's per-question toolbox -----------------------------------------------


def _fold(word: str) -> str:
    """'risks' -> 'risk', so a plural doesn't make a search look new ('ss' kept: 'process')."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def normalize_query(query: str) -> str:
    """The query's set of words, lowercased and with plurals folded, so a search that
    only reorders, repeats or pluralizes earlier words counts as a repeat. Measured
    20 Dec 2026: gpt-oss-20b spent 3 of 4 calls on 'PII training AI risks urgency',
    'PII training AI risk urgency' and 'PII training AI risk urgency PII'."""
    return " ".join(sorted({_fold(w) for w in re.findall(r"[a-z0-9]+", query.lower())}))


@dataclass
class ToolResult:
    name: str
    label: str  # short, for logs and traces, e.g. search("third-party risk")
    content: dict  # what the model is shown, as JSON
    ok: bool
    new_chunks: list[Document] = field(default_factory=list)

    def message(self) -> str:
        return json.dumps(self.content, ensure_ascii=False)


def _trace_inputs(inputs: dict) -> dict:
    """Show the tool's arguments in the trace, not the Toolbox object."""
    args = inputs.get("args")
    return args.model_dump() if isinstance(args, BaseModel) else {}


def _trace_outputs(result: "ToolResult") -> dict:
    return {"ok": result.ok, "call": result.label, "shown_to_model": result.content}


_TOOL_TRACE = {
    "run_type": "tool",
    "process_inputs": _trace_inputs,
    "process_outputs": _trace_outputs,
}


class Toolbox:
    """The tools for ONE question. It checks every call against its schema, refuses
    to repeat a search or a page read, and collects every chunk it returned into
    `pool`. The caller counts calls and enforces the limits.

    The agent loop rebuilds a Toolbox on each turn from its graph state, passing back
    the pool and what was already searched and read, so nothing is forgotten.
    """

    def __init__(
        self,
        index: BM25Index,
        corpus: Corpus | None = None,
        retrieve_fn: RetrieveFn = agent_retrieve,
        pool: dict[str, Document] | None = None,
        searched: Iterable[str] = (),
        pages_read: Iterable[tuple[str, int]] = (),
    ):
        self.index = index
        self.corpus = corpus or Corpus(index.chunks)
        self.retrieve_fn = retrieve_fn
        self.pool: dict[str, Document] = dict(pool or {})  # chunk_id -> chunk, in order found
        self._searched: set[str] = set(searched)
        self._read: set[tuple[str, int]] = {(source, int(page)) for source, page in pages_read}

    @property
    def searched(self) -> list[str]:
        """Normalized queries already run, for the graph state."""
        return sorted(self._searched)

    @property
    def pages_read(self) -> list[tuple[str, int]]:
        return sorted(self._read)

    def call(self, name: str, arguments: str | dict | None) -> ToolResult:
        """Run one tool call exactly as the model sent it. Never raises: a bad call
        becomes an error result that the model sees and that still counts as a call."""
        if name not in TOOL_ARGS:
            return self._error(name, f"Unknown tool '{name}'. Use one of: {', '.join(TOOL_ARGS)}.")
        try:
            raw = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            args = TOOL_ARGS[name].model_validate(raw or {})
        except json.JSONDecodeError:
            return self._error(name, "The arguments were not valid JSON.")
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
            )
            return self._error(name, f"Invalid arguments: {problems}")

        try:
            if name == "search":
                return self._search(args)
            if name == "read_page":
                return self._read_page(args)
            return self._list_documents()
        except ToolError as exc:
            return self._error(name, str(exc))

    @traceable(name="tool: search", **_TOOL_TRACE)
    def _search(self, args: SearchArgs) -> ToolResult:
        label = f'search("{args.query}")'
        key = normalize_query(args.query)
        if key in self._searched:
            return self._error("search", "You already ran this search. Try other words.", label)
        self._searched.add(key)
        results = search(args.query, self.index, retrieve_fn=self.retrieve_fn)
        new = self._collect(doc for doc, _ in results)
        scored = settings.agent_rerank_candidates > 0
        content = format_search(results, settings.agent_snippet_chars, scored=scored)
        return ToolResult("search", label, content, ok=True, new_chunks=new)

    @traceable(name="tool: read_page", **_TOOL_TRACE)
    def _read_page(self, args: ReadPageArgs) -> ToolResult:
        label = f"read_page({args.source}, p.{args.page})"
        if (args.source, args.page) in self._read:
            return self._error("read_page", "You already read this page.", label)
        chunks = read_page(self.corpus, args.source, args.page)
        self._read.add((args.source, args.page))
        new = self._collect(chunks)
        content = format_page(chunks, settings.agent_page_max_chars)
        return ToolResult("read_page", label, content, ok=True, new_chunks=new)

    @traceable(name="tool: list_documents", **_TOOL_TRACE)
    def _list_documents(self) -> ToolResult:
        content = {"documents": list_documents(self.corpus)}
        return ToolResult("list_documents", "list_documents()", content, ok=True)

    def _collect(self, docs) -> list[Document]:
        new = []
        for doc in docs:
            chunk_id = doc.metadata["chunk_id"]
            if chunk_id not in self.pool:
                self.pool[chunk_id] = doc
                new.append(doc)
        return new

    @staticmethod
    def _error(name: str, message: str, label: str | None = None) -> ToolResult:
        return ToolResult(name, label or f"{name}(<invalid>)", {"error": message}, ok=False)
