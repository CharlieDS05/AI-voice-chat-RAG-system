"""MCP server: the agent's three read-only tools, for any MCP client.

Claude Desktop, Claude Code or the MCP Inspector can search the indexed PDFs with
the same tools the agent uses (search, read_page, list_documents), from
app/agent/tools.py, with the same argument rules. Nothing here writes.

It runs locally over stdio: the client starts it as a subprocess and talks to it
on stdin/stdout. So nothing in this process may print to stdout; logs go to stderr.

    CHROMA_DIR=chroma_demo python -m app.mcp_server        # what a client runs
    CHROMA_DIR=chroma_demo python -m scripts.mcp_check     # try it from a terminal

Note what an MCP client does NOT get: the answer gate. Scores here measure how well
a passage matches the client's query. Deciding whether the documents answer a
question is the job of the app's own pipeline, not of these tools.
"""

from collections.abc import Callable
from functools import cache
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations

from app.agent import tools
from app.config import settings
from app.retrieval.bm25 import BM25Index
from app.retrieval.pipeline import retrieve

INSTRUCTIONS = (
    "Read-only search over a fixed set of PDF documents. Use list_documents to see "
    "them, search to find passages (scores rank passages against YOUR query), and "
    "read_page for a page's full text. Cite passages by source and page."
)

# Hints for MCP clients (they may skip confirmation prompts for read-only tools).
# Hints are not a security boundary: the tools are read-only because of what they do.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

# The same field rules as the agent's schemas, reused rather than restated
Query = Annotated[str, tools.SearchArgs.model_fields["query"]]
Source = Annotated[str, tools.ReadPageArgs.model_fields["source"]]
Page = Annotated[int, tools.ReadPageArgs.model_fields["page"]]


@cache
def _default_index() -> BM25Index:
    """Built on the first tool call, not at import: loading the corpus takes seconds."""
    from app.retrieval.bm25 import build_bm25_index

    return build_bm25_index()


def build_server(
    get_index: Callable[[], BM25Index] = _default_index,
    retrieve_fn: tools.RetrieveFn = retrieve,
) -> MCPServer:
    """The server, with its index source injectable so tests need no vector store."""
    server = MCPServer("rag-voice-chat", instructions=INSTRUCTIONS)
    corpora: dict[int, tools.Corpus] = {}

    def corpus() -> tools.Corpus:
        index = get_index()
        if id(index) not in corpora:
            corpora[id(index)] = tools.Corpus(index.chunks)
        return corpora[id(index)]

    @server.tool(
        title="Search documents",
        description=tools.TOOL_DESCRIPTIONS["search"],
        annotations=READ_ONLY,
    )
    def search(query: Query) -> dict[str, Any]:
        results = tools.search(query, get_index(), retrieve_fn=retrieve_fn)
        return tools.format_search(results, settings.agent_snippet_chars)

    @server.tool(
        title="Read a page",
        description=tools.TOOL_DESCRIPTIONS["read_page"],
        annotations=READ_ONLY,
    )
    def read_page(source: Source, page: Page) -> dict[str, Any]:
        try:
            chunks = tools.read_page(corpus(), source, page)
        except tools.ToolError as exc:
            # A ToolError's message reaches the client; any other exception is hidden
            raise MCPToolError(str(exc)) from exc
        return tools.format_page(chunks, settings.agent_page_max_chars)

    @server.tool(
        title="List documents",
        description=tools.TOOL_DESCRIPTIONS["list_documents"],
        annotations=READ_ONLY,
    )
    def list_documents() -> dict[str, Any]:
        return {"documents": tools.list_documents(corpus())}

    return server


mcp = build_server()

if __name__ == "__main__":
    mcp.run()  # stdio
