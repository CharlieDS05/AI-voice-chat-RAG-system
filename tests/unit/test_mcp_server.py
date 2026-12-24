"""The MCP server (feature 2, step 3): same tools and rules as the agent, read-only.

Runs the server in memory with a hand-made corpus: no subprocess, no vector store,
no models.
"""

import pytest
from langchain_core.documents import Document
from mcp import Client

from app.agent.tools import TOOL_ARGS, tool_specs
from app.mcp_server import build_server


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
    chunks = [
        chunk("a.pdf", 1, 0, "Governance sets the tone for risk culture."),
        chunk("a.pdf", 2, 2, "Second half of page two."),
        chunk("a.pdf", 2, 1, "First half of page two."),
    ]


def fake_retrieve(query, index, top_k=None):
    return [(c, 4.0 - i) for i, c in enumerate(index.chunks)][:top_k]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    async with Client(build_server(FakeIndex, fake_retrieve)) as c:
        yield c


@pytest.mark.anyio
async def test_exposes_exactly_the_agents_tools_all_read_only(client):
    listed = (await client.list_tools()).tools
    assert {t.name for t in listed} == set(TOOL_ARGS)
    for tool in listed:
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is False


@pytest.mark.anyio
async def test_argument_rules_match_the_agents(client):
    """One set of rules: what MCP clients see is what the agent's schemas enforce."""
    mcp_schemas = {t.name: t.input_schema for t in (await client.list_tools()).tools}
    for spec in tool_specs():
        name, agent = spec["function"]["name"], spec["function"]["parameters"]
        assert sorted(mcp_schemas[name].get("required", [])) == sorted(agent.get("required", []))
        for field, rules in agent["properties"].items():
            mcp_rules = mcp_schemas[name]["properties"][field]
            for key in ("type", "minLength", "maxLength", "minimum"):
                assert mcp_rules.get(key) == rules.get(key), (name, field, key)


@pytest.mark.anyio
async def test_search_returns_scored_excerpts(client):
    result = await client.call_tool("search", {"query": "risk culture"})
    assert not result.is_error
    first = result.structured_content["results"][0]
    assert first["chunk_id"] == "a.pdf:p1:c0" and first["score"] == 4.0


@pytest.mark.anyio
async def test_read_page_returns_the_page_in_order(client):
    result = await client.call_tool("read_page", {"source": "a.pdf", "page": 2})
    assert not result.is_error
    assert result.structured_content["chunk_ids"] == ["a.pdf:p2:c1", "a.pdf:p2:c2"]


@pytest.mark.anyio
async def test_list_documents(client):
    result = await client.call_tool("list_documents", {})
    assert result.structured_content == {
        "documents": [{"source": "a.pdf", "pages": 2, "chunks": 3}]
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "arguments", "says"),
    [
        ("search", {"query": "ri"}, "at least 3 characters"),
        ("read_page", {"source": "a.pdf", "page": 0}, "greater than or equal to 1"),
        ("read_page", {"source": "z.pdf", "page": 1}, "Available: a.pdf"),
        ("read_page", {"source": "a.pdf", "page": 7}, "pages 1 to 2"),
        ("delete_document", {"source": "a.pdf"}, "Unknown tool"),
    ],
)
async def test_bad_calls_come_back_as_readable_errors(client, name, arguments, says):
    result = await client.call_tool(name, arguments)
    assert result.is_error
    assert says in result.content[0].text
