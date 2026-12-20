"""Try the MCP server the way an MCP client does: start it as a subprocess and talk
to it over stdio. Lists the tools, then calls each one on the indexed corpus.

    CHROMA_DIR=chroma_demo python -m scripts.mcp_check
    CHROMA_DIR=chroma_demo python -m scripts.mcp_check "third-party AI components"

The first call takes a few seconds: the server loads the index and the reranker.
"""

import os
import sys

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def check(query: str) -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env=dict(os.environ),  # pass CHROMA_DIR and friends through to the server
        cwd=os.getcwd(),
    )
    async with Client(server) as client:
        listed = await client.list_tools()
        for tool in listed.tools:
            hints = tool.annotations
            print(f"tool {tool.name:<15} read-only={hints.read_only_hint if hints else None}")

        docs = await client.call_tool("list_documents", {})
        print("\nlist_documents ->", docs.structured_content["documents"])

        found = await client.call_tool("search", {"query": query})
        results = found.structured_content["results"]
        print(f'\nsearch("{query}") -> {len(results)} passages')
        for r in results:
            print(f"  {r['score']:+6.2f}  {r['chunk_id']:<22} {r['text'][:70]!r}")

        if results:
            top = results[0]
            page = await client.call_tool(
                "read_page", {"source": top["source"], "page": top["page"]}
            )
            text = page.structured_content["text"]
            print(f"\nread_page({top['source']}, p.{top['page']}) -> {len(text)} chars")

        bad = await client.call_tool("read_page", {"source": "missing.pdf", "page": 1})
        print(f"\nread_page(missing.pdf) -> is_error={bad.is_error}: {bad.content[0].text}")


if __name__ == "__main__":
    anyio.run(check, " ".join(sys.argv[1:]) or "four core functions of the AI RMF")
