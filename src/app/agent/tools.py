import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

DOCS_SERVER = {
    "transport": "stdio",
    "command": sys.executable,
    "args": ["-m", "app.search.mcp_server"],
    # Without env, MCP passes the subprocess only a safe minimum (PATH, HOME...),
    # but the server needs keys and settings from the environment.
    "env": dict(os.environ),
}


@asynccontextmanager
async def open_docs_tools() -> AsyncIterator[list[BaseTool]]:
    """Start the document search server and yield its tools.

    The server runs as a subprocess until the context exits.
    """
    client = MultiServerMCPClient({"docs": DOCS_SERVER})
    async with client.session("docs") as session:
        yield await load_mcp_tools(session)
