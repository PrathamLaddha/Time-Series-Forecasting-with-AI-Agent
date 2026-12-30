"""Lists the MCP server's tools and calls them."""

import json

from mcp import Client, MCPError
from mcp.server import MCPServer
from mcp.types import TextContent

from inventory_agent.query.clients.base import Tool, ToolCall, ToolResult


class ToolClient:
    """Use it as `async with ToolClient(server) as tools`.

    The server runs in this process here. `mcp.Client` also takes the address of one elsewhere.
    """

    def __init__(self, server: MCPServer | str):
        self._client = Client(server)

    async def __aenter__(self) -> "ToolClient":
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *error) -> None:
        await self._client.__aexit__(*error)

    async def list(self) -> list[Tool]:
        found = await self._client.list_tools()
        return [Tool(tool.name, tool.description or "", tool.input_schema) for tool in found.tools]

    async def call(self, call: ToolCall) -> ToolResult:
        """A tool that fails gives a result that says so, which the AI can act on."""
        try:
            result = await self._client.call_tool(call.name, call.arguments)
        except MCPError as error:
            return ToolResult(call, str(error), failed=True)
        if result.structured_content is not None and not result.is_error:
            text = json.dumps(result.structured_content, ensure_ascii=False)
        else:
            text = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
        return ToolResult(call, text, bool(result.is_error))
