"""FastAPI application for MCP Tools Internal."""

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mcp_tools_internal.tools.base import Tool, ToolOutput
from mcp_tools_internal.tools.datetime.tool import DateTimeTool


class HealthCheckFilter(logging.Filter):
    """Filter out health check endpoint logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and ("GET" in message or "HEAD" in message):
            return False
        return True


# Filter out health check logs from uvicorn access logs
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

# Store registered tools
_tools: Dict[str, Tool] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan."""
    global _tools

    # Apply filter to uvicorn.access logger (must be done after uvicorn starts)
    uvicorn_access = logging.getLogger("uvicorn.access")
    uvicorn_access.addFilter(HealthCheckFilter())

    # Register tools
    datetime_tool = DateTimeTool()
    _tools[datetime_tool.name] = datetime_tool

    yield

    _tools.clear()


app = FastAPI(
    title="MCP Tools Internal",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "mcp-tools-internal"}


@app.get("/tools")
async def list_tools() -> List[Dict[str, Any]]:
    """List available tools."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        for tool in _tools.values()
    ]


@app.post("/tools/{tool_name}")
async def execute_tool(tool_name: str, request: Request) -> JSONResponse:
    """Execute a tool by name."""
    if tool_name not in _tools:
        return JSONResponse(
            status_code=404,
            content={"error": f"Tool not found: {tool_name}"}
        )

    tool = _tools[tool_name]
    body = await request.json()
    arguments = body.get("arguments", {})

    try:
        result = await tool.execute(arguments)
        return JSONResponse(content={
            "success": result.is_success,
            "content": [
                {"type": c.type.value, "data": c.data}
                for c in result.content
            ] if result.content else [],
            "error": result.error_msg,
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


@app.post("/mcp")
async def mcp_endpoint(request: Request) -> JSONResponse:
    """MCP protocol endpoint."""
    body = await request.json()
    method = body.get("method", "")
    params = body.get("params", {})

    if method == "tools/list":
        tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
            }
            for tool in _tools.values()
        ]
        return JSONResponse(content={"result": {"tools": tools}})

    elif method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments", {})

        if tool_name not in _tools:
            return JSONResponse(content={
                "error": {"code": -32601, "message": f"Tool not found: {tool_name}"}
            })

        tool = _tools[tool_name]
        try:
            result = await tool.execute(arguments)
            content = []
            for c in result.content:
                key = "text" if c.type.value == "text" else "data"
                content.append({"type": c.type.value, key: c.data})
            return JSONResponse(content={"content": content})
        except Exception as e:
            return JSONResponse(content={
                "error": {"code": -32603, "message": str(e)}
            })

    return JSONResponse(content={
        "error": {"code": -32601, "message": f"Unknown method: {method}"}
    })
