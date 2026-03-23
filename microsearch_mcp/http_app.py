"""Optional HTTP transport: POST /mcp. Requires: pip install microsearch-mcp[http]"""
from __future__ import annotations

import json

from starlette.responses import Response

from microsearch_mcp.tools import SERVER_NAME, handle_jsonrpc


def create_app():
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title=SERVER_NAME, description="MicroSearch four-tool MCP (JSON-RPC)")

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        try:
            body = await request.json()
        except json.JSONDecodeError as e:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}},
                status_code=400,
            )
        method = body.get("method")
        if method == "notifications/initialized":
            return Response(status_code=204)
        return JSONResponse(handle_jsonrpc(body))

    @app.get("/health")
    def health():
        return {"ok": True, "server": SERVER_NAME}

    return app


app = create_app()
