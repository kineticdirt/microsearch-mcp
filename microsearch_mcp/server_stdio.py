"""MCP over stdio: newline-delimited JSON-RPC."""
from __future__ import annotations

import json
import sys

from microsearch_mcp.tools import handle_jsonrpc


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stdout.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {e}"},
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            continue

        method = body.get("method")
        if method == "notifications/initialized":
            continue
        if body.get("method") and body.get("id") is None and str(method).startswith("notifications/"):
            continue

        resp = handle_jsonrpc(body)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
