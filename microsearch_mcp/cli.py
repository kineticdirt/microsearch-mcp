"""CLI: batch ingest files + run stdio/http server."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from microsearch_mcp.bdh import BDHContextStore
from microsearch_mcp.registry import (
    bootstrap_default,
    ensure_iteration,
    iteration_dir,
    resolve_iteration_id,
    save_registry,
    data_root_from_env,
)
def cmd_ingest_files(args: argparse.Namespace) -> int:
    root = Path(args.data_root).expanduser().resolve() if args.data_root else data_root_from_env()
    reg = bootstrap_default(root)
    iid = resolve_iteration_id(reg, args.iteration_id)

    idir = iteration_dir(root, iid)
    idir.mkdir(parents=True, exist_ok=True)
    store = BDHContextStore.load_or_empty(idir)

    paths: list[Path] = []
    for t in args.text or []:
        paths.append(Path(t).expanduser().resolve())
    for m in args.manifest or []:
        repo = Path(args.repo_root).expanduser().resolve() if args.repo_root else Path.cwd()
        raw = Path(m).expanduser().resolve().read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (repo / p).resolve()
            if p.is_file():
                paths.append(p)

    if not paths:
        print("No files to ingest.", file=sys.stderr)
        return 1

    doc_ids = args.doc_id
    if doc_ids and len(doc_ids) != len(paths):
        print("--doc-id count must match --text/--manifest files", file=sys.stderr)
        return 1

    for i, p in enumerate(paths):
        did = doc_ids[i] if doc_ids else p.stem
        if args.replace or did in store.doc_order:
            store.remove_document(did)
        raw = p.read_text(encoding="utf-8", errors="replace")
        store.ingest_document(
            did,
            raw,
            chunk_size_chars=args.chunk_chars,
            extra_metadata={"source_path": str(p)},
            replace=False,
        )
        print(f"Ingested {p.name} -> {did}", flush=True)

    store.save(idir)
    ensure_iteration(reg, iid)
    save_registry(root, reg)
    print(f"Saved {len(store.chunks)} chunks -> {idir / BDHContextStore.GRAPH_NAME}", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="microsearch-mcp", description="MicroSearch MCP server + CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run MCP server")
    p_srv.add_argument("transport", choices=["stdio", "http"], help="stdio (default MCP) or HTTP /mcp")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8777)

    p_in = sub.add_parser("ingest-files", help="Ingest text files into an iteration (batch)")
    p_in.add_argument("--data-root", type=Path, default=None, help="Default: env MICROSEARCH_DATA_ROOT or ./data")
    p_in.add_argument("--iteration-id", type=str, default=None, help="Target iteration (default: active)")
    p_in.add_argument("--text", type=Path, action="append", help="File path (repeatable)")
    p_in.add_argument("--manifest", type=Path, action="append", help="Manifest of paths, one per line")
    p_in.add_argument("--repo-root", type=Path, default=None, help="Resolve relative manifest paths")
    p_in.add_argument("--doc-id", action="append", default=None)
    p_in.add_argument("--chunk-chars", type=int, default=500)
    p_in.add_argument("--replace", action="store_true", help="Replace docs even if new")

    args = ap.parse_args()

    if args.cmd == "serve":
        if args.transport == "stdio":
            from microsearch_mcp.server_stdio import main as stdio_main

            stdio_main()
        else:
            try:
                import uvicorn
            except ImportError:
                print("HTTP server needs: pip install 'microsearch-mcp[http]'", file=sys.stderr)
                sys.exit(1)
            uvicorn.run(
                "microsearch_mcp.http_app:app",
                host=args.host,
                port=args.port,
                factory=False,
            )
        return

    if args.cmd == "ingest-files":
        sys.exit(cmd_ingest_files(args))


if __name__ == "__main__":
    main()
