"""
Four MCP tools: ingest, preview, retrieve, prepare_mcp_handoff.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from microsearch_mcp.bdh import BDHContextStore
from microsearch_mcp.registry import (
    bootstrap_default,
    ensure_iteration,
    iteration_dir,
    load_registry,
    resolve_iteration_id,
    save_registry,
    training_dir,
    training_jsonl_path,
    data_root_from_env,
)

SERVER_NAME = "microsearch-mcp"
SERVER_VERSION = "0.2.0"

_STORE: BDHContextStore | None = None
_STORE_CTX: tuple[str, str] | None = None  # (root str, iteration_id)


def _invalidate_cache() -> None:
    global _STORE, _STORE_CTX
    _STORE = None
    _STORE_CTX = None


def _root_path() -> Path:
    return data_root_from_env()


def get_store(root: Path, iteration_id: str) -> BDHContextStore:
    global _STORE, _STORE_CTX
    key = (str(root), iteration_id)
    if _STORE is None or _STORE_CTX != key:
        idir = iteration_dir(root, iteration_id)
        idir.mkdir(parents=True, exist_ok=True)
        _STORE = BDHContextStore.load_or_empty(idir)
        _STORE_CTX = key
    return _STORE


def _truncate(s: str, max_chars: int) -> tuple[str, bool]:
    if max_chars <= 0 or len(s) <= max_chars:
        return s, False
    return s[: max_chars - 20] + "\n… [truncated]", True


def _doc_index(store: BDHContextStore) -> list[dict[str, Any]]:
    return [{"doc_id": d, "chunk_count": len(cids)} for d, cids in sorted(store.doc_order.items())]


def run_list_iterations(root: Path) -> dict[str, Any]:
    reg = bootstrap_default(root)
    return {
        "data_root": str(root),
        "active_iteration_id": reg.active_iteration_id,
        "iterations": [reg.iterations[k] for k in sorted(reg.iterations.keys())],
    }


def run_activate(root: Path, iteration_id: str) -> dict[str, Any]:
    reg = bootstrap_default(root)
    if iteration_id not in reg.iterations:
        return {"error": f"Unknown iteration_id '{iteration_id}'", "known": sorted(reg.iterations.keys())}
    reg.active_iteration_id = iteration_id
    save_registry(root, reg)
    _invalidate_cache()
    return {"ok": True, "active_iteration_id": iteration_id}


def run_create_iteration(
    root: Path,
    iteration_id: str,
    label: str | None,
    make_active: bool,
    overwrite: bool,
) -> dict[str, Any]:
    reg = load_registry(root)
    if not reg.iterations:
        bootstrap_default(root)
        reg = load_registry(root)
    iid = re.sub(r"[^a-zA-Z0-9._-]+", "-", iteration_id.strip()).strip("-")[:64]
    if not iid:
        return {"error": "create_iteration_id must yield a non-empty slug"}
    idir = iteration_dir(root, iid)
    if idir.exists() and any(idir.iterdir()) and not overwrite:
        if iid in reg.iterations:
            return {"error": f"Iteration '{iid}' already exists. Pass overwrite_iteration=true to reset.", "iteration_id": iid}
    idir.mkdir(parents=True, exist_ok=True)
    if overwrite and (idir / BDHContextStore.GRAPH_NAME).is_file():
        (idir / BDHContextStore.GRAPH_NAME).unlink()
    store = BDHContextStore()
    store.save(idir)
    ensure_iteration(reg, iid, label or iid)
    if make_active:
        reg.active_iteration_id = iid
    save_registry(root, reg)
    _invalidate_cache()
    return {"ok": True, "iteration_id": iid, "active_iteration_id": reg.active_iteration_id}


def run_ingest(
    *,
    root: Path,
    list_iterations: bool = False,
    activate_iteration_id: str | None = None,
    create_iteration_id: str | None = None,
    create_iteration_label: str | None = None,
    make_created_iteration_active: bool = False,
    overwrite_iteration: bool = False,
    iteration_id: str | None = None,
    documents: list[dict[str, Any]] | None = None,
    training_records: list[dict[str, Any]] | None = None,
    chunk_size_chars: int = 500,
) -> dict[str, Any]:
    if list_iterations:
        return run_list_iterations(root)

    if activate_iteration_id:
        return run_activate(root, activate_iteration_id.strip())

    created_id: str | None = None
    if create_iteration_id:
        out = run_create_iteration(
            root,
            create_iteration_id,
            create_iteration_label,
            make_created_iteration_active,
            overwrite_iteration,
        )
        if out.get("error"):
            return out
        created_id = str(out.get("iteration_id") or "")
        if not documents and not training_records:
            return {**out, "note": "Empty iteration created (no documents or training_records)."}

    reg = bootstrap_default(root)
    if iteration_id and str(iteration_id).strip():
        target = resolve_iteration_id(reg, str(iteration_id).strip())
    elif created_id:
        target = resolve_iteration_id(reg, created_id)
    else:
        target = resolve_iteration_id(reg, None)

    idir = iteration_dir(root, target)
    idir.mkdir(parents=True, exist_ok=True)
    store = BDHContextStore.load_or_empty(idir)

    ingested_docs = 0
    new_chunks = 0
    if documents:
        for doc in documents:
            did = str(doc.get("doc_id") or "").strip()
            text = str(doc.get("text") or "")
            if not did or not text.strip():
                return {"error": "Each document needs non-empty doc_id and text"}
            meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
            replace = bool(doc.get("replace", True))
            if replace and did in store.doc_order:
                store.remove_document(did)
            ids = store.ingest_document(
                did,
                text,
                chunk_size_chars=chunk_size_chars,
                extra_metadata=meta,
                replace=False,
            )
            ingested_docs += 1
            new_chunks += len(ids)
        store.save(idir)
        ensure_iteration(reg, target)
        save_registry(root, reg)

    training_written = 0
    if training_records:
        tdir = training_dir(root, target)
        tdir.mkdir(parents=True, exist_ok=True)
        path = training_jsonl_path(root, target)
        with path.open("a", encoding="utf-8") as f:
            for rec in training_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                training_written += 1
        ensure_iteration(reg, target)
        save_registry(root, reg)

    gpath = idir / BDHContextStore.GRAPH_NAME
    if not gpath.is_file() and (ingested_docs > 0 or training_written > 0):
        store.save(idir)

    _invalidate_cache()

    return {
        "ok": True,
        "iteration_id": target,
        "active_iteration_id": reg.active_iteration_id,
        "documents_ingested": ingested_docs,
        "chunks_total": len(store.chunks),
        "training_records_appended": training_written,
        "graph_path": str(idir / BDHContextStore.GRAPH_NAME),
        "training_jsonl": str(training_jsonl_path(root, target)) if training_written else None,
    }


def run_preview(
    root: Path,
    iteration_id: str | None,
    *,
    query: str = "",
    preview_chars: int = 160,
    top_n: int = 8,
    seed_k: int = 5,
) -> dict[str, Any]:
    reg = bootstrap_default(root)
    iid = resolve_iteration_id(reg, iteration_id)
    store = get_store(root, iid)
    chunk_count = len(store.chunks)
    docs = _doc_index(store)
    top_hits: list[dict[str, Any]] = []
    q = (query or "").strip()
    if q and chunk_count:
        ranked = store.retrieve(q, seed_k=seed_k, link_expand_hops=0)
        for score, cid, text in ranked[:top_n]:
            prev, _ = _truncate(text.replace("\n", " "), preview_chars)
            top_hits.append({"chunk_id": cid, "score": round(score, 4), "preview": prev})
    return {
        "pass": 1,
        "iteration_id": iid,
        "active_iteration_id": reg.active_iteration_id,
        "iterations": sorted(reg.iterations.keys()),
        "chunk_count": chunk_count,
        "doc_count": len(docs),
        "docs": docs,
        "query": q,
        "top_hits": top_hits,
    }


def _merge_retrieval(
    store: BDHContextStore,
    queries: list[str],
    *,
    seed_k: int,
    link_expand_hops: int,
) -> list[tuple[float, str, str]]:
    best: dict[str, tuple[float, str, str]] = {}
    for q in queries:
        q = q.strip()
        if not q:
            continue
        for score, cid, text in store.retrieve(q, seed_k=seed_k, link_expand_hops=link_expand_hops):
            prev = best.get(cid)
            if prev is None or score > prev[0]:
                best[cid] = (score, cid, text)
    return sorted(best.values(), key=lambda x: -x[0])


def run_retrieve(
    root: Path,
    iteration_id: str | None,
    *,
    query: str,
    expand: int = 1,
    max_chars: int = 8000,
    refine_query: str | None = None,
    seed_k: int = 5,
    tier: str | None = None,
) -> dict[str, Any]:
    reg = bootstrap_default(root)
    iid = resolve_iteration_id(reg, iteration_id)
    store = get_store(root, iid)
    q = (query or "").strip()
    if not q:
        return {"error": "query is required", "pass_used": None}

    eff_expand = expand
    eff_seed_k = seed_k
    t = (tier or "").strip().lower()
    if t == "deep":
        eff_expand = max(expand, 2)
        eff_seed_k = max(seed_k, 8)

    queries = [q]
    rq = (refine_query or "").strip()
    if rq:
        queries.append(rq)

    pass_used = 3 if (eff_expand >= 2 or bool(rq)) else 2

    merged = _merge_retrieval(store, queries, seed_k=eff_seed_k, link_expand_hops=eff_expand)
    if not merged:
        return {
            "iteration_id": iid,
            "pass_used": pass_used,
            "context_block": "",
            "chunks": [],
            "truncated": False,
            "expand": eff_expand,
            "seed_k": eff_seed_k,
            "tier": tier,
        }

    id_set = {cid for _, cid, _ in merged}
    ordered: list[tuple[float, str, str]] = []
    for doc_id, cids in sorted(store.doc_order.items()):
        for cid in cids:
            if cid in id_set:
                row = next((r for r in merged if r[1] == cid), None)
                if row:
                    ordered.append(row)
    seen = {r[1] for r in ordered}
    for r in merged:
        if r[1] not in seen:
            ordered.append(r)

    blocks = [t for _, _, t in ordered]
    context_block = "\n\n---\n\n".join(blocks)
    context_block, truncated = _truncate(context_block, max_chars)

    chunks_meta = [
        {"chunk_id": cid, "score": round(sc, 4), "text_chars": len(txt)} for sc, cid, txt in ordered
    ]
    return {
        "iteration_id": iid,
        "pass_used": pass_used,
        "context_block": context_block,
        "chunks": chunks_meta,
        "truncated": truncated,
        "expand": eff_expand,
        "seed_k": eff_seed_k,
        "tier": tier,
        "refine_query_used": bool(rq),
    }


_DEFAULT_HANDOFF_RULES: list[dict[str, Any]] = [
    {
        "tool": "getJiraIssue",
        "keywords": ["jira", "ticket", "issue key", "issue-key"],
        "arguments_hints": {"issueKey": "<KEY from user context, e.g. PROJ-123>"},
        "when": "User needs a specific Jira issue by key or id.",
    },
    {
        "tool": "searchJiraIssuesUsingJql",
        "keywords": ["jql", "search issues", "list tickets", "sprint", "backlog"],
        "arguments_hints": {"jql": "<valid JQL>"},
        "when": "User needs a list or filter of Jira issues.",
    },
    {
        "tool": "confluence_get_page",
        "keywords": ["confluence", "wiki page", "documentation page"],
        "arguments_hints": {"pageId": "<page id>", "spaceKey": "<optional>"},
        "when": "User needs Confluence page content.",
    },
    {
        "tool": "vault_read_source",
        "keywords": ["vault", "agent context", "source id", "ingested doc"],
        "arguments_hints": {"source_id": "<vault source id>"},
        "when": "User needs text from the context vault / internal source registry.",
    },
]

_catalog_cache: list[dict[str, Any]] | None = None
_catalog_path: str | None = None


def _load_handoff_catalog() -> list[dict[str, Any]]:
    global _catalog_cache, _catalog_path
    path = os.environ.get("MICROSEARCH_MCP_HANDOFF_CATALOG", "").strip()
    if not path:
        return list(_DEFAULT_HANDOFF_RULES)
    path = str(Path(path).expanduser().resolve())
    if _catalog_cache is not None and _catalog_path == path:
        return _catalog_cache
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tools = raw.get("tools")
    if not isinstance(tools, list):
        raise ValueError('Handoff catalog JSON must have a top-level array "tools"')
    _catalog_cache = tools
    _catalog_path = path
    return _catalog_cache


def run_prepare_mcp_handoff(
    *,
    intent: str,
    bdh_excerpt: str | None = None,
    top_chunk_ids: list[str] | None = None,
    max_suggestions: int = 5,
) -> dict[str, Any]:
    text = (intent or "").strip().lower()
    if bdh_excerpt:
        text += " " + bdh_excerpt[:4000].lower()
    if not text.strip():
        return {"error": "intent is required", "suggested_tools": [], "arguments_hints": [], "rationale": ""}

    try:
        catalog = _load_handoff_catalog()
    except Exception as e:
        return {"error": f"handoff catalog: {e}", "suggested_tools": [], "arguments_hints": [], "rationale": ""}

    list_or_search = any(w in text for w in ("list ", "search ", "find all", "show all", "filter "))

    scored: list[tuple[int, dict[str, Any]]] = []
    for rule in catalog:
        kws = rule.get("keywords") or []
        if not isinstance(kws, list):
            continue
        hits = sum(1 for k in kws if k.lower() in text)
        for k in kws:
            if " " in k and k.lower() in text:
                hits += 1
        tool_name = str(rule.get("tool") or rule.get("name") or "")
        if list_or_search and "jql" in tool_name.lower():
            hits += 2
        if hits:
            scored.append((hits, rule))

    scored.sort(key=lambda x: -x[0])
    picked = [r for _, r in scored[:max_suggestions]]

    if not picked:
        picked = list(_DEFAULT_HANDOFF_RULES)[:2]

    scored_rules = {id(r) for _, r in scored}
    suggested_tools: list[dict[str, Any]] = []
    arguments_hints: list[dict[str, Any]] = []
    for rule in picked:
        name = rule.get("tool") or rule.get("name")
        if not name:
            continue
        suggested_tools.append(
            {
                "tool": name,
                "when": rule.get("when", ""),
                "match": "keyword" if id(rule) in scored_rules else "default",
            }
        )
        hints = rule.get("arguments_hints")
        if isinstance(hints, dict):
            arguments_hints.append({"tool": name, "hints": hints})

    rationale_parts = [
        "Pass 4 handoff: trimmed MCP surface only; host must run tools/call on customer MCPs.",
        f"Intent span: {len(intent)} chars.",
    ]
    if top_chunk_ids:
        rationale_parts.append(f"BDH chunk ids referenced: {', '.join(top_chunk_ids[:8])}.")
    if bdh_excerpt:
        rationale_parts.append("Included short BDH excerpt for lexical alignment with suggestions.")

    return {
        "pass": 4,
        "suggested_tools": suggested_tools,
        "arguments_hints": arguments_hints,
        "rationale": " ".join(rationale_parts),
    }


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "microsearch_ingest",
        "description": "Ingest context documents (chunked into BDH graph) and/or append generic training JSONL records. Manage iterations: list, activate, or create a new iteration. Data lives under MICROSEARCH_DATA_ROOT (default ./data).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "list_iterations": {
                    "type": "boolean",
                    "description": "If true, only return registry (active + all iteration ids).",
                    "default": False,
                },
                "activate_iteration_id": {
                    "type": "string",
                    "description": "Switch active iteration for subsequent preview/retrieve.",
                },
                "create_iteration_id": {
                    "type": "string",
                    "description": "Create a new empty iteration (slug). Fails if exists unless overwrite_iteration.",
                },
                "create_iteration_label": {"type": "string", "description": "Human label stored in registry."},
                "make_created_iteration_active": {
                    "type": "boolean",
                    "default": False,
                    "description": "After create, set as active iteration.",
                },
                "overwrite_iteration": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, reset graph when creating an existing iteration id.",
                },
                "iteration_id": {
                    "type": "string",
                    "description": "Target iteration for ingest (defaults to active).",
                },
                "documents": {
                    "type": "array",
                    "description": "Documents to chunk and merge into the graph. Same doc_id replaces prior content by default.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "doc_id": {"type": "string"},
                            "text": {"type": "string"},
                            "metadata": {"type": "object"},
                            "replace": {
                                "type": "boolean",
                                "default": True,
                                "description": "Replace existing chunks for this doc_id if true.",
                            },
                        },
                        "required": ["doc_id", "text"],
                    },
                },
                "training_records": {
                    "type": "array",
                    "description": "Arbitrary JSON objects appended as JSON Lines under iterations/<id>/training/examples.jsonl",
                    "items": {"type": "object"},
                },
                "chunk_size_chars": {"type": "integer", "default": 500},
            },
            "required": [],
        },
    },
    {
        "name": "microsearch_preview",
        "description": "Pass 1 — index + cheap lexical top hits (no link expansion). Optional iteration_id overrides active.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iteration_id": {"type": "string"},
                "query": {"type": "string"},
                "preview_chars": {"type": "integer", "default": 160},
                "top_n": {"type": "integer", "default": 8},
                "seed_k": {"type": "integer", "default": 5},
            },
            "required": [],
        },
    },
    {
        "name": "microsearch_retrieve",
        "description": "Passes 2–3 — BDH context block with link expansion, caps, optional refine_query and tier ground/deep.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "iteration_id": {"type": "string"},
                "query": {"type": "string"},
                "expand": {"type": "integer", "default": 1},
                "max_chars": {"type": "integer", "default": 8000},
                "refine_query": {"type": "string"},
                "seed_k": {"type": "integer", "default": 5},
                "tier": {"type": "string", "enum": ["ground", "deep"]},
            },
            "required": ["query"],
        },
    },
    {
        "name": "microsearch_prepare_mcp_handoff",
        "description": "Pass 4 — suggest downstream MCP tools + argument hints (no foreign MCP calls). Optional MICROSEARCH_MCP_HANDOFF_CATALOG JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "bdh_excerpt": {"type": "string"},
                "top_chunk_ids": {"type": "array", "items": {"type": "string"}},
                "max_suggestions": {"type": "integer", "default": 5},
            },
            "required": ["intent"],
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any] | None) -> tuple[str, bool]:
    args = arguments or {}
    root = _root_path()
    try:
        if name == "microsearch_ingest":
            docs = args.get("documents")
            if docs is not None and not isinstance(docs, list):
                return json.dumps({"error": "documents must be an array"}), True
            tr = args.get("training_records")
            if tr is not None and not isinstance(tr, list):
                return json.dumps({"error": "training_records must be an array"}), True
            out = run_ingest(
                root=root,
                list_iterations=bool(args.get("list_iterations", False)),
                activate_iteration_id=str(args["activate_iteration_id"]).strip()
                if args.get("activate_iteration_id")
                else None,
                create_iteration_id=str(args["create_iteration_id"]).strip()
                if args.get("create_iteration_id")
                else None,
                create_iteration_label=str(args["create_iteration_label"]).strip()
                if args.get("create_iteration_label")
                else None,
                make_created_iteration_active=bool(args.get("make_created_iteration_active", False)),
                overwrite_iteration=bool(args.get("overwrite_iteration", False)),
                iteration_id=str(args["iteration_id"]).strip() if args.get("iteration_id") else None,
                documents=[dict(x) for x in docs] if isinstance(docs, list) else None,
                training_records=[dict(x) for x in tr] if isinstance(tr, list) else None,
                chunk_size_chars=int(args.get("chunk_size_chars", 500)),
            )
        elif name == "microsearch_preview":
            out = run_preview(
                root,
                str(args["iteration_id"]).strip() if args.get("iteration_id") else None,
                query=str(args.get("query", "")),
                preview_chars=int(args.get("preview_chars", 160)),
                top_n=int(args.get("top_n", 8)),
                seed_k=int(args.get("seed_k", 5)),
            )
        elif name == "microsearch_retrieve":
            rq = args.get("refine_query")
            out = run_retrieve(
                root,
                str(args["iteration_id"]).strip() if args.get("iteration_id") else None,
                query=str(args.get("query", "")),
                expand=int(args.get("expand", 1)),
                max_chars=int(args.get("max_chars", 8000)),
                refine_query=str(rq) if rq is not None else None,
                seed_k=int(args.get("seed_k", 5)),
                tier=str(args.get("tier")) if args.get("tier") else None,
            )
        elif name == "microsearch_prepare_mcp_handoff":
            tc = args.get("top_chunk_ids")
            ids = [str(x) for x in tc] if isinstance(tc, list) else None
            be = args.get("bdh_excerpt")
            out = run_prepare_mcp_handoff(
                intent=str(args.get("intent", "")),
                bdh_excerpt=str(be) if be is not None else None,
                top_chunk_ids=ids,
                max_suggestions=int(args.get("max_suggestions", 5)),
            )
        else:
            return json.dumps({"error": f"Unknown tool: {name}"}), True

        if isinstance(out, dict) and out.get("error"):
            return json.dumps(out, indent=2), True
        return json.dumps(out, indent=2), False
    except FileNotFoundError as e:
        return json.dumps({"error": str(e)}), True
    except ValueError as e:
        return json.dumps({"error": str(e)}), True
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"}), True


def handle_jsonrpc(body: dict[str, Any]) -> dict[str, Any]:
    msg_id = body.get("id")
    method = body.get("method")
    params = body.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_SCHEMA}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not name:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "Missing name"}}
        text, is_error = execute_tool(name, arguments)
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": text}], "isError": is_error},
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }
