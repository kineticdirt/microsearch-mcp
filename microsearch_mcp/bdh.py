"""
BDH-style chunk graph: ingest, linked next/prev, lexical retrieve + expansion.
Standalone copy (no retrieval-eval dependency).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def score_chunk(query_terms: set[str], chunk: str) -> float:
    if not query_terms:
        return 0.0
    terms = set(tokenize(chunk))
    if not terms:
        return 0.0
    overlap = len(query_terms & terms)
    return overlap / (len(query_terms) ** 0.5 + 1e-6)


def _chunk_text_by_words(text: str, chunk_size_chars: int = 500) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_size = 0
    for word in words:
        word_size = len(word) + 1
        if current_size + word_size > chunk_size_chars and current:
            chunks.append(" ".join(current))
            current = [word]
            current_size = word_size
        else:
            current.append(word)
            current_size += word_size
    if current:
        chunks.append(" ".join(current))
    return chunks if chunks else ([text.strip()] if text.strip() else [])


@dataclass
class BDHChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    prev_id: str | None
    next_id: str | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> BDHChunk:
        return BDHChunk(
            chunk_id=d["chunk_id"],
            doc_id=d["doc_id"],
            chunk_index=d["chunk_index"],
            text=d["text"],
            prev_id=d.get("prev_id"),
            next_id=d.get("next_id"),
            metadata=d.get("metadata") or {},
        )


class BDHContextStore:
    GRAPH_NAME = "bdh_graph.json"

    def __init__(self) -> None:
        self.chunks: dict[str, BDHChunk] = {}
        self.doc_order: dict[str, list[str]] = {}

    def remove_document(self, doc_id: str) -> None:
        """Drop all chunks for doc_id (for re-ingest / replace)."""
        cids = self.doc_order.pop(doc_id, [])
        for cid in cids:
            self.chunks.pop(cid, None)

    def ingest_document(
        self,
        doc_id: str,
        text: str,
        *,
        chunk_size_chars: int = 500,
        extra_metadata: dict[str, Any] | None = None,
        replace: bool = False,
    ) -> list[str]:
        if replace:
            self.remove_document(doc_id)
        parts = _chunk_text_by_words(text, chunk_size_chars)
        ids: list[str] = []
        base_meta = dict(extra_metadata or {})
        base_meta.setdefault("ingested_at", datetime.now(timezone.utc).isoformat())

        for i, part in enumerate(parts):
            cid = f"{doc_id}::{i}"
            prev_id = ids[-1] if ids else None
            ch = BDHChunk(
                chunk_id=cid,
                doc_id=doc_id,
                chunk_index=i,
                text=part,
                prev_id=prev_id,
                next_id=None,
                metadata={**base_meta, "chunk_chars": len(part)},
            )
            self.chunks[cid] = ch
            ids.append(cid)
            if prev_id and prev_id in self.chunks:
                self.chunks[prev_id].next_id = cid

        self.doc_order[doc_id] = ids
        return ids

    def iter_chunk_texts(self) -> Iterator[tuple[str, str]]:
        for cid, ch in self.chunks.items():
            yield cid, ch.text

    def _expand_neighbors(self, seed_ids: set[str], hops: int) -> set[str]:
        if hops <= 0:
            return set(seed_ids)
        out = set(seed_ids)
        frontier = set(seed_ids)
        for _ in range(hops):
            nxt: set[str] = set()
            for cid in frontier:
                ch = self.chunks.get(cid)
                if not ch:
                    continue
                if ch.prev_id:
                    nxt.add(ch.prev_id)
                if ch.next_id:
                    nxt.add(ch.next_id)
            nxt -= out
            out |= nxt
            frontier = nxt
            if not frontier:
                break
        return out

    def retrieve(
        self,
        query: str,
        *,
        seed_k: int = 5,
        link_expand_hops: int = 1,
    ) -> list[tuple[float, str, str]]:
        q_terms = set(tokenize(query))
        if not self.chunks:
            return []

        scored: list[tuple[float, str]] = []
        for cid, ch in self.chunks.items():
            s = score_chunk(q_terms, ch.text)
            scored.append((s, cid))
        scored.sort(key=lambda x: -x[0])
        seeds = [cid for _, cid in scored[:seed_k] if _ > 0]
        if not seeds:
            seeds = [cid for _, cid in scored[: max(1, seed_k)]]

        expanded = self._expand_neighbors(set(seeds), link_expand_hops)
        final_scored: list[tuple[float, str, str]] = []
        for cid in expanded:
            ch = self.chunks[cid]
            s = score_chunk(q_terms, ch.text)
            final_scored.append((s, cid, ch.text))
        final_scored.sort(key=lambda x: -x[0])
        return final_scored

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunks": {cid: ch.to_dict() for cid, ch in self.chunks.items()},
            "doc_order": self.doc_order,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        (cache_dir / self.GRAPH_NAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, cache_dir: Path) -> BDHContextStore:
        path = cache_dir / cls.GRAPH_NAME
        if not path.is_file():
            raise FileNotFoundError(f"No BDH graph at {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        for cid, d in raw.get("chunks", {}).items():
            store.chunks[cid] = BDHChunk.from_dict(d)
        store.doc_order = {k: list(v) for k, v in raw.get("doc_order", {}).items()}
        return store

    @classmethod
    def load_or_empty(cls, cache_dir: Path) -> BDHContextStore:
        p = cache_dir / cls.GRAPH_NAME
        if p.is_file():
            return cls.load(cache_dir)
        return cls()
