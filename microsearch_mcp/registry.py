"""Multi-iteration layout under a data root."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REGISTRY_NAME = "registry.json"


@dataclass
class Registry:
    active_iteration_id: str = "default"
    iterations: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"active_iteration_id": self.active_iteration_id, "iterations": dict(sorted(self.iterations.items()))}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Registry:
        return cls(
            active_iteration_id=str(d.get("active_iteration_id") or "default"),
            iterations=dict(d.get("iterations") or {}),
        )


def data_root_from_env(explicit: Path | None = None) -> Path:
    import os

    if explicit is not None:
        return explicit.expanduser().resolve()
    raw = os.environ.get("MICROSEARCH_DATA_ROOT", "").strip()
    if not raw:
        return Path.cwd() / "data"
    return Path(raw).expanduser().resolve()


def registry_path(root: Path) -> Path:
    return root / REGISTRY_NAME


def iteration_dir(root: Path, iteration_id: str) -> Path:
    return root / "iterations" / iteration_id


def training_dir(root: Path, iteration_id: str) -> Path:
    return iteration_dir(root, iteration_id) / "training"


def training_jsonl_path(root: Path, iteration_id: str) -> Path:
    return training_dir(root, iteration_id) / "examples.jsonl"


def load_registry(root: Path) -> Registry:
    p = registry_path(root)
    if not p.is_file():
        return Registry()
    return Registry.from_json(json.loads(p.read_text(encoding="utf-8")))


def save_registry(root: Path, reg: Registry) -> None:
    root.mkdir(parents=True, exist_ok=True)
    registry_path(root).write_text(json.dumps(reg.to_json(), indent=2), encoding="utf-8")


def ensure_iteration(reg: Registry, iteration_id: str, label: str | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    if iteration_id not in reg.iterations:
        reg.iterations[iteration_id] = {
            "id": iteration_id,
            "label": label or iteration_id,
            "created_at": now,
            "updated_at": now,
        }
    else:
        reg.iterations[iteration_id]["updated_at"] = now
        if label:
            reg.iterations[iteration_id]["label"] = label


def resolve_iteration_id(reg: Registry, requested: str | None) -> str:
    if requested and requested.strip():
        iid = requested.strip()
        if iid not in reg.iterations:
            raise ValueError(f"Unknown iteration_id '{iid}'. Known: {sorted(reg.iterations.keys())}")
        return iid
    aid = reg.active_iteration_id
    if aid not in reg.iterations:
        raise ValueError(f"Active iteration '{aid}' missing from registry. Fix registry.json or set MICROSEARCH_DATA_ROOT.")
    return aid


def bootstrap_default(root: Path) -> Registry:
    reg = load_registry(root)
    if not reg.iterations:
        ensure_iteration(reg, "default", "default")
        reg.active_iteration_id = "default"
        idir = iteration_dir(root, "default")
        idir.mkdir(parents=True, exist_ok=True)
        save_registry(root, reg)
    if reg.active_iteration_id not in reg.iterations:
        first = sorted(reg.iterations.keys())[0]
        reg.active_iteration_id = first
        save_registry(root, reg)
    return reg
