from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import DEFAULT_KINDS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "site.config.json"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    local_override = path.with_name("site.config.local.json")
    if local_override.exists():
        override = json.loads(local_override.read_text(encoding="utf-8"))
        if isinstance(override, dict):
            config = deep_merge(config, override)

    config.setdefault("kinds", list(DEFAULT_KINDS))
    config.setdefault("tracks", [])
    config.setdefault("sources", [])
    config.setdefault("ranking", {})
    config.setdefault("curation", {})
    config.setdefault("llm", {})
    return config


def track_names(config: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for t in config.get("tracks") or []:
        if isinstance(t, dict) and t.get("name"):
            names.append(str(t["name"]))
        elif isinstance(t, str) and t.strip():
            names.append(t.strip())
    return names


def enabled_sources(
    config: dict[str, Any],
    only_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    wanted = {s.strip() for s in (only_ids or []) if s.strip()}
    selected: list[dict[str, Any]] = []
    for src in config.get("sources") or []:
        if not isinstance(src, dict):
            continue
        sid = str(src.get("id") or "").strip()
        if not sid:
            continue
        if wanted:
            if sid in wanted:
                selected.append(src)
        elif src.get("enabled", True):
            selected.append(src)
    return selected
