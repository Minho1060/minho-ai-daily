from __future__ import annotations

import re
from typing import Any

from ..net import clean_summary, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_json

AI_HINT = re.compile(
    r"\b(ai|llm|llms|gpt|claude|sonnet|opus|codex|gemini|anthropic|openai|deepseek|qwen|llama|mistral|"
    r"agent|agents|agentic|mcp|harness|gpu|cuda|triton|vllm|sglang|inference|quantization|diffusion|"
    r"multimodal|neural|arxiv|rlhf|grpo|post-training|pretraining|reinforcement learning|open weights|"
    r"reasoning|benchmark|eval|coding|transformer|self-improvement|rsi|robotics|world model)\b",
    re.IGNORECASE,
)


def fetch_hackernews(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    max_items = int(source_cfg.get("max_items", 20))
    ai_filter = bool(source_cfg.get("ai_filter", True))
    url = "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=80"
    data = safe_fetch_json(url, timeout=9.0)

    rows: list[dict[str, Any]] = []
    for idx, hit in enumerate(data.get("hits") or [], 1):
        title = clean_summary(str(hit.get("title") or ""), 200)
        if not title:
            continue
        oid = str(hit.get("objectID") or "").strip()
        target_url = normalize_url(hit.get("url")) or (
            f"https://news.ycombinator.com/item?id={oid}" if oid else None
        )
        if not target_url:
            continue
        if ai_filter and not AI_HINT.search(f"{title} {target_url}"):
            continue

        pts = hit.get("points")
        comments = hit.get("num_comments")
        summary = (
            f"Hacker News 讨论（{pts} points，{comments} 条评论）"
            if isinstance(pts, (int, float)) and isinstance(comments, (int, float))
            else "Hacker News 首页工程讨论"
        )
        rows.append(
            {
                "title": title,
                "url": target_url,
                "date": parse_iso_date(hit.get("created_at")),
                "summary": summary,
                "full_text": "",
                "hn_id": oid,
                "heat": int(pts) if isinstance(pts, (int, float)) else None,
                "heat_unit": "pts",
                "author": str(hit.get("author") or ""),
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "community"),
                "entity_keys": extract_entity_keys(target_url, title),
            }
        )
        if len(rows) >= max_items:
            break
    return rows, None
