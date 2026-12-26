from __future__ import annotations

import urllib.parse
from typing import Any

from ..net import clean_summary, extract_entity_keys, parse_iso_date, safe_fetch_json


def fetch_hf_papers(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    max_items = int(source_cfg.get("max_items", 25))
    url = f"https://huggingface.co/api/daily_papers?limit={max(max_items, 25)}"
    data = safe_fetch_json(url, timeout=9.0)
    if not isinstance(data, list):
        raise ValueError("Unexpected HF Daily Papers payload")

    rows: list[dict[str, Any]] = []
    for item in data:
        paper = item.get("paper") or {}
        pid = str(paper.get("id") or "").strip()
        title = clean_summary(str(paper.get("title") or ""), 200)
        if not pid or not title:
            continue
        paper_url = f"https://huggingface.co/papers/{urllib.parse.quote(pid)}"
        raw_summary = str(paper.get("summary") or item.get("summary") or "")
        summary = clean_summary(raw_summary, 260)
        full_text = clean_summary(raw_summary, 1800)
        github_repo = str(paper.get("githubRepo") or "").strip()
        upvotes = paper.get("upvotes")

        keys = set(extract_entity_keys(paper_url, f"{full_text} {github_repo}"))
        keys.add(f"arxiv:{pid}")

        authors = paper.get("authors") or []
        author_names = [
            str(a.get("name") or "").strip()
            for a in authors[:3]
            if isinstance(a, dict) and a.get("name")
        ]
        rows.append(
            {
                "title": title,
                "url": paper_url,
                "date": parse_iso_date(paper.get("publishedAt") or item.get("publishedAt")),
                "summary": summary,
                "full_text": full_text,
                "heat": int(upvotes) if isinstance(upvotes, (int, float)) else None,
                "heat_unit": "upvotes",
                "author": ", ".join(author_names),
                "rank": 0,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "papers"),
                "entity_keys": sorted(keys),
            }
        )

    rows.sort(key=lambda r: r.get("heat") or 0, reverse=True)
    trimmed = rows[:max_items]
    for idx, row in enumerate(trimmed, 1):
        row["rank"] = idx
    return trimmed, None
