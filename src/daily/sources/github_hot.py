from __future__ import annotations

import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any

from ..net import clean_summary, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_json, safe_fetch_text

AI_REPO_HINT = re.compile(
    r"\b(ai|llm|agent|agents|agentic|mcp|harness|rag|rlhf|grpo|vllm|sglang|cuda|triton|"
    r"inference|quantization|diffusion|transformer|multimodal|eval|benchmark|claude|"
    r"codex|gemini|deepseek|qwen|openai|anthropic|mlx|gguf|ollama|skill|memory|rsi)\b",
    re.IGNORECASE,
)


def _fetch_recent_created_api(source_cfg: dict[str, Any], target_date: str, limit: int) -> list[dict[str, Any]]:
    """Fetch newly created AI repositories (last 30 days) sorted by stars to avoid evergreen legacy repos."""
    lookback_days = int(source_cfg.get("new_repo_days", 30))
    try:
        base_dt = datetime.strptime(target_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        base_dt = datetime.now(timezone.utc)
    since = (base_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    query = f"llm OR agent OR mcp OR inference OR diffusion created:>={since} stars:>=30"
    params = urllib.parse.urlencode(
        {
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": str(min(limit + 5, 25)),
        }
    )
    url = f"https://api.github.com/search/repositories?{params}"
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    data = safe_fetch_json(url, timeout=10.0, extra_headers=headers)
    items = data.get("items")
    if not isinstance(items, list):
        raise ValueError("Unexpected GitHub Search API response")

    rows: list[dict[str, Any]] = []
    for idx, repo in enumerate(items[:limit], 1):
        full_name = str(repo.get("full_name") or "").strip()
        repo_url = normalize_url(repo.get("html_url"))
        if not full_name or not repo_url:
            continue
        desc = clean_summary(str(repo.get("description") or ""), 220)
        stars = repo.get("stargazers_count")
        lang = str(repo.get("language") or "").strip()
        summary_parts = [p for p in (desc, f"Language: {lang}" if lang else "") if p]
        rows.append(
            {
                "title": f"{full_name}: {desc[:90]}" if desc else full_name,
                "url": repo_url,
                "date": parse_iso_date(repo.get("created_at") or repo.get("pushed_at")),
                "summary": " | ".join(summary_parts) or "New GitHub AI open-source repository",
                "full_text": " | ".join(summary_parts) or "",
                "heat": int(stars) if isinstance(stars, (int, float)) else None,
                "heat_unit": "stars",
                "author": full_name.split("/")[0],
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "opensource"),
                "entity_keys": extract_entity_keys(repo_url),
            }
        )
    return rows


def _fetch_via_trending_html(source_cfg: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    page = safe_fetch_text("https://github.com/trending", timeout=9.0)
    blocks = re.findall(r'<article class="Box-row">[\s\S]*?</article>', page)
    rows: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks[:30], 1):
        m_href = re.search(r'<h2[\s\S]*?<a[^>]*href="([^"]+)"', block)
        if not m_href:
            continue
        href = m_href.group(1).strip()
        repo_slug = href.lstrip("/")
        repo_url = normalize_url(href, "https://github.com/")
        if not repo_url:
            continue
        m_desc = re.search(r'<p class="[^"]*">([\s\S]*?)</p>', block)
        desc = clean_summary(m_desc.group(1) if m_desc else "", 220)
        m_stars = re.search(r"([\d,]+)\s+stars?\s+today", block)
        stars_today = int(m_stars.group(1).replace(",", "")) if m_stars else None
        if not AI_REPO_HINT.search(f"{repo_slug} {desc}") and (stars_today or 0) < 400:
            continue
        rows.append(
            {
                "title": f"{repo_slug}: {desc[:90]}" if desc else repo_slug,
                "url": repo_url,
                "date": None,
                "summary": desc or "GitHub Trending open-source repository",
                "full_text": desc,
                "heat": stars_today,
                "heat_unit": "stars today",
                "author": repo_slug.split("/")[0],
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "opensource"),
                "entity_keys": extract_entity_keys(repo_url),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def fetch_github_hot(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    """Combine GitHub Trending (daily rising AI repos) with newly created high-star repos (30d)."""
    max_items = int(source_cfg.get("max_items", 20))
    half = max(6, max_items // 2)
    notes: list[str] = []
    combined: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    trending_err: Exception | None = None
    try:
        for row in _fetch_via_trending_html(source_cfg, half):
            if row["url"] not in seen_urls:
                seen_urls.add(row["url"])
                combined.append(row)
    except Exception as exc:
        trending_err = exc
        notes.append(f"Trending unavailable ({exc})")

    api_err: Exception | None = None
    try:
        remaining = max(half, max_items - len(combined))
        for row in _fetch_recent_created_api(source_cfg, target_date, remaining):
            if row["url"] not in seen_urls:
                seen_urls.add(row["url"])
                combined.append(row)
    except Exception as exc:
        api_err = exc
        notes.append(f"New-repo API unavailable ({exc})")

    if not combined:
        raise RuntimeError(f"Both GitHub Trending and Search API failed: {trending_err}; {api_err}")

    trimmed = combined[:max_items]
    for idx, row in enumerate(trimmed, 1):
        row["rank"] = idx
    return trimmed, ("; ".join(notes) if notes else None)
