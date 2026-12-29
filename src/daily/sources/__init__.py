from __future__ import annotations

import concurrent.futures
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import enabled_sources
from ..net import SourceCache, translate_error
from .arxiv import fetch_arxiv
from .builders import fetch_builders_podcasts, fetch_builders_x
from .github_hot import fetch_github_hot
from .hackernews import fetch_hackernews
from .hf_papers import fetch_hf_papers
from .rss_feeds import fetch_rss
from .wechat_mp import fetch_wechat_mp, fetch_wechat_mp_detailed

SourceFetcher = Callable[[dict[str, Any], str], tuple[list[dict[str, Any]], Optional[str]]]

ADAPTER_REGISTRY: dict[str, SourceFetcher] = {
    "hf_papers": fetch_hf_papers,
    "arxiv": fetch_arxiv,
    "hackernews": fetch_hackernews,
    "github_hot": fetch_github_hot,
    "builders_x": fetch_builders_x,
    "builders_podcasts": fetch_builders_podcasts,
    "rss": fetch_rss,
    "wechat_mp": fetch_wechat_mp,
}


def collect_from_sources(
    config: dict[str, Any],
    target_date: str,
    cache_path: Path | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    only_source_ids: list[str] | None = None,
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch all enabled sources concurrently with strict 3-state telemetry: live | cached | failed."""
    sources = enabled_sources(config, only_ids=only_source_ids)
    cache = SourceCache(cache_path) if (use_cache and cache_path) else None
    now_ts = time.time()

    def run_one(src: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        sid = src["id"]
        sname = src.get("name", sid)
        stype = src.get("type", "")
        home_url = str(src.get("home_url") or src.get("url") or "")
        desc = str(src.get("description") or "")
        fetcher = ADAPTER_REGISTRY.get(stype)
        started = time.time()

        def make_meta(
            status: str,
            count: int,
            latency: int,
            note_text: str,
            sub_sources: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            meta: dict[str, Any] = {
                "source_id": sid,
                "source_name": sname,
                "type": stype,
                "tier": src.get("tier", "media"),
                "home_url": home_url,
                "description": desc,
                "status": status,
                "article_count": count,
                "latency_ms": latency,
                "note": note_text,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            if sub_sources:
                meta["sub_sources"] = sub_sources
            return meta

        if fetcher is None:
            return make_meta("failed", 0, 0, f"Unknown source type: {stype}"), []

        is_builtin_wechat = stype == "wechat_mp" and fetcher is fetch_wechat_mp

        if cache and not force_refresh and not is_builtin_wechat:
            fresh_entries = cache.get_fresh(sid, now_ts=now_ts)
            if fresh_entries is not None:
                return make_meta("cached", len(fresh_entries), 0, "served from fresh local cache"), fresh_entries

        try:
            if is_builtin_wechat:
                entries, note, status, sub_sources = fetch_wechat_mp_detailed(
                    src,
                    target_date,
                    cache=cache,
                    force_refresh=force_refresh,
                    now_ts=now_ts,
                )
                latency_ms = int((time.time() - started) * 1000)
                if cache and entries and status == "live":
                    cache.put(sid, entries, now_ts=time.time())
                return make_meta(status, len(entries), latency_ms, note or "", sub_sources=sub_sources), entries

            entries, note = fetcher(src, target_date)
            latency_ms = int((time.time() - started) * 1000)
            if cache and entries:
                cache.put(sid, entries, now_ts=time.time())
            return make_meta("live", len(entries), latency_ms, note or ""), entries
        except Exception as exc:
            latency_ms = int((time.time() - started) * 1000)
            err_msg = translate_error(exc)
            if cache:
                stale_entries, saved_at = cache.get_stale(sid)
                if stale_entries:
                    return (
                        make_meta(
                            "cached",
                            len(stale_entries),
                            latency_ms,
                            f"fallback cache ({saved_at or 'unknown'}) after error: {err_msg}",
                        ),
                        stale_entries,
                    )
            return make_meta("failed", 0, latency_ms, err_msg), []

    raw_entries: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []

    if sources:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(sources))) as pool:
            results = list(pool.map(run_one, sources))
        for meta, entries in results:
            telemetry.append(meta)
            raw_entries.extend(entries)

    if cache:
        try:
            cache.save()
        except OSError:
            pass

    return raw_entries, telemetry
