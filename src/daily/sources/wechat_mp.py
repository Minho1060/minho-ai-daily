from __future__ import annotations

import json
import os
import time
from typing import Any

from ..net import SourceCache, clean_summary, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_text, translate_error
from .rss_feeds import parse_rss_or_atom


def _resolve_account_urls(account: dict[str, Any], base_url: str) -> list[str]:
    urls: list[str] = []
    direct = str(account.get("feed_url") or "").strip()
    if direct:
        urls.append(direct)
    for fb in account.get("fallback_urls") or []:
        fbs = str(fb or "").strip()
        if fbs and fbs not in urls:
            urls.append(fbs)
    feed_id = str(account.get("feed_id") or "").strip()
    if feed_id and base_url:
        fmt = str(account.get("format") or "atom").strip().lstrip(".")
        suffix = f".{fmt}" if fmt and not feed_id.endswith(f".{fmt}") else ""
        derived = f"{base_url.rstrip('/')}/{feed_id}{suffix}"
        if derived not in urls:
            urls.append(derived)
    return urls


def _parse_json_feed(raw_text: str, account: dict[str, Any], source_cfg: dict[str, Any], max_items: int) -> list[dict[str, Any]]:
    data = json.loads(raw_text)
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("JSON feed missing 'items' array")

    acct_name = str(account.get("name") or "公众号").strip()
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items[:max_items], 1):
        if not isinstance(item, dict):
            continue
        title = clean_summary(str(item.get("title") or ""), 200)
        link = normalize_url(item.get("url") or item.get("external_url") or item.get("id"))
        if not title or not link:
            continue
        raw_parts = [
            clean_summary(str(item.get(k) or ""), 1800)
            for k in ("content_text", "content_html", "summary")
            if item.get(k)
        ]
        full_text = max(raw_parts, key=len, default="")
        short_lead = clean_summary(str(item.get("summary") or ""), 240) or clean_summary(full_text, 240)
        pub_date = parse_iso_date(item.get("date_published") or item.get("date_modified"))
        rows.append(
            {
                "title": title,
                "url": link,
                "date": pub_date,
                "summary": short_lead,
                "full_text": full_text,
                "heat": None,
                "heat_unit": "",
                "author": acct_name,
                "rank": idx,
                "source_id": f"{source_cfg['id']}:{acct_name}",
                "source_name": f"公众号 · {acct_name}",
                "tier": source_cfg.get("tier", "media"),
                "entity_keys": extract_entity_keys(link, f"{title} {full_text[:1000]}"),
            }
        )
    return rows


def fetch_wechat_mp_detailed(
    source_cfg: dict[str, Any],
    target_date: str,
    *,
    cache: SourceCache | None = None,
    force_refresh: bool = False,
    now_ts: float | None = None,
) -> tuple[list[dict[str, Any]], str | None, str, list[dict[str, Any]]]:
    """
    Fetch articles from user-selected WeChat Official Accounts with per-account health tracking
    and independent per-account cache fallback so partial failures (e.g. expired we-mp-rss auth)
    surface explicitly as `degraded` instead of being masked by healthy public bridges.
    """
    accounts = [
        a for a in (source_cfg.get("accounts") or [])
        if isinstance(a, dict) and a.get("enabled", True)
    ]
    if not accounts:
        return [], "尚未启用具体公众号（在 site.config.json 或 site.config.local.json 中添加）", "live", []

    base_env = str(source_cfg.get("feed_base_url_env") or "WECHAT_RSS_BASE_URL").strip()
    base_url = (os.environ.get(base_env) or str(source_cfg.get("feed_base_url") or "")).strip()

    auth_env = str(source_cfg.get("auth_token_env") or "WECHAT_RSS_AUTH_TOKEN").strip()
    auth_token = os.environ.get(auth_env, "").strip()
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None

    max_per_acct = int(source_cfg.get("max_items_per_account", 8))
    all_rows: list[dict[str, Any]] = []
    issue_notes: list[str] = []
    sub_sources: list[dict[str, Any]] = []
    ok_live = 0
    ok_fresh_cache = 0
    abnormal_count = 0

    for acct in accounts:
        acct_name = str(acct.get("name") or "未命名公众号").strip()
        sub_key = f"{source_cfg['id']}:{acct_name}"

        if cache and not force_refresh:
            fresh_rows = cache.get_fresh(sub_key, now_ts=now_ts)
            if fresh_rows is not None:
                ok_fresh_cache += 1
                all_rows.extend(fresh_rows)
                sub_sources.append(
                    {
                        "name": acct_name,
                        "status": "cached",
                        "article_count": len(fresh_rows),
                        "note": "served from fresh local cache",
                    }
                )
                continue

        urls = _resolve_account_urls(acct, base_url)
        if not urls:
            abnormal_count += 1
            err_reason = f"缺少 feed_url 或 {base_env}+feed_id"
            stale_rows, saved_at = cache.get_stale(sub_key) if cache else (None, None)
            if stale_rows:
                all_rows.extend(stale_rows)
                sub_note = f"{err_reason}，已回退缓存 ({saved_at or 'unknown'})"
                sub_status = "cached"
                cnt = len(stale_rows)
            else:
                sub_note = err_reason
                sub_status = "failed"
                cnt = 0
            issue_notes.append(f"{acct_name}: {sub_note}")
            sub_sources.append({"name": acct_name, "status": sub_status, "article_count": cnt, "note": sub_note})
            continue

        last_exc: Exception | None = None
        fetched_rows: list[dict[str, Any]] = []
        for url in urls:
            try:
                raw_text = safe_fetch_text(url, timeout=10.0, extra_headers=headers)
                stripped = raw_text.lstrip()
                if stripped.startswith("{"):
                    rows = _parse_json_feed(raw_text, acct, source_cfg, max_per_acct)
                else:
                    sub_cfg = {
                        "id": sub_key,
                        "name": f"公众号 · {acct_name}",
                        "tier": source_cfg.get("tier", "media"),
                        "max_items": max_per_acct,
                    }
                    rows = parse_rss_or_atom(raw_text, url, sub_cfg)
                    for r in rows:
                        r["author"] = r.get("author") or acct_name
                if rows:
                    fetched_rows = rows
                    last_exc = None
                    break
            except Exception as exc:
                last_exc = exc

        if fetched_rows:
            ok_live += 1
            all_rows.extend(fetched_rows)
            if cache:
                cache.put(sub_key, fetched_rows, now_ts=time.time())
            sub_sources.append(
                {
                    "name": acct_name,
                    "status": "live",
                    "article_count": len(fetched_rows),
                    "note": "",
                }
            )
        else:
            abnormal_count += 1
            err_reason = translate_error(last_exc) if last_exc is not None else "返回空订阅流 (0 条)"
            stale_rows, saved_at = cache.get_stale(sub_key) if cache else (None, None)
            if stale_rows:
                all_rows.extend(stale_rows)
                sub_note = f"回退缓存 ({saved_at or 'unknown'}): {err_reason}"
                sub_status = "cached"
                cnt = len(stale_rows)
            else:
                sub_note = err_reason
                sub_status = "failed"
                cnt = 0
            issue_notes.append(f"{acct_name}: {sub_note}")
            sub_sources.append({"name": acct_name, "status": sub_status, "article_count": cnt, "note": sub_note})

    total = len(accounts)
    if abnormal_count == 0:
        if ok_live == total:
            return all_rows, f"{ok_live}/{total} 个公众号已拉取", "live", sub_sources
        overall_status = "cached" if ok_live == 0 else "live"
        return all_rows, f"{ok_live + ok_fresh_cache}/{total} 个公众号已就绪", overall_status, sub_sources

    if ok_live > 0:
        summary_note = f"{ok_live}/{total} 个公众号实时正常；异常: {'; '.join(issue_notes[:3])}"
        return all_rows, summary_note, "degraded", sub_sources

    if all_rows:
        summary_note = f"0/{total} 个公众号实时正常，已回退子源缓存（{'; '.join(issue_notes[:3])}）"
        return all_rows, summary_note, "cached", sub_sources

    raise RuntimeError("; ".join(issue_notes[:4]))


def fetch_wechat_mp(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    """2-tuple adapter entry point preserving backward compatibility with direct callers."""
    rows, note, _, _ = fetch_wechat_mp_detailed(source_cfg, target_date)
    return rows, note
