from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .net import extract_entity_keys, normalize_url

STOP_BIGRAMS = {
    "我们", "你们", "他们", "这个", "那个", "一个", "什么", "怎么", "可以",
    "没有", "不是", "就是", "因为", "所以", "如果", "但是", "还是", "已经", "自己",
    "今日", "最新", "正式", "宣布", "表示", "发布", "推出", "报道", "消息",
}

TIER_PRIORITY = {
    "papers": 4,
    "official": 4,
    "builders": 3,
    "opensource": 3,
    "engineering": 3,
    "community": 2,
    "media": 1,
}


def tokenize(text: str) -> set[str]:
    out: set[str] = set()
    lower = (text or "").lower()
    for word in re.findall(r"[a-z0-9][a-z0-9+#.-]{1,}", lower):
        out.add(word)
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", lower):
        for i in range(len(run) - 1):
            pair = run[i : i + 2]
            if pair not in STOP_BIGRAMS:
                out.add(pair)
    return out


def token_found(token: str, have: set[str]) -> bool:
    if token in have:
        return True
    if re.match(r"^[a-z0-9]", token) and len(token) >= 4:
        return any(w.startswith(token) for w in have)
    return False


def title_similarity(a: str, b: str) -> float:
    left = tokenize(a)
    right = tokenize(b)
    if not left or not right:
        return 0.0
    inter = len(left & right)
    if inter < 2:
        return 0.0
    return inter / (len(left) + len(right) - inter)


def load_recent_history(
    data_daily_dir: Path | None,
    target_date: str,
    lookback_days: int = 4,
) -> tuple[set[str], set[str]]:
    """Load canonical entity keys and normalized URLs from the previous N days (excluding target_date)."""
    recent_keys: set[str] = set()
    recent_urls: set[str] = set()
    if not data_daily_dir or not data_daily_dir.exists() or lookback_days <= 0:
        return recent_keys, recent_urls

    try:
        target_dt = datetime.strptime(target_date, "%Y-%m-%d").date()
    except ValueError:
        return recent_keys, recent_urls

    for offset in range(1, lookback_days + 1):
        day_str = (target_dt - timedelta(days=offset)).isoformat()
        fpath = data_daily_dir / f"{day_str}.json"
        if not fpath.exists():
            continue
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        for item in payload.get("items") or []:
            purl = normalize_url(item.get("primary_url"))
            if purl:
                recent_urls.add(purl)
            for k in item.get("entity_keys") or []:
                recent_keys.add(str(k).lower())
            for src in item.get("sources") or []:
                surl = normalize_url(src.get("url"))
                if surl:
                    recent_urls.add(surl)
                for k in extract_entity_keys(surl):
                    recent_keys.add(k)
    return recent_keys, recent_urls


def normalize_source_heats(entries: list[dict[str, Any]]) -> list[float | None]:
    by_source: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        by_source.setdefault(str(entry.get("source_id") or "unknown"), []).append(idx)

    norm_heats: list[float | None] = [None] * len(entries)
    for indices in by_source.values():
        logs: list[float | None] = []
        for idx in indices:
            h = entries[idx].get("heat")
            if isinstance(h, (int, float)) and h >= 0:
                logs.append(math.log1p(float(h)))
            else:
                logs.append(None)
        known = [v for v in logs if v is not None]
        if not known:
            continue
        lo, hi = min(known), max(known)
        for idx, val in zip(indices, logs):
            if val is None:
                continue
            if hi > lo:
                norm_heats[idx] = (val - lo) / (hi - lo)
            else:
                norm_heats[idx] = 0.5 if val > 0 else 0.0
    return norm_heats


def deduplicate_entries(
    entries: list[dict[str, Any]],
    jaccard_threshold: float = 0.45,
    recent_entity_keys: set[str] | None = None,
    recent_urls: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Merge cross-source duplicate items via Union-Find across three signals:
    1. Canonical entity keys (arxiv:<id>, github:<owner>/<repo>) — enables cross-lingual merges
    2. Exact normalized URL
    3. Tokenized title Jaccard similarity >= jaccard_threshold (with >= 2 shared tokens)
    """
    n = len(entries)
    if n == 0:
        return []

    recent_keys = recent_entity_keys or set()
    recent_url_set = recent_urls or set()
    norm_heats = normalize_source_heats(entries)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    norm_urls: list[str | None] = []
    entity_sets: list[set[str]] = []
    token_sets: list[set[str]] = []

    url_first: dict[str, int] = {}
    entity_first: dict[str, int] = {}

    for idx, entry in enumerate(entries):
        nurl = normalize_url(entry.get("url"))
        norm_urls.append(nurl)

        ekeys = set(str(k).lower() for k in (entry.get("entity_keys") or []))
        ekeys.update(extract_entity_keys(nurl, f"{entry.get('title', '')} {entry.get('summary', '')}"))
        entity_sets.append(ekeys)
        token_sets.append(tokenize(str(entry.get("title") or "")))

        if nurl:
            if nurl in url_first:
                union(url_first[nurl], idx)
            else:
                url_first[nurl] = idx

        for ek in ekeys:
            if ek in entity_first:
                union(entity_first[ek], idx)
            else:
                entity_first[ek] = idx

    for i in range(n):
        ti = token_sets[i]
        if len(ti) < 2:
            continue
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            # Never merge two items that explicitly carry disjoint canonical entity IDs
            # (e.g., two different arXiv papers or two different GitHub repos with similar titles).
            if entity_sets[i] and entity_sets[j] and entity_sets[i].isdisjoint(entity_sets[j]):
                continue
            tj = token_sets[j]
            if len(tj) < 2:
                continue
            inter = len(ti & tj)
            if inter >= 2:
                jaccard = inter / (len(ti) + len(tj) - inter)
                if jaccard >= jaccard_threshold:
                    union(i, j)

    buckets: dict[int, list[int]] = {}
    for idx in range(n):
        buckets.setdefault(find(idx), []).append(idx)

    clusters: list[dict[str, Any]] = []
    for member_indices in buckets.values():
        scored_members = []
        for idx in member_indices:
            m = entries[idx]
            nh = norm_heats[idx]
            is_unpublished_url = 0 if (norm_urls[idx] and norm_urls[idx] in recent_url_set) else 1
            scored_members.append(
                (
                    is_unpublished_url,
                    1 if len(str(m.get("summary") or "")) >= 30 else 0,
                    TIER_PRIORITY.get(str(m.get("tier") or "media"), 1),
                    nh if nh is not None else 0.0,
                    -int(m.get("rank") or 99),
                    idx,
                )
            )
        scored_members.sort(reverse=True)
        rep_idx = scored_members[0][5]
        rep = entries[rep_idx]

        seen_sources: dict[str, dict[str, Any]] = {}
        merged_entities: set[str] = set()
        merged_urls: set[str] = set()
        hn_id = ""

        for *_, idx in scored_members:
            m = entries[idx]
            merged_entities.update(entity_sets[idx])
            if norm_urls[idx]:
                merged_urls.add(norm_urls[idx])
            if not hn_id and m.get("hn_id"):
                hn_id = str(m.get("hn_id") or "").strip()
            sname = str(m.get("source_name") or m.get("source_id") or "Unknown")
            if sname not in seen_sources:
                seen_sources[sname] = {
                    "source_id": str(m.get("source_id") or ""),
                    "name": sname,
                    "url": norm_urls[idx] or str(m.get("url") or ""),
                    "heat": m.get("heat"),
                    "heat_unit": str(m.get("heat_unit") or ""),
                    "tier": str(m.get("tier") or "media"),
                }

        best_summary = max(
            (str(entries[i].get("summary") or "") for i in member_indices),
            key=len,
            default="",
        )
        best_full_text = max(
            (str(entries[i].get("full_text") or entries[i].get("summary") or "") for i in member_indices),
            key=len,
            default="",
        )
        known_heats = [norm_heats[i] for i in member_indices if norm_heats[i] is not None]
        max_norm_heat: float | None = max(known_heats) if known_heats else None
        best_date = rep.get("date") or next(
            (entries[i].get("date") for i in member_indices if entries[i].get("date")),
            None,
        )
        seen_recently = bool((merged_entities & recent_keys) or (merged_urls & recent_url_set))
        all_urls_published = bool(merged_urls) and merged_urls.issubset(recent_url_set)

        cluster: dict[str, Any] = {
            "title": str(rep.get("title") or "").strip(),
            "summary": best_summary,
            "full_text": best_full_text,
            "primary_url": norm_urls[rep_idx] or str(rep.get("url") or ""),
            "primary_source": str(rep.get("source_name") or rep.get("source_id") or ""),
            "primary_source_id": str(rep.get("source_id") or ""),
            "tier": str(rep.get("tier") or "media"),
            "author": str(rep.get("author") or ""),
            "date": best_date,
            "resonance_count": len(seen_sources),
            "sources": list(seen_sources.values()),
            "entity_keys": sorted(merged_entities),
            "max_norm_heat": max_norm_heat,
            "seen_recently": seen_recently,
            "already_published_url": all_urls_published,
        }
        if hn_id:
            cluster["hn_id"] = hn_id
        clusters.append(cluster)
    return clusters
