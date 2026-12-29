from __future__ import annotations

import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import track_names
from .models import BEIJING_TZ, DEFAULT_KINDS
from .net import normalize_url
from .validate import validate_curated

WEEKDAYS_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def weekday_zh(date_str: str) -> str:
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return WEEKDAYS_ZH[dt.weekday()]
    except ValueError:
        return ""


def _format_heat_badge(sources: list[dict[str, Any]]) -> str:
    for s in sources:
        h = s.get("heat")
        if isinstance(h, (int, float)) and h > 0:
            h_str = f"{h / 1000:.1f}k" if h >= 1000 else str(int(h))
            unit = str(s.get("heat_unit") or "").strip()
            return f"{h_str} {unit}".strip()
    return ""


def ingest_day(
    candidates_payload: dict[str, Any],
    curated_payload: dict[str, Any],
    data_daily_dir: Path,
    config: dict[str, Any],
    curation_mode: str = "llm",
) -> Path:
    """Validate curated payload, hydrate verified URLs/heat by short ID, and write SSOT daily JSON."""
    issues = validate_curated(curated_payload, candidates_payload, config)
    if issues:
        formatted = "\n".join(f"  - [{e.code}] {e.path}: {e.message}" for e in issues)
        raise ValueError(f"Curated payload failed pre-ingest validation:\n{formatted}")

    cand_map = {str(c["id"]): c for c in (candidates_payload.get("candidates") or []) if c.get("id")}
    hydrated_items: list[dict[str, Any]] = []

    for raw_item in curated_payload["items"]:
        cid = str(raw_item["id"])
        base = cand_map[cid]

        cleaned_sources: list[dict[str, Any]] = []
        for s in base.get("sources") or []:
            s_copy = dict(s)
            s_copy["url"] = normalize_url(s_copy.get("url")) or str(s_copy.get("url") or "")
            cleaned_sources.append(s_copy)

        primary_url = normalize_url(base.get("primary_url")) or str(base.get("primary_url") or "")
        hydrated_items.append(
            {
                "id": cid,
                "kind": str(raw_item["kind"]),
                "tracks": [str(t) for t in raw_item["tracks"]],
                "title": str(raw_item["title"]).strip(),
                "summary": str(raw_item["summary"]).strip(),
                "note": str(raw_item.get("note") or "").strip(),
                "primary_url": primary_url,
                "primary_source": str(base.get("primary_source") or ""),
                "tier": str(base.get("tier") or "media"),
                "author": str(base.get("author") or ""),
                "published_at": str(base.get("date") or ""),
                "resonance_count": int(base.get("resonance_count") or 1),
                "heat_badge": _format_heat_badge(cleaned_sources),
                "entity_keys": list(base.get("entity_keys") or []),
                "seen_recently": bool(base.get("seen_recently", False)),
                "sources": cleaned_sources,
            }
        )

    item_by_id = {it["id"]: it for it in hydrated_items}
    top_picks = [item_by_id[tid] for tid in curated_payload["top_picks"] if tid in item_by_id]
    trends = [
        {
            "title": str(tr["title"]).strip(),
            "body": str(tr["body"]).strip(),
            "evidence_ids": [str(eid) for eid in tr["evidence_ids"] if eid in item_by_id],
        }
        for tr in curated_payload.get("trends") or []
    ]

    telemetry = candidates_payload.get("sources") or []
    health = {
        "live_sources": sum(1 for m in telemetry if m.get("status") == "live"),
        "degraded_sources": sum(1 for m in telemetry if m.get("status") == "degraded"),
        "cached_sources": sum(1 for m in telemetry if m.get("status") == "cached"),
        "failed_sources": sum(1 for m in telemetry if m.get("status") == "failed"),
        "total_sources": len(telemetry),
    }

    track_counts: dict[str, int] = {}
    for it in hydrated_items:
        for t in it["tracks"]:
            track_counts[t] = track_counts.get(t, 0) + 1

    date_str = str(curated_payload.get("date") or candidates_payload.get("date") or datetime.now(BEIJING_TZ).strftime("%Y-%m-%d"))
    update_time = str(candidates_payload.get("update_time") or datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S"))

    daily_payload = {
        "schema_version": "1.0",
        "date": date_str,
        "weekday": weekday_zh(date_str),
        "update_time": update_time,
        "curation_mode": curation_mode,
        "daily_take": str(curated_payload["daily_take"]).strip(),
        "stats": {
            **(candidates_payload.get("stats") or {}),
            **health,
            "selected_count": len(hydrated_items),
            "track_counts": track_counts,
        },
        "top_picks": top_picks,
        "trends": trends,
        "items": hydrated_items,
        "sources_telemetry": telemetry,
    }

    data_daily_dir.mkdir(parents=True, exist_ok=True)
    target = data_daily_dir / f"{date_str}.json"
    target.write_text(json.dumps(daily_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def build_atom_feed(days_payloads: list[dict[str, Any]], config: dict[str, Any]) -> str:
    base_url = str(config.get("base_url") or "https://minho1060.github.io/minho-ai-daily").rstrip("/")
    feed_url = str(config.get("feed_url") or f"{base_url}/feed/atom.xml")
    title = html.escape(str(config.get("site_title") or "Minho AI Daily"))
    subtitle = html.escape(str(config.get("subtitle") or ""))
    author = html.escape(str(config.get("author_name") or "Minho"))
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    entries_xml: list[str] = []
    for day in days_payloads[:20]:
        d = day["date"]
        entry_url = f"{base_url}/#/{d}"
        entry_updated = f"{d}T01:00:00Z"

        parts: list[str] = []
        if day.get("daily_take"):
            parts.append(f"<p><strong>Daily Take:</strong> {html.escape(day['daily_take'])}</p>")
        if day.get("top_picks"):
            parts.append("<h3>Top Picks</h3><ul>")
            for it in day["top_picks"]:
                tracks_txt = html.escape(" / ".join(it.get("tracks") or []))
                note_html = f"<br/><em>Note: {html.escape(it['note'])}</em>" if it.get("note") else ""
                parts.append(
                    f"<li><a href=\"{html.escape(it['primary_url'])}\">"
                    f"<strong>[{html.escape(it['kind'])}] {html.escape(it['title'])}</strong></a> "
                    f"({tracks_txt}) — {html.escape(it['summary'])}{note_html}</li>"
                )
            parts.append("</ul>")
        if day.get("trends"):
            parts.append("<h3>Trends</h3><ul>")
            for tr in day["trends"]:
                parts.append(f"<li><strong>{html.escape(tr['title'])}</strong>: {html.escape(tr['body'])}</li>")
            parts.append("</ul>")

        content_html = html.escape("".join(parts))
        entry_title = html.escape(f"{config.get('site_title', 'Minho AI Daily')} · {d} {day.get('weekday', '')}".strip())
        entries_xml.append(
            "  <entry>\n"
            f"    <id>{html.escape(entry_url)}</id>\n"
            f"    <title>{entry_title}</title>\n"
            f"    <link href=\"{html.escape(entry_url)}\" rel=\"alternate\" />\n"
            f"    <updated>{entry_updated}</updated>\n"
            f"    <content type=\"html\">{content_html}</content>\n"
            "  </entry>"
        )

    return (
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
        "<feed xmlns=\"http://www.w3.org/2005/Atom\">\n"
        f"  <id>{html.escape(base_url)}/</id>\n"
        f"  <title>{title}</title>\n"
        f"  <subtitle>{subtitle}</subtitle>\n"
        f"  <link href=\"{html.escape(feed_url)}\" rel=\"self\" />\n"
        f"  <link href=\"{html.escape(base_url)}/\" rel=\"alternate\" />\n"
        f"  <updated>{updated}</updated>\n"
        f"  <author><name>{author}</name></author>\n"
        + "\n".join(entries_xml)
        + "\n</feed>\n"
    )


def build_static_site(data_dir: Path, site_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Compile SSOT data/daily/*.json into site/data/ (daily, manifest, monthly search shards) and Atom RSS."""
    daily_dir = data_dir / "daily"
    site_data_dir = site_dir / "data"
    site_daily_dir = site_data_dir / "daily"
    site_search_dir = site_data_dir / "search"
    site_feed_dir = site_dir / "feed"

    site_daily_dir.mkdir(parents=True, exist_ok=True)
    site_search_dir.mkdir(parents=True, exist_ok=True)
    site_feed_dir.mkdir(parents=True, exist_ok=True)

    daily_files = sorted(daily_dir.glob("????-??-??.json"), reverse=True) if daily_dir.exists() else []
    loaded_days: list[dict[str, Any]] = []
    days_manifest: list[dict[str, Any]] = []
    shards_by_month: dict[str, list[dict[str, Any]]] = {}

    for fpath in daily_files:
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        d = payload["date"]
        loaded_days.append(payload)
        shutil.copyfile(fpath, site_daily_dir / f"{d}.json")

        st = payload.get("stats") or {}
        days_manifest.append(
            {
                "date": d,
                "weekday": payload.get("weekday") or weekday_zh(d),
                "update_time": payload.get("update_time", ""),
                "curation_mode": payload.get("curation_mode", "llm"),
                "daily_take": payload.get("daily_take", ""),
                "selected_count": st.get("selected_count", len(payload.get("items") or [])),
                "trend_count": len(payload.get("trends") or []),
                "live_sources": st.get("live_sources", 0),
                "degraded_sources": st.get("degraded_sources", 0),
                "cached_sources": st.get("cached_sources", 0),
                "failed_sources": st.get("failed_sources", 0),
                "total_sources": st.get("total_sources", 0),
                "track_counts": st.get("track_counts") or {},
            }
        )

        month_key = d[:7]
        month_rows = shards_by_month.setdefault(month_key, [])
        for it in payload.get("items") or []:
            month_rows.append(
                {
                    "date": d,
                    "id": it["id"],
                    "kind": it["kind"],
                    "tracks": it.get("tracks") or [],
                    "title": it["title"],
                    "summary": it.get("summary", ""),
                    "note": it.get("note", ""),
                    "primary_source": it.get("primary_source", ""),
                    "primary_url": it.get("primary_url", ""),
                    "published_at": it.get("published_at", ""),
                    "resonance_count": it.get("resonance_count", 1),
                    "heat_badge": it.get("heat_badge", ""),
                }
            )

    shard_meta: list[dict[str, Any]] = []
    for month_key in sorted(shards_by_month.keys(), reverse=True):
        rows = shards_by_month[month_key]
        tcounts: dict[str, int] = {}
        for r in rows:
            for t in r.get("tracks") or []:
                tcounts[t] = tcounts.get(t, 0) + 1
        (site_search_dir / f"{month_key}.json").write_text(
            json.dumps({"month": month_key, "items": rows}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        shard_meta.append({"month": month_key, "count": len(rows), "track_counts": tcounts})

    sources_catalog = [
        {
            "id": str(s.get("id") or ""),
            "name": str(s.get("name") or s.get("id") or ""),
            "type": str(s.get("type") or ""),
            "home_url": str(s.get("home_url") or s.get("url") or ""),
            "description": str(s.get("description") or ""),
            "enabled": bool(s.get("enabled", True)),
            "accounts": [
                {
                    "name": str(a.get("name") or ""),
                    "enabled": bool(a.get("enabled", True)),
                    "note": str(a.get("note") or ""),
                }
                for a in (s.get("accounts") or [])
                if isinstance(a, dict) and a.get("name")
            ],
        }
        for s in (config.get("sources") or [])
        if isinstance(s, dict) and s.get("id")
    ]

    track_short_names = {
        str(t["name"]): str(t.get("short_name") or t["name"])
        for t in (config.get("tracks") or [])
        if isinstance(t, dict) and t.get("name")
    }

    site_meta = {
        "site_title": config.get("site_title", "Minho AI Daily"),
        "brand_badge": config.get("brand_badge", "MINHO AI DAILY"),
        "subtitle": config.get("subtitle", ""),
        "author_name": config.get("author_name", "Minho"),
        "author_url": config.get("author_url", ""),
        "author_intro": config.get("author_intro", ""),
        "repository_url": config.get("repository_url", ""),
        "links": config.get("links") or [],
        "tracks": track_names(config),
        "track_short_names": track_short_names,
        "kinds": list(config.get("kinds") or DEFAULT_KINDS),
        "sources_catalog": sources_catalog,
    }

    manifest = {
        "generated_at": datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "total_days": len(days_manifest),
        "total_items": sum(x["selected_count"] for x in days_manifest),
        "latest_date": days_manifest[0]["date"] if days_manifest else None,
        "days": days_manifest,
    }

    search_index = {
        "generated_at": manifest["generated_at"],
        "total_items": sum(s["count"] for s in shard_meta),
        "shards": shard_meta,
    }

    (site_data_dir / "site_meta.json").write_text(json.dumps(site_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (site_data_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (site_search_dir / "index.json").write_text(json.dumps(search_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (site_feed_dir / "atom.xml").write_text(build_atom_feed(loaded_days, config), encoding="utf-8")
    (site_dir / ".nojekyll").write_text("", encoding="utf-8")

    return manifest
