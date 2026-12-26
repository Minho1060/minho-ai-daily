from __future__ import annotations

from typing import Any

from ..net import clean_summary, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_json

FOLLOW_BUILDERS_BASE = "https://raw.githubusercontent.com/zarazhangrui/follow-builders/main/"


def fetch_builders_x(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    max_items = int(source_cfg.get("max_items", 20))
    base = str(source_cfg.get("base_url") or FOLLOW_BUILDERS_BASE).rstrip("/") + "/"
    data = safe_fetch_json(f"{base}feed-x.json", timeout=10.0)
    x_list = data.get("x")
    if not isinstance(x_list, list):
        raise ValueError("Unexpected feed-x.json payload")

    rows: list[dict[str, Any]] = []
    for builder in x_list:
        author = str(builder.get("name") or builder.get("handle") or "").strip()
        for tweet in builder.get("tweets") or []:
            raw_text = str(tweet.get("text") or "").strip()
            link = normalize_url(tweet.get("url"))
            if not raw_text or not link:
                continue
            first_line = clean_summary(raw_text.split("\n")[0], 110)
            title = (
                f"{author}: {first_line}"
                if author and author.lower() not in first_line.lower()
                else first_line
            )
            likes = tweet.get("likes")
            rows.append(
                {
                    "title": title,
                    "url": link,
                    "date": parse_iso_date(tweet.get("createdAt")),
                    "summary": clean_summary(raw_text, 240),
                    "full_text": clean_summary(raw_text, 1000),
                    "heat": int(likes) if isinstance(likes, (int, float)) else None,
                    "heat_unit": "likes",
                    "author": author,
                    "rank": 0,
                    "source_id": source_cfg["id"],
                    "source_name": source_cfg["name"],
                    "tier": source_cfg.get("tier", "builders"),
                    "entity_keys": extract_entity_keys(link, raw_text),
                }
            )

    rows.sort(key=lambda r: (r.get("date") or "", r.get("heat") or 0), reverse=True)
    trimmed = rows[:max_items]
    for idx, row in enumerate(trimmed, 1):
        row["rank"] = idx
    return trimmed, None


def fetch_builders_podcasts(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    max_items = int(source_cfg.get("max_items", 12))
    base = str(source_cfg.get("base_url") or FOLLOW_BUILDERS_BASE).rstrip("/") + "/"
    data = safe_fetch_json(f"{base}feed-podcasts.json", timeout=10.0)
    podcasts = data.get("podcasts")
    if not isinstance(podcasts, list):
        raise ValueError("Unexpected feed-podcasts.json payload")

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(podcasts[:max_items], 1):
        title = clean_summary(str(item.get("title") or ""), 180)
        link = normalize_url(item.get("url"))
        if not title or not link:
            continue
        podcast_name = str(item.get("name") or "").strip()
        transcript = str(item.get("transcript") or "")
        cleaned_transcript = clean_summary(transcript, 2400)
        if len(cleaned_transcript) > 1200:
            # Skip short intro/ad banter (~200 chars) to capture substantive discussion.
            skip_at = cleaned_transcript.find(" ", 180)
            body_slice = cleaned_transcript[skip_at + 1 :] if 0 < skip_at < 260 else cleaned_transcript[200:]
            full_text = clean_summary(body_slice, 1800)
        else:
            full_text = clean_summary(cleaned_transcript, 1800)
        rows.append(
            {
                "title": f"[{podcast_name}] {title}" if podcast_name else title,
                "url": link,
                "date": parse_iso_date(item.get("publishedAt")),
                "summary": clean_summary(transcript, 240),
                "full_text": full_text,
                "heat": None,
                "heat_unit": "",
                "author": podcast_name,
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "builders"),
                "entity_keys": extract_entity_keys(link, f"{title} {transcript[:1000]}"),
            }
        )
    return rows, None
