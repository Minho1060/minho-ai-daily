from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

from ..net import clean_summary, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_text

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_arxiv(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    categories = source_cfg.get("categories") or ["cs.AI", "cs.CL", "cs.LG", "cs.CV"]
    max_items = int(source_cfg.get("max_items", 30))
    query = " OR ".join(f"cat:{c}" for c in categories)
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": str(max_items),
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    xml_text = safe_fetch_text(url, timeout=12.0)

    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(root.findall("atom:entry", ATOM_NS), 1):
        title = clean_summary(entry.findtext("atom:title", "", ATOM_NS), 200)
        raw_id = (entry.findtext("atom:id", "", ATOM_NS) or "").strip()
        link = normalize_url(raw_id)
        if not title or not link:
            continue
        raw_summary = entry.findtext("atom:summary", "", ATOM_NS) or ""
        summary = clean_summary(raw_summary, 260)
        full_text = clean_summary(raw_summary, 1800)
        published = parse_iso_date(entry.findtext("atom:published", "", ATOM_NS))

        authors = [
            (a.findtext("atom:name", "", ATOM_NS) or "").strip()
            for a in entry.findall("atom:author", ATOM_NS)[:3]
        ]
        author_str = ", ".join(a for a in authors if a)
        entity_keys = extract_entity_keys(link, full_text)

        rows.append(
            {
                "title": title,
                "url": link,
                "date": published,
                "summary": summary,
                "full_text": full_text,
                "heat": None,
                "heat_unit": "",
                "author": author_str,
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "papers"),
                "entity_keys": entity_keys,
            }
        )
    return rows[:max_items], None
