from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from ..net import clean_summary, decode_html_text, extract_entity_keys, normalize_url, parse_iso_date, safe_fetch_text


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower()


def _parse_with_etree(xml_text: str, base_url: str, source_cfg: dict[str, Any], max_items: int) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    entries: list[ET.Element] = []
    for elem in root.iter():
        local = _strip_ns(elem.tag)
        if local in ("item", "entry"):
            entries.append(elem)

    rows: list[dict[str, Any]] = []
    for idx, elem in enumerate(entries[:max_items], 1):
        title = ""
        link = None
        summary_lead = ""
        body_candidates: list[str] = []
        pub_date = None
        author = ""

        for child in elem:
            tag = _strip_ns(child.tag)
            text = (child.text or "").strip()
            if tag == "title" and not title:
                title = decode_html_text(text)[:200]
            elif tag == "link" and not link:
                href = child.attrib.get("href")
                rel = (child.attrib.get("rel") or "alternate").lower()
                if href and rel in ("alternate", ""):
                    link = normalize_url(href, base_url)
                elif text:
                    link = normalize_url(text, base_url)
            elif tag in ("description", "summary", "encoded", "content") and text:
                cleaned = clean_summary(text, 1800)
                if cleaned:
                    body_candidates.append(cleaned)
                    if tag in ("description", "summary") and not summary_lead:
                        summary_lead = cleaned
            elif tag in ("pubdate", "published", "updated", "date") and not pub_date and text:
                pub_date = parse_iso_date(text)
            elif tag in ("author", "creator") and not author:
                name_child = next((c for c in child if _strip_ns(c.tag) == "name"), None)
                author = decode_html_text((name_child.text if name_child is not None else text) or "")[:80]

        if not title or not link:
            continue
        full_text = max(body_candidates, key=len, default="")
        summary = clean_summary(summary_lead or full_text, 240)
        rows.append(
            {
                "title": title,
                "url": link,
                "date": pub_date,
                "summary": summary,
                "full_text": full_text,
                "heat": None,
                "heat_unit": "",
                "author": author,
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "media"),
                "entity_keys": extract_entity_keys(link, f"{title} {full_text[:1000]}"),
            }
        )
    return rows


def _parse_with_regex(xml_text: str, base_url: str, source_cfg: dict[str, Any], max_items: int) -> list[dict[str, Any]]:
    blocks = re.findall(r"<(?:item|entry)\b[\s\S]*?</(?:item|entry)>", xml_text, flags=re.IGNORECASE)
    rows: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks[:max_items], 1):
        m_title = re.search(r"<title\b[^>]*>([\s\S]*?)</title>", block, re.IGNORECASE)
        title = decode_html_text(m_title.group(1) if m_title else "")[:200]

        m_link_attr = re.search(r'<link\b[^>]*href=["\']([^"\']+)["\']', block, re.IGNORECASE)
        m_link_tag = re.search(r"<link\b[^>]*>([\s\S]*?)</link>", block, re.IGNORECASE)
        raw_link = (
            m_link_attr.group(1)
            if m_link_attr
            else (decode_html_text(m_link_tag.group(1)) if m_link_tag else "")
        )
        link = normalize_url(raw_link, base_url)
        if not title or not link:
            continue

        summary_lead = ""
        body_candidates: list[str] = []
        for stag in ("description", "summary", "content:encoded", "content"):
            m_sum = re.search(rf"<{stag}\b[^>]*>([\s\S]*?)</{stag}>", block, re.IGNORECASE)
            if m_sum and m_sum.group(1).strip():
                cleaned = clean_summary(m_sum.group(1), 1800)
                if cleaned:
                    body_candidates.append(cleaned)
                    if stag in ("description", "summary") and not summary_lead:
                        summary_lead = cleaned
        full_text = max(body_candidates, key=len, default="")
        summary = clean_summary(summary_lead or full_text, 240)

        pub_date = None
        for dtag in ("pubDate", "published", "updated", "dc:date"):
            m_date = re.search(rf"<{dtag}\b[^>]*>([\s\S]*?)</{dtag}>", block, re.IGNORECASE)
            if m_date and m_date.group(1).strip():
                pub_date = parse_iso_date(decode_html_text(m_date.group(1)))
                if pub_date:
                    break

        rows.append(
            {
                "title": title,
                "url": link,
                "date": pub_date,
                "summary": summary,
                "full_text": full_text,
                "heat": None,
                "heat_unit": "",
                "author": "",
                "rank": idx,
                "source_id": source_cfg["id"],
                "source_name": source_cfg["name"],
                "tier": source_cfg.get("tier", "media"),
                "entity_keys": extract_entity_keys(link, f"{title} {full_text[:1000]}"),
            }
        )
    return rows


def parse_rss_or_atom(xml_text: str, base_url: str, source_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    max_items = int(source_cfg.get("max_items", 15))
    try:
        rows = _parse_with_etree(xml_text, base_url, source_cfg, max_items)
        if rows:
            return rows
    except ET.ParseError:
        pass
    return _parse_with_regex(xml_text, base_url, source_cfg, max_items)


def fetch_rss(source_cfg: dict[str, Any], target_date: str) -> tuple[list[dict[str, Any]], str | None]:
    url = str(source_cfg.get("url") or "").strip()
    if not url:
        raise ValueError(f"RSS source {source_cfg.get('id')} missing 'url'")
    xml_text = safe_fetch_text(url, timeout=10.0)
    rows = parse_rss_or_atom(xml_text, url, source_cfg)
    if not rows:
        raise ValueError("RSS/Atom feed returned 0 entries")
    return rows, None
