from __future__ import annotations

import concurrent.futures
import os
import re
import urllib.parse
from typing import Any

from .net import clean_summary, decode_html_text, safe_fetch_json, safe_fetch_text

SKIP_WEB_HOSTS = {
    "mp.weixin.qq.com",
    "weixin.qq.com",
    "x.com",
    "twitter.com",
    "t.co",
    "youtube.com",
    "www.youtube.com",
    "youtu.be",
    "linkedin.com",
    "www.linkedin.com",
    "reddit.com",
    "www.reddit.com",
    "old.reddit.com",
    "news.ycombinator.com",
}

SKIP_EXTENSIONS = (
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".mp4",
    ".mp3",
    ".wav",
)

RE_MD_CODEBLOCK = re.compile(r"```[\s\S]*?```")
RE_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
RE_MD_BADGE_LINE = re.compile(r"^\s*(?:\[!\[[^\]]*\]\([^)]+\)\]\([^)]+\)\s*)+$", re.MULTILINE)
RE_MD_HTML_IMG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
RE_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)

RE_BOILERPLATE_BLOCK = re.compile(
    r"<(script|style|noscript|svg|iframe|nav|footer|header|aside|form)\b[^>]*>[\s\S]*?</\1>",
    re.IGNORECASE,
)


def clean_markdown_excerpt(raw_md: str, max_chars: int = 1600) -> str:
    """Extract readable prose from a GitHub README without badges or massive code dumps."""
    if not raw_md:
        return ""
    text = RE_MD_CODEBLOCK.sub(" ", raw_md)
    text = RE_MD_BADGE_LINE.sub(" ", text)
    text = RE_MD_IMAGE.sub(" ", text)
    text = RE_MD_HTML_IMG.sub(" ", text)
    text = RE_MD_LINK.sub(r"\1", text)
    text = RE_MD_HEADING.sub("", text)
    text = decode_html_text(text)
    return clean_summary(text, max_chars)


def _extract_paragraphs(fragment: str, max_chars: int) -> str:
    cleaned_html = RE_BOILERPLATE_BLOCK.sub(" ", fragment)
    paragraphs: list[str] = []
    seen_p: set[str] = set()
    for m_p in re.finditer(r"<(?:p|li)\b[^>]*>([\s\S]*?)</(?:p|li)>", cleaned_html, re.IGNORECASE):
        ptxt = decode_html_text(m_p.group(1))
        if len(ptxt) >= 25 and ptxt not in seen_p:
            seen_p.add(ptxt)
            paragraphs.append(ptxt)
        if sum(len(x) for x in paragraphs) >= max_chars + 400:
            break
    return " ".join(paragraphs)


def extract_html_excerpt(raw_html: str, max_chars: int = 1600) -> str:
    """Lightweight stdlib HTML article extractor selecting the richest <article>/<main> block."""
    if not raw_html:
        return ""

    meta_desc = ""
    for pat in (
        r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']description["\']',
        r'<meta[^>]+property=["\']og:description["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:description["\']',
    ):
        m = re.search(pat, raw_html, re.IGNORECASE)
        if m and m.group(1).strip():
            meta_desc = decode_html_text(m.group(1))
            break

    candidate_blocks: list[str] = []
    for tag in ("article", "main"):
        for match in re.findall(rf"<{tag}\b[^>]*>([\s\S]*?)</{tag}>", raw_html, re.IGNORECASE):
            if len(match) >= 200:
                candidate_blocks.append(match)

    best_body = ""
    for block in candidate_blocks:
        extracted = _extract_paragraphs(block, max_chars)
        if len(extracted) > len(best_body):
            best_body = extracted

    if len(best_body) < 200:
        fallback_p = _extract_paragraphs(raw_html, max_chars)
        if len(fallback_p) > len(best_body):
            best_body = fallback_p

    if len(best_body) < 120:
        best_body = clean_summary(RE_BOILERPLATE_BLOCK.sub(" ", raw_html), max_chars)

    if meta_desc and meta_desc not in best_body[: len(meta_desc) + 60]:
        combined = f"{meta_desc} {best_body}".strip()
    else:
        combined = best_body or meta_desc
    return clean_summary(combined, max_chars)


def _github_slug_from_candidate(cand: dict[str, Any]) -> str | None:
    for key in cand.get("entity_keys") or []:
        kstr = str(key).strip().lower()
        if kstr.startswith("github:") and "/" in kstr[7:]:
            return kstr[7:]
    url = str(cand.get("primary_url") or "")
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.lower() in ("github.com", "www.github.com"):
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0].lower() not in ("trending", "topics", "explore", "search"):
            repo = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
            return f"{parts[0]}/{repo}"
    return None


def _fetch_github_readme(slug: str, max_chars: int, timeout: float = 6.0) -> str:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {"Accept": "application/vnd.github.raw+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        raw = safe_fetch_text(
            f"https://api.github.com/repos/{slug}/readme",
            timeout=timeout,
            extra_headers=headers,
            max_bytes=512 * 1024,
        )
        excerpt = clean_markdown_excerpt(raw, max_chars)
        if len(excerpt) >= 80:
            return excerpt
    except Exception:
        pass

    for branch in ("HEAD", "main", "master"):
        try:
            raw = safe_fetch_text(
                f"https://raw.githubusercontent.com/{slug}/{branch}/README.md",
                timeout=timeout,
                max_bytes=512 * 1024,
            )
            excerpt = clean_markdown_excerpt(raw, max_chars)
            if len(excerpt) >= 80:
                return excerpt
        except Exception:
            continue
    return ""


def _fetch_hn_discussion(hn_id: str, max_chars: int, timeout: float = 6.0) -> str:
    if not hn_id:
        return ""
    try:
        data = safe_fetch_json(f"https://hn.algolia.com/api/v1/items/{urllib.parse.quote(hn_id)}", timeout=timeout)
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""

    parts: list[str] = []
    story_text = clean_summary(str(data.get("text") or ""), 600)
    if story_text:
        parts.append(f"原帖说明：{story_text}")

    comments: list[str] = []
    for child in (data.get("children") or [])[:10]:
        if not isinstance(child, dict):
            continue
        ctxt = clean_summary(str(child.get("text") or ""), 320)
        if len(ctxt) >= 30:
            author = str(child.get("author") or "user")
            comments.append(f"[{author}] {ctxt}")
        if len(comments) >= 3:
            break
    if comments:
        parts.append("高赞讨论：" + " | ".join(comments))
    return clean_summary(" ".join(parts), max_chars)


def _can_fetch_web_url(url: str) -> bool:
    if not url:
        return False
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = parsed.netloc.lower().split(":")[0]
    if host in SKIP_WEB_HOSTS or host.endswith(".weixin.qq.com"):
        return False
    path_lower = parsed.path.lower()
    if any(path_lower.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    return True


def _fetch_webpage_excerpt(url: str, max_chars: int, timeout: float = 6.0) -> str:
    if not _can_fetch_web_url(url):
        return ""
    try:
        raw_html = safe_fetch_text(url, timeout=timeout, max_bytes=512 * 1024)
    except Exception:
        return ""
    return extract_html_excerpt(raw_html, max_chars)


def enrich_single_candidate(
    cand: dict[str, Any],
    min_chars: int = 400,
    max_chars: int = 1600,
    timeout: float = 6.0,
) -> tuple[str, str]:
    """
    Return (status, text) where status is one of:
    'rich' (already >= min_chars), 'enriched', or 'unchanged'.
    """
    existing = str(cand.get("enriched_text") or cand.get("full_text") or cand.get("summary") or "").strip()
    if len(existing) >= min_chars:
        return "rich", existing

    url = str(cand.get("primary_url") or "").strip()
    hn_id = str(cand.get("hn_id") or "").strip()
    if not hn_id and "news.ycombinator.com/item?id=" in url:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        hn_id = (q.get("id") or [""])[0]

    extracted_parts: list[str] = []

    gh_slug = _github_slug_from_candidate(cand)
    if gh_slug and (cand.get("tier") == "opensource" or "github.com/" in url.lower()):
        readme = _fetch_github_readme(gh_slug, max_chars=max_chars, timeout=timeout)
        if readme:
            extracted_parts.append(f"README 摘录：{readme}")

    if not extracted_parts and _can_fetch_web_url(url):
        web_excerpt = _fetch_webpage_excerpt(url, max_chars=max_chars, timeout=timeout)
        if len(web_excerpt) >= 120:
            extracted_parts.append(web_excerpt)

    if hn_id and sum(len(p) for p in extracted_parts) < min_chars:
        hn_excerpt = _fetch_hn_discussion(hn_id, max_chars=max(500, max_chars // 2), timeout=timeout)
        if hn_excerpt:
            extracted_parts.append(hn_excerpt)

    if not extracted_parts:
        return "unchanged", existing

    prefix = str(cand.get("summary") or "").strip()
    body = " ".join(extracted_parts).strip()
    if prefix and prefix not in body[: len(prefix) + 80]:
        combined = clean_summary(f"{prefix} | {body}", max_chars)
    else:
        combined = clean_summary(body, max_chars)

    if len(combined) > len(existing):
        return "enriched", combined
    return "unchanged", existing


def enrich_candidates(
    candidates_payload: dict[str, Any],
    target_ids: list[str] | None = None,
    min_chars: int = 400,
    max_chars: int = 1600,
    timeout: float = 6.0,
    max_workers: int = 8,
) -> dict[str, int]:
    """Concurrently enrich shortlisted candidates in-place with longer article/README/HN excerpts."""
    all_cands = candidates_payload.get("candidates") or []
    if target_ids is not None:
        id_set = set(target_ids)
        targets = [c for c in all_cands if str(c.get("id") or "") in id_set]
    else:
        targets = list(all_cands)

    stats = {
        "target_count": len(targets),
        "already_rich": 0,
        "attempted": 0,
        "enriched": 0,
        "unchanged": 0,
    }
    if not targets:
        return stats

    to_fetch: list[dict[str, Any]] = []
    for c in targets:
        existing = str(c.get("enriched_text") or c.get("full_text") or c.get("summary") or "").strip()
        if len(existing) >= min_chars:
            stats["already_rich"] += 1
        else:
            to_fetch.append(c)

    stats["attempted"] = len(to_fetch)
    if not to_fetch:
        return stats

    def _run(cand: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        try:
            status, text = enrich_single_candidate(cand, min_chars=min_chars, max_chars=max_chars, timeout=timeout)
            return cand, status, text
        except Exception:
            return cand, "unchanged", ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(to_fetch))) as pool:
        for cand, status, text in pool.map(_run, to_fetch):
            if status == "enriched" and text:
                cand["enriched_text"] = text
                stats["enriched"] += 1
            else:
                stats["unchanged"] += 1

    return stats
