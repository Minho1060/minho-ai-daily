from __future__ import annotations

import gzip
import html
import ipaddress
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import BEIJING_TZ

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

FAKE_IP_NET = ipaddress.ip_network("198.18.0.0/15")
TRUSTED_LOOPBACK_PROXY_DOMAINS = ("github.com", "githubusercontent.com")
GITHUB_ACTIONS_EGRESS_PROXY_IP = "127.0.0.2"

TRACKING_PARAM_PREFIXES = ("utm_", "spm", "scm", "hmsr", "spss", "fbclid", "gclid", "mc_")
TRACKING_PARAM_EXACT = {"from", "ref", "source", "share"}

RE_BUTTON_ARROW = re.compile(
    r"\s*[（(【\[]?\s*(?:(?:点击|点此|戳)\s*)?(?:(?:查看|阅读|展开)\s*)?"
    r"(?:原文|全文|更多|详情)(?:链接)?\s*[）)】\]]?\s*[>》›»→]+"
)
RE_BUTTON_END = re.compile(
    r"\s*[（(【\[]?\s*(?:(?:点击|点此|戳)\s*)?(?:查看|阅读|展开)\s*"
    r"(?:原文|全文|更多|详情)(?:链接)?\s*[）)】\]]?\s*[…。.]*\s*$"
)
RE_EN_BUTTON = re.compile(
    r"\s*(?:Read more|Continue reading|Read the full (?:story|article))\s*(?:[»›>→]+|[.…]*\s*$)",
    re.IGNORECASE,
)
RE_ELLIPSIS_TAG = re.compile(r"\s*\[(?:…|\.\.\.)\]\s*$")

RE_ARXIV_URL = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|huggingface\.co/papers/)(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)
RE_ARXIV_TEXT = re.compile(r"\barxiv\s*:\s*(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
RE_GITHUB_REPO = re.compile(
    r"github\.com/([a-zA-Z0-9_.-]+)/([a-zA-Z0-9_.-]+)",
    re.IGNORECASE,
)
GITHUB_RESERVED_OWNERS = {
    "trending", "topics", "explore", "search", "settings", "login", "signup",
    "sponsors", "features", "orgs", "marketplace", "blog", "about", "pricing",
    "enterprise", "security", "collections", "events", "issues", "pulls", "notifications",
}


def _is_ip_literal(host: str) -> bool:
    candidate = host.split("%", 1)[0].strip("[]")
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def _is_trusted_loopback_proxy_host(host_lower: str) -> bool:
    clean = host_lower.rstrip(".")
    return any(
        clean == domain or clean.endswith(f".{domain}")
        for domain in TRUSTED_LOOPBACK_PROXY_DOMAINS
    )


def _is_allowed_proxy_ip(
    parsed: urllib.parse.ParseResult,
    host_lower: str,
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    is_ip_literal: bool,
) -> bool:
    if is_ip_literal:
        return False
    if ip_obj.version == 4 and ip_obj in FAKE_IP_NET:
        return True
    try:
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme != "https" or port not in (None, 443):
        return False
    if ip_obj.is_loopback and _is_trusted_loopback_proxy_host(host_lower):
        return True
    if (
        os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
        and str(ip_obj) == GITHUB_ACTIONS_EGRESS_PROXY_IP
    ):
        return True
    return False


def assert_public_host(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname")
    host_lower = host.lower()
    if host_lower in ("localhost", "localhost.localdomain"):
        raise PermissionError(f"Blocked loopback hostname: {host}")
    is_ip_literal = _is_ip_literal(host)

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ConnectionError(f"DNS resolution failed ({host}): {exc}") from exc

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_loopback
            or ip_obj.is_private
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            if _is_allowed_proxy_ip(parsed, host_lower, ip_obj, is_ip_literal):
                continue
            raise PermissionError(f"SSRF guard blocked non-public address: {host} -> {ip_str}")


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        assert_public_host(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_fetch_text(
    url: str,
    timeout: float = 10.0,
    extra_headers: dict[str, str] | None = None,
    max_bytes: int = 4 * 1024 * 1024,
) -> str:
    assert_public_host(url)
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(SafeRedirectHandler)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes)
        encoding = (resp.headers.get("Content-Encoding") or "").lower()
        if "gzip" in encoding or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        elif "deflate" in encoding:
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def safe_fetch_json(
    url: str,
    timeout: float = 10.0,
    extra_headers: dict[str, str] | None = None,
) -> Any:
    text = safe_fetch_text(url, timeout=timeout, extra_headers=extra_headers)
    return json.loads(text)


def translate_error(exc: Exception) -> str:
    msg = str(exc)
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        if code in (401, 403):
            return f"HTTP {code}: access restricted"
        if code == 404:
            return "HTTP 404: resource not found"
        if code == 429:
            return "HTTP 429: rate limited"
        if code >= 500:
            return f"HTTP {code}: upstream server error"
        return f"HTTP {code}: {exc.reason}"
    if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in msg.lower():
        return "request timed out"
    return msg[:140]


def decode_html_text(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"<!\[CDATA\[([\s\S]*?)\]\]>", r"\1", raw)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"<!--[\s\S]*?-->", " ", cleaned)
    cleaned = re.sub(
        r"<(script|style|noscript|svg|iframe)\b[^>]*>[\s\S]*?</\1>",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_summary(raw: str, max_len: int = 240) -> str:
    text = decode_html_text(raw)
    text = RE_BUTTON_ARROW.sub(" ", text)
    text = RE_EN_BUTTON.sub(" ", text)
    text = RE_ELLIPSIS_TAG.sub("", text)
    text = RE_BUTTON_END.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        cut = text[:max_len]
        for sep in ("。", "；", "！", "？", ". ", "; "):
            idx = cut.rfind(sep)
            if idx >= max_len * 0.55:
                return cut[: idx + len(sep)].strip()
        return cut.rstrip("，、,. ") + "…"
    return text


def normalize_url(raw: str | None, base: str | None = None) -> str | None:
    if not raw:
        return None
    val = raw.strip()
    if base:
        val = urllib.parse.urljoin(base, val)
    try:
        parsed = urllib.parse.urlparse(val)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None

    query_pairs = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAM_EXACT
        and not k.lower().startswith(TRACKING_PARAM_PREFIXES)
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    return urllib.parse.urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            "",
            urllib.parse.urlencode(query_pairs),
            "",
        )
    )


def extract_entity_keys(url: str | None = None, text: str = "") -> list[str]:
    keys: set[str] = set()
    blob = f"{url or ''} {text or ''}"

    for match in RE_ARXIV_URL.finditer(blob):
        keys.add(f"arxiv:{match.group(1)}")
    for match in RE_ARXIV_TEXT.finditer(blob):
        keys.add(f"arxiv:{match.group(1)}")

    for match in RE_GITHUB_REPO.finditer(blob):
        owner = match.group(1).lower()
        repo = match.group(2).lower()
        if repo.endswith(".git"):
            repo = repo[:-4]
        if owner in GITHUB_RESERVED_OWNERS or not repo:
            continue
        keys.add(f"github:{owner}/{repo}")

    return sorted(keys)


def parse_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    val = str(raw).strip()
    if not val:
        return None

    formats = (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%d %H:%M:%S",
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S GMT",
        "%a, %d %b %Y %H:%M:%S UTC",
        "%Y-%m-%d",
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(val, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=BEIJING_TZ)
            return dt.astimezone(timezone.utc).isoformat()
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=BEIJING_TZ)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return None


class SourceCache:
    """Thread-safe per-source (and per-sub-account) disk cache with atomic persistence and stale fallback."""

    def __init__(self, cache_path: Path, ttl_seconds: int = 3600) -> None:
        self.cache_path = cache_path
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {"sources": {}}
        try:
            loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("sources"), dict):
                return loaded
        except Exception:
            pass
        return {"sources": {}}

    def get_fresh(self, source_id: str, now_ts: float | None = None) -> list[dict[str, Any]] | None:
        with self._lock:
            rec = self.data.get("sources", {}).get(source_id)
            if not isinstance(rec, dict):
                return None
            saved_ts = rec.get("saved_ts")
            now = now_ts if now_ts is not None else time.time()
            if isinstance(saved_ts, (int, float)) and (now - saved_ts) <= self.ttl_seconds:
                entries = rec.get("entries")
                if isinstance(entries, list):
                    return list(entries)
            return None

    def get_stale(self, source_id: str) -> tuple[list[dict[str, Any]] | None, str | None]:
        with self._lock:
            rec = self.data.get("sources", {}).get(source_id)
            if not isinstance(rec, dict):
                return None, None
            entries = rec.get("entries")
            if isinstance(entries, list) and entries:
                return list(entries), rec.get("saved_at")
            return None, None

    def put(self, source_id: str, entries: list[dict[str, Any]], now_ts: float | None = None) -> None:
        ts = now_ts if now_ts is not None else time.time()
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        with self._lock:
            self.data.setdefault("sources", {})[source_id] = {
                "saved_ts": ts,
                "saved_at": iso,
                "entries": list(entries),
            }

    def save(self) -> None:
        with self._lock:
            serialized = json.dumps(self.data, ensure_ascii=False, indent=2)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(serialized, encoding="utf-8")
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, self.cache_path)


def post_webhook_alert(webhook_url: str, message: str, timeout: float = 8.0) -> None:
    """Send a plain-text health alert to an optional public webhook (Feishu/Lark, Discord, Slack, or generic JSON)."""
    url = str(webhook_url or "").strip()
    if not url:
        return
    assert_public_host(url)
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.endswith(("feishu.cn", "larksuite.com")):
        payload: dict[str, Any] = {"msg_type": "text", "content": {"text": message}}
    elif host.endswith(("discord.com", "discordapp.com")):
        payload = {"content": message}
    else:
        payload = {"text": message, "msg_type": "text", "content": {"text": message}}

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "minho-ai-daily/0.1"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read(512)
