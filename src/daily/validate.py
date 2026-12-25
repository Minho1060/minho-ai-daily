from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .config import track_names
from .models import DEFAULT_KINDS, ValidationIssue


def _check_cliches(text: str, path: str, banned: list[str], issues: list[ValidationIssue]) -> None:
    if not text or not banned:
        return
    for word in banned:
        if word and word in text:
            issues.append(
                ValidationIssue(
                    code="BANNED_CLICHE",
                    path=path,
                    message=f"Contains banned cliché/hype phrase '{word}'. Rewrite plainly with concrete facts.",
                )
            )


def validate_curated(
    curated: Any,
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
) -> list[ValidationIssue]:
    """Deterministic pre-ingest gate validating schema, enums, ID grounding, and style rules."""
    issues: list[ValidationIssue] = []
    if not isinstance(curated, dict):
        return [ValidationIssue("INVALID_ROOT", "$", "Curated output must be a JSON object.")]

    cur_cfg = config.get("curation") or {}
    allowed_kinds = set(config.get("kinds") or DEFAULT_KINDS)
    allowed_tracks = set(track_names(config))
    banned_cliches = [str(w) for w in (cur_cfg.get("banned_cliches") or []) if str(w).strip()]

    candidates = candidates_payload.get("candidates") or []
    cand_map = {str(c.get("id") or ""): c for c in candidates if c.get("id")}
    cand_ids = set(cand_map.keys())
    fresh_cand_count = sum(1 for c in candidates if not c.get("seen_recently"))
    available_primary_tracks = {
        str((c.get("suggested_tracks") or ["Frontier"])[0])
        for c in candidates
        if not c.get("seen_recently")
    }

    cfg_min_items = int(cur_cfg.get("min_items", 15))
    cfg_max_items = int(cur_cfg.get("max_items", 35))
    effective_min_items = min(cfg_min_items, len(cand_ids)) if cand_ids else 1
    cfg_top_picks = int(cur_cfg.get("top_picks_count", 4))
    effective_top_picks = min(cfg_top_picks, effective_min_items)
    cfg_min_trends = int(cur_cfg.get("min_trends", 3))
    cfg_max_trends = int(cur_cfg.get("max_trends", 5))
    effective_min_trends = min(cfg_min_trends, max(1, effective_min_items // 2))
    min_ev = int(cur_cfg.get("min_evidence_per_trend", 2))

    # 1. Top-level date & daily_take
    date_val = str(curated.get("date") or "").strip()
    if len(date_val) != 10 or date_val[4] != "-" or date_val[7] != "-":
        issues.append(ValidationIssue("INVALID_DATE", "$.date", "date must be YYYY-MM-DD."))

    daily_take = str(curated.get("daily_take") or "").strip()
    if len(daily_take) < 25:
        issues.append(ValidationIssue("DAILY_TAKE_SHORT", "$.daily_take", "daily_take must be at least 25 characters."))
    _check_cliches(daily_take, "$.daily_take", banned_cliches, issues)

    # 2. Items
    raw_items = curated.get("items")
    if not isinstance(raw_items, list):
        issues.append(ValidationIssue("MISSING_ITEMS", "$.items", "items must be a JSON array."))
        return issues

    if len(raw_items) < effective_min_items:
        issues.append(
            ValidationIssue(
                "TOO_FEW_ITEMS",
                "$.items",
                f"Expected at least {effective_min_items} items, got {len(raw_items)}.",
            )
        )
    if len(raw_items) > cfg_max_items:
        issues.append(
            ValidationIssue(
                "TOO_MANY_ITEMS",
                "$.items",
                f"Expected at most {cfg_max_items} items, got {len(raw_items)}.",
            )
        )

    selected_ids: set[str] = set()
    item_by_id: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(raw_items):
        p = f"$.items[{idx}]"
        if not isinstance(item, dict):
            issues.append(ValidationIssue("INVALID_ITEM", p, "Each item must be an object."))
            continue
        cid = str(item.get("id") or "").strip()
        if not cid:
            issues.append(ValidationIssue("MISSING_ID", f"{p}.id", "Item missing short id."))
            continue
        if cid not in cand_ids:
            issues.append(
                ValidationIssue(
                    "HALLUCINATED_ID",
                    f"{p}.id",
                    f"ID '{cid}' does not exist in candidate pool.",
                )
            )
            continue
        if cid in selected_ids:
            issues.append(ValidationIssue("DUPLICATE_ID", f"{p}.id", f"Duplicate item ID '{cid}'."))
            continue
        selected_ids.add(cid)
        item_by_id[cid] = item

        kind = str(item.get("kind") or "").strip()
        if kind not in allowed_kinds:
            issues.append(
                ValidationIssue(
                    "INVALID_KIND",
                    f"{p}.kind",
                    f"kind '{kind}' must be one of {sorted(allowed_kinds)}.",
                )
            )

        tracks = item.get("tracks")
        if not isinstance(tracks, list) or not tracks:
            issues.append(ValidationIssue("MISSING_TRACKS", f"{p}.tracks", "tracks must be a non-empty list."))
        else:
            for t in tracks:
                if str(t) not in allowed_tracks:
                    issues.append(
                        ValidationIssue(
                            "INVALID_TRACK",
                            f"{p}.tracks",
                            f"track '{t}' must be one of {sorted(allowed_tracks)}.",
                        )
                    )

        title = str(item.get("title") or "").strip()
        summary = str(item.get("summary") or "").strip()
        note = str(item.get("note") or "").strip()
        if len(title) < 6:
            issues.append(ValidationIssue("TITLE_SHORT", f"{p}.title", "title must be at least 6 characters."))
        if len(summary) < 15:
            issues.append(ValidationIssue("SUMMARY_SHORT", f"{p}.summary", "summary must be at least 15 characters."))

        _check_cliches(title, f"{p}.title", banned_cliches, issues)
        _check_cliches(summary, f"{p}.summary", banned_cliches, issues)
        _check_cliches(note, f"{p}.note", banned_cliches, issues)

    # 2b. Minimum selected items per tier (e.g. media / WeChat floor)
    min_items_by_tier = cur_cfg.get("min_items_by_tier") or {}
    for tier_key, req_raw in min_items_by_tier.items():
        tier = str(tier_key).strip()
        req = int(req_raw or 0)
        if not tier or req <= 0:
            continue
        pool_tier_ids = [
            str(c.get("id"))
            for c in candidates
            if c.get("id") and str(c.get("tier") or "") == tier
        ]
        effective_req = min(req, len(pool_tier_ids), cfg_max_items)
        if effective_req <= 0:
            continue
        selected_tier_count = sum(
            1 for cid in selected_ids if str((cand_map.get(cid) or {}).get("tier") or "") == tier
        )
        if selected_tier_count < effective_req:
            unpicked = [cid for cid in pool_tier_ids if cid not in selected_ids][:6]
            hint = f" Available unpicked IDs in tier '{tier}': {', '.join(unpicked)}." if unpicked else ""
            issues.append(
                ValidationIssue(
                    code="TIER_QUOTA_UNMET",
                    path="$.items",
                    message=f"Expected at least {effective_req} items from tier '{tier}', got {selected_tier_count}.{hint}",
                )
            )

    # 3. Top Picks
    top_picks = curated.get("top_picks")
    if not isinstance(top_picks, list) or len(top_picks) < effective_top_picks:
        issues.append(
            ValidationIssue(
                "INVALID_TOP_PICKS",
                "$.top_picks",
                f"top_picks must list at least {effective_top_picks} valid item IDs.",
            )
        )
    else:
        seen_tp: set[str] = set()
        tp_primary_tracks: set[str] = set()
        for idx, tid in enumerate(top_picks):
            tstr = str(tid or "").strip()
            if tstr in seen_tp:
                issues.append(ValidationIssue("DUPLICATE_TOP_PICK", f"$.top_picks[{idx}]", f"Duplicate top pick '{tstr}'."))
                continue
            seen_tp.add(tstr)
            if tstr not in item_by_id:
                issues.append(
                    ValidationIssue(
                        "TOP_PICK_NOT_IN_ITEMS",
                        f"$.top_picks[{idx}]",
                        f"top_pick '{tstr}' must exist in curated items.",
                    )
                )
            else:
                note = str(item_by_id[tstr].get("note") or "").strip()
                if len(note) < 12:
                    issues.append(
                        ValidationIssue(
                            "TOP_PICK_MISSING_NOTE",
                            f"$.top_picks[{idx}]",
                            f"top_pick '{tstr}' requires a concise engineering note (>= 12 chars).",
                        )
                    )
                cand_rec = cand_map.get(tstr) or {}
                if cand_rec.get("seen_recently") and fresh_cand_count >= effective_top_picks:
                    issues.append(
                        ValidationIssue(
                            "TOP_PICK_SEEN_RECENTLY",
                            f"$.top_picks[{idx}]",
                            f"top_pick '{tstr}' was already covered in recent days; replace with a fresh event.",
                        )
                    )
                item_tracks = item_by_id[tstr].get("tracks") or []
                if isinstance(item_tracks, list) and item_tracks:
                    tp_primary_tracks.add(str(item_tracks[0]))

        min_tp_tracks = int(cur_cfg.get("min_top_pick_tracks", 2))
        if (
            len(seen_tp) >= 2
            and len(available_primary_tracks) >= min_tp_tracks
            and len(tp_primary_tracks) < min_tp_tracks
        ):
            issues.append(
                ValidationIssue(
                    "TOP_PICKS_LOW_DIVERSITY",
                    "$.top_picks",
                    f"top_picks must span at least {min_tp_tracks} distinct primary tracks; currently only {sorted(tp_primary_tracks)}.",
                )
            )

    # 4. Trends
    trends = curated.get("trends")
    if not isinstance(trends, list):
        issues.append(ValidationIssue("MISSING_TRENDS", "$.trends", "trends must be an array."))
    else:
        if len(trends) < effective_min_trends or len(trends) > cfg_max_trends:
            issues.append(
                ValidationIssue(
                    "TRENDS_COUNT",
                    "$.trends",
                    f"Expected between {effective_min_trends} and {cfg_max_trends} trends, got {len(trends)}.",
                )
            )
        for idx, tr in enumerate(trends):
            tp = f"$.trends[{idx}]"
            if not isinstance(tr, dict):
                issues.append(ValidationIssue("INVALID_TREND", tp, "Each trend must be an object."))
                continue
            ttitle = str(tr.get("title") or "").strip()
            tbody = str(tr.get("body") or "").strip()
            if len(ttitle) < 6:
                issues.append(ValidationIssue("TREND_TITLE_SHORT", f"{tp}.title", "Trend title too short."))
            if len(tbody) < 30:
                issues.append(ValidationIssue("TREND_BODY_SHORT", f"{tp}.body", "Trend body must be at least 30 chars."))
            _check_cliches(ttitle, f"{tp}.title", banned_cliches, issues)
            _check_cliches(tbody, f"{tp}.body", banned_cliches, issues)

            ev_ids = tr.get("evidence_ids")
            if not isinstance(ev_ids, list):
                issues.append(ValidationIssue("MISSING_EVIDENCE", f"{tp}.evidence_ids", "evidence_ids must be a list."))
                continue
            unique_ev: list[str] = []
            for eid in ev_ids:
                estr = str(eid or "").strip()
                if estr not in item_by_id:
                    issues.append(
                        ValidationIssue(
                            "INVALID_EVIDENCE_ID",
                            f"{tp}.evidence_ids",
                            f"evidence_id '{estr}' does not exist in curated items.",
                        )
                    )
                elif estr not in unique_ev:
                    unique_ev.append(estr)
            req_ev = min(min_ev, len(item_by_id)) if item_by_id else min_ev
            if len(unique_ev) < req_ev:
                issues.append(
                    ValidationIssue(
                        "INSUFFICIENT_EVIDENCE",
                        f"{tp}.evidence_ids",
                        f"Each trend requires at least {req_ev} unique valid evidence_ids.",
                    )
                )

    return issues


def validate_site(site_dir: Path, data_dir: Path | None = None) -> list[str]:
    """Post-build integrity validator for static site artifacts, monthly shards, and Atom XML."""
    errors: list[str] = []
    required = (
        "index.html",
        "style.css",
        "app.js",
        ".nojekyll",
        "data/site_meta.json",
        "data/manifest.json",
        "data/search/index.json",
        "feed/atom.xml",
    )
    for rel in required:
        if not (site_dir / rel).exists():
            errors.append(f"Missing required site file: site/{rel}")
    if errors:
        return errors

    manifest = json.loads((site_dir / "data" / "manifest.json").read_text(encoding="utf-8"))
    days = manifest.get("days") or []
    if not days:
        errors.append("manifest.json contains 0 daily issues.")

    for dmeta in days:
        d = dmeta.get("date")
        day_path = site_dir / "data" / "daily" / f"{d}.json"
        if not day_path.exists():
            errors.append(f"Missing compiled daily file: {day_path}")
            continue
        payload = json.loads(day_path.read_text(encoding="utf-8"))
        items = payload.get("items") or []
        if not items:
            errors.append(f"{d}.json has 0 items.")
            continue
        ids = {str(it.get("id") or "") for it in items}
        for it in items:
            purl = str(it.get("primary_url") or "")
            if not purl.startswith(("http://", "https://")):
                errors.append(f"{d}.json item {it.get('id')} has invalid primary_url: {purl}")
            if not it.get("tracks"):
                errors.append(f"{d}.json item {it.get('id')} missing tracks.")
        for tr in payload.get("trends") or []:
            for eid in tr.get("evidence_ids") or []:
                if eid not in ids:
                    errors.append(f"{d}.json trend references unknown evidence_id: {eid}")

    search_index = json.loads((site_dir / "data" / "search" / "index.json").read_text(encoding="utf-8"))
    for shard in search_index.get("shards") or []:
        month = shard.get("month")
        shard_path = site_dir / "data" / "search" / f"{month}.json"
        if not shard_path.exists():
            errors.append(f"Missing monthly search shard: {shard_path}")
        else:
            sdata = json.loads(shard_path.read_text(encoding="utf-8"))
            if not isinstance(sdata.get("items"), list):
                errors.append(f"Invalid search shard format: {shard_path}")

    try:
        root = ET.parse(site_dir / "feed" / "atom.xml").getroot()
        if not root.tag.endswith("feed"):
            errors.append("atom.xml root element is not <feed>.")
    except ET.ParseError as exc:
        errors.append(f"atom.xml XML parse error: {exc}")

    return errors
