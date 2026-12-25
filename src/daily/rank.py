from __future__ import annotations

import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .dedup import deduplicate_entries, load_recent_history, token_found, tokenize

KIND_RULES: list[tuple[str, list[str], int]] = [
    ("Paper", ["arxiv", "paper", "benchmark", "theorem", "neurips", "icml", "iclr", "cvpr", "论文", "基准", "实验室"], 3),
    ("Open Source", ["github.com", "open source", "open-source", "open weights", "apache-2.0", "mit license", "开源", "仓库", "repo", "sdk", "cli"], 2),
    ("Release", ["announcing", "introducing", "launching", "release", "v1.", "v2.", "api", "发布", "推出", "上线", "正式版"], 2),
    ("Engineering", ["kernel", "kv cache", "quantization", "architecture", "postmortem", "latency", "throughput", "how we built", "优化", "架构", "实测", "算子"], 2),
    ("Builder Signal", ["podcast", "interview", "karpathy", "altman", "amodei", "lecun", "hassabis", "播客", "访谈", "观点", "直言"], 2),
    ("Industry", ["funding", "raised", "valuation", "acquisition", "regulation", "policy", "revenue", "融资", "估值", "收购", "财报", "监管", "法案"], 2),
]


def match_tracks(
    title: str,
    summary: str,
    tracks_cfg: list[dict[str, Any]],
) -> tuple[list[str], float]:
    blob = f"{title} {summary}"
    lower_blob = blob.lower()
    have_tokens = tokenize(blob)

    hits: list[tuple[str, float]] = []
    for track in tracks_cfg:
        name = str(track.get("name") or "").strip()
        if not name:
            continue
        keywords = track.get("keywords") or []
        matched = 0
        for kw in keywords:
            kw_s = str(kw).strip().lower()
            if not kw_s:
                continue
            if " " in kw_s or "-" in kw_s or len(kw_s) <= 3:
                if kw_s in lower_blob:
                    matched += 1
            else:
                kw_tokens = tokenize(kw_s)
                if kw_tokens and all(token_found(tok, have_tokens) for tok in kw_tokens):
                    matched += 1
                elif kw_s in lower_blob:
                    matched += 1
        if matched > 0:
            score = min(1.0, 0.5 + 0.25 * (matched - 1))
            hits.append((name, score))

    hits.sort(key=lambda pair: pair[1], reverse=True)
    matched_names = [name for name, _ in hits[:3]]
    best_rel = hits[0][1] if hits else 0.15
    return matched_names, best_rel


def infer_kind(title: str, summary: str, tier: str, entity_keys: list[str]) -> str:
    if tier == "papers" or any(k.startswith("arxiv:") for k in entity_keys):
        return "Paper"
    if tier == "opensource":
        return "Open Source"
    if tier == "builders":
        return "Builder Signal"

    text = f"{title} {summary}".lower()
    scores: dict[str, int] = {kind: 0 for kind, _, _ in KIND_RULES}
    if tier == "official":
        scores["Release"] += 2
    elif tier == "engineering":
        scores["Engineering"] += 2
    if any(k.startswith("github:") for k in entity_keys):
        scores["Open Source"] += 2

    for kind, kws, weight in KIND_RULES:
        for kw in kws:
            if kw in text:
                scores[kind] += weight

    best_kind, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_kind if best_score > 0 else "Industry"


def freshness_score(date_iso: str | None, now_ts: float, half_life_hours: float = 36.0) -> float:
    if not date_iso:
        return 0.45
    try:
        dt = datetime.fromisoformat(str(date_iso).replace("Z", "+00:00"))
        age_hours = max(0.0, (now_ts - dt.timestamp()) / 3600.0)
        hl = max(1.0, float(half_life_hours))
        return round(math.pow(0.5, age_hours / hl), 4)
    except ValueError:
        return 0.45


def apply_tier_floors(
    ranked: list[dict[str, Any]],
    limit: int,
    min_by_tier: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Select top `limit` items while guaranteeing per-tier minimums whenever available."""
    if limit <= 0 or not ranked:
        return []
    selected_idx = list(range(min(limit, len(ranked))))
    floors = {
        str(tier): int(req)
        for tier, req in (min_by_tier or {}).items()
        if str(tier).strip() and int(req) > 0
    }
    if not floors:
        return [ranked[i] for i in selected_idx]

    selected_set = set(selected_idx)
    for tier, min_req in floors.items():
        have = sum(1 for i in selected_idx if str(ranked[i].get("tier") or "") == tier)
        need = min_req - have
        if need <= 0:
            continue
        extras = [
            i for i in range(len(ranked))
            if i not in selected_set and str(ranked[i].get("tier") or "") == tier
        ][:need]
        for extra_i in extras:
            if len(selected_idx) < limit:
                selected_idx.append(extra_i)
                selected_set.add(extra_i)
                continue
            tier_counts: dict[str, int] = {}
            for i in selected_idx:
                t = str(ranked[i].get("tier") or "")
                tier_counts[t] = tier_counts.get(t, 0) + 1
            evict_pos: int | None = None
            for pos in range(len(selected_idx) - 1, -1, -1):
                t = str(ranked[selected_idx[pos]].get("tier") or "")
                if tier_counts.get(t, 0) > floors.get(t, 0):
                    evict_pos = pos
                    break
            if evict_pos is None:
                break
            removed_i = selected_idx.pop(evict_pos)
            selected_set.remove(removed_i)
            selected_idx.append(extra_i)
            selected_set.add(extra_i)

    selected_idx.sort()
    return [ranked[i] for i in selected_idx]


def cluster_and_rank(
    raw_entries: list[dict[str, Any]],
    config: dict[str, Any],
    target_date: str,
    data_daily_dir: Path | None = None,
    now_ts: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    ranking_cfg = config.get("ranking") or {}
    blocked_words = [str(w).strip().lower() for w in (ranking_cfg.get("blocked_words") or []) if str(w).strip()]
    half_life = float(ranking_cfg.get("freshness_half_life_hours", 36.0))
    lookback_days = int(ranking_cfg.get("cross_day_lookback_days", 4))
    cross_day_penalty = float(ranking_cfg.get("cross_day_penalty", 0.35))
    jaccard_threshold = float(ranking_cfg.get("title_jaccard_threshold", 0.45))
    pool_max = int(ranking_cfg.get("candidate_pool_max", 80))

    visible: list[dict[str, Any]] = []
    blocked_count = 0
    for entry in raw_entries:
        blob = f"{entry.get('title', '')} {entry.get('summary', '')}".lower()
        if any(w in blob for w in blocked_words):
            blocked_count += 1
            continue
        visible.append(entry)

    recent_keys, recent_urls = load_recent_history(data_daily_dir, target_date, lookback_days)
    clusters = deduplicate_entries(
        visible,
        jaccard_threshold=jaccard_threshold,
        recent_entity_keys=recent_keys,
        recent_urls=recent_urls,
    )

    ts = now_ts if now_ts is not None else time.time()
    tracks_cfg = config.get("tracks") or []

    ranked: list[dict[str, Any]] = []
    for cl in clusters:
        matched_tracks, rel = match_tracks(cl["title"], cl["summary"], tracks_cfg)
        for dt in cl.pop("default_tracks", None) or []:
            if dt not in matched_tracks:
                matched_tracks.insert(0, dt)
                rel = max(rel, 0.75)
        matched_tracks = matched_tracks[:3]
        if not matched_tracks:
            matched_tracks = ["Frontier"]
        fresh = freshness_score(cl.get("date"), ts, half_life_hours=half_life)
        heat = float(cl.pop("max_norm_heat", 0.0))
        resonance_count = int(cl.get("resonance_count", 1))
        resonance_bonus = min(0.27, 0.09 * (resonance_count - 1))
        penalty = cross_day_penalty if cl.get("seen_recently") else 0.0

        score = round(max(0.0, 0.55 * rel + 0.25 * fresh + 0.12 * heat + resonance_bonus - penalty), 4)
        cl["suggested_tracks"] = matched_tracks
        cl["suggested_kind"] = infer_kind(cl["title"], cl["summary"], cl["tier"], cl.get("entity_keys") or [])
        cl["score"] = score
        cl["score_parts"] = {
            "relevance": round(rel, 3),
            "freshness": round(fresh, 3),
            "heat": round(heat, 3),
            "resonance_bonus": round(resonance_bonus, 3),
            "cross_day_penalty": round(penalty, 3),
        }
        ranked.append(cl)

    ranked.sort(key=lambda c: (c["score"], c["resonance_count"]), reverse=True)
    min_by_tier = ranking_cfg.get("min_candidates_by_tier") or {}
    candidates = apply_tier_floors(ranked, pool_max, min_by_tier)
    for idx, c in enumerate(candidates, 1):
        c["id"] = f"E{idx:03d}"

    stats = {
        "raw_articles": len(raw_entries),
        "blocked_filtered": blocked_count,
        "unique_clusters": len(ranked),
        "candidate_count": len(candidates),
        "multi_source_clusters": sum(1 for c in ranked if c["resonance_count"] >= 2),
        "seen_recently_clusters": sum(1 for c in ranked if c.get("seen_recently")),
    }
    return candidates, stats


def format_candidates_for_agent(candidates_payload: dict[str, Any]) -> str:
    date_str = candidates_payload.get("date", "")
    candidates = candidates_payload.get("candidates") or []
    lines = [
        f"# {date_str} 候选事件池（共 {len(candidates)} 条，按相关度、时效、热度与跨源共振排序）",
        "",
        "注意：候选摘要刻意省略原始 URL。策展输出只需引用短 ID（如 E001），构建器会按 ID 确定性回填链接与热度。",
        "",
    ]
    for c in candidates:
        srcs = " / ".join(
            f"{s['name']}" + (f"({s['heat']} {s['heat_unit']})" if s.get("heat") else "")
            for s in (c.get("sources") or [])[:4]
        )
        flags: list[str] = []
        if c.get("resonance_count", 1) >= 2:
            flags.append(f"{c['resonance_count']}源共振")
        if c.get("seen_recently"):
            flags.append("近几日已报道")
        if c.get("entity_keys"):
            flags.append(",".join(c["entity_keys"][:2]))
        tracks_str = ", ".join(c.get("suggested_tracks") or [])
        tier_str = str(c.get("tier") or "")
        meta = " | ".join(
            [p for p in [f"主线:{tracks_str}", f"档位:{tier_str}" if tier_str else "", f"来源:{srcs}", *flags] if p]
        )
        summary = c.get("summary") or "（无摘要，请仅基于标题事实概括，严禁编造数字）"
        lines.append(f"- **{c['id']}** [{c.get('suggested_kind', 'Industry')}] ({meta})")
        lines.append(f"  标题: {c['title']}")
        lines.append(f"  摘要: {summary}")
    return "\n".join(lines) + "\n"
