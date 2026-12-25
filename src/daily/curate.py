from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from .config import track_names
from .models import CurationRunResult, DEFAULT_KINDS, ValidationIssue
from .rank import apply_tier_floors, format_candidates_for_agent
from .validate import validate_curated


class LLMResponse:
    def __init__(
        self,
        content: str,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        model: str = "",
    ) -> None:
        self.content = content
        self.latency_ms = latency_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.model = model


class ChatClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse: ...


class OpenAICompatClient:
    """Zero-dependency OpenAI Chat Completions client (works with Gemini, DeepSeek, OpenAI, OpenRouter)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        temperature: float = 0.2,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(
        cls,
        config: dict[str, Any],
        model_override: str | None = None,
    ) -> "OpenAICompatClient":
        llm_cfg = config.get("llm") or {}
        api_key = (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if not api_key:
            raise ValueError("Missing LLM_API_KEY (or GEMINI_API_KEY / OPENAI_API_KEY) environment variable.")
        base_url = (
            os.environ.get("LLM_BASE_URL")
            or str(llm_cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta/openai/")
        ).strip()
        model = (
            model_override
            or os.environ.get("LLM_MODEL")
            or str(llm_cfg.get("model") or "gemini-3.8-flash")
        ).strip()
        temp = float(llm_cfg.get("temperature", 0.2))
        timeout = float(llm_cfg.get("timeout_seconds", 90.0))
        return cls(api_key=api_key, base_url=base_url, model=model, temperature=temp, timeout_seconds=timeout)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "minho-ai-daily/0.1",
        }
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        started = time.time()
        try:
            data = self._post(payload)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                payload.pop("response_format", None)
                data = self._post(payload)
            else:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc

        latency_ms = (time.time() - started) * 1000.0
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("LLM API returned empty choices")
        content = str((choices[0].get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            model=str(data.get("model") or self.model),
        )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model output")
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Could not locate JSON object in model output")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON root is not an object")
    return parsed


def build_curation_messages(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, str]]:
    cur_cfg = config.get("curation") or {}
    allowed_tracks = track_names(config)
    allowed_kinds = list(config.get("kinds") or DEFAULT_KINDS)
    banned = cur_cfg.get("banned_cliches") or []

    candidates = candidates_payload.get("candidates") or []
    cand_count = len(candidates)
    min_items = min(int(cur_cfg.get("min_items", 15)), cand_count)
    max_items = min(int(cur_cfg.get("max_items", 35)), cand_count)
    top_n = min(int(cur_cfg.get("top_picks_count", 4)), min_items)
    min_tr = min(int(cur_cfg.get("min_trends", 3)), max(1, min_items // 2))
    max_tr = int(cur_cfg.get("max_trends", 5))
    min_ev = int(cur_cfg.get("min_evidence_per_trend", 2))
    target_date = candidates_payload.get("date", "")

    tier_available: dict[str, int] = {}
    for c in candidates:
        t = str(c.get("tier") or "")
        if t:
            tier_available[t] = tier_available.get(t, 0) + 1
    tier_floor_parts: list[str] = []
    for tier, req in (cur_cfg.get("min_items_by_tier") or {}).items():
        eff = min(int(req), tier_available.get(str(tier), 0), max_items)
        if eff > 0:
            tier_floor_parts.append(f"「档位:{tier}」至少 {eff} 条")
    tier_floor_rule = (
        f" 硬约束（来源档位下限）：items 中必须包含 {'、'.join(tier_floor_parts)}（优先选择有工程深度、一手实测或来自指定公众号/深度媒体的高价值条目）。"
        if tier_floor_parts
        else ""
    )

    system_prompt = (
        "你是 Minho AI Daily 的技术编辑，长期关注 AI Agent & Harness、Agent Eval、RSI、Training & Post-Training、"
        "AI Infra、Diffusion & Multimodal 与人文思考。\n"
        "严格遵守以下规则，只输出单个合法 JSON 对象，不要输出任何 Markdown 解释：\n"
        f"1. 只能引用候选池中真实存在的短 ID（例如 E001），绝不编造新 ID，也不要在 JSON 中写 URL。\n"
        f"2. items 精选 {min_items} 到 {max_items} 条高信噪比进展；优先选有实质技术细节、开源代码、评测数字或跨源共振的事件，避开近几日已重复报道的旧闻。{tier_floor_rule}\n"
        f"3. 每条 item 包含字段：id, kind, tracks, title, summary, note。\n"
        f"   - kind 必须互斥单选，取值仅限：{json.dumps(allowed_kinds, ensure_ascii=False)}\n"
        f"   - tracks 为 1 到 3 个标签的数组，取值仅限：{json.dumps(allowed_tracks, ensure_ascii=False)}\n"
        "   - title：去掉震惊体，直说「谁 + 做了什么 + 关键指标」。\n"
        "   - summary：35-95 字客观事实陈述，只用候选池里给出的信息，绝不编造数字。\n"
        "   - note：工程或研究视角简评（30-75 字）。top_picks 中的条目必填 note，其余条目无额外判断可留空字符串。\n"
        f"4. top_picks 必须恰好包含 {top_n} 个头版重点 item ID（按重要度从高到低排序，且都在 items 中）。"
        "入选标准必须同时参考以下 4 条："
        "(a) 有一手可验证产物（论文+代码/权重、正式发布、官方技术报告或带实测数据的工程文章），排除纯二手转述或无数据预告；"
        "(b) 对 Agent Harness、RSI、后训练、推理系统或扩散蒸馏有实质做法或成本增量；"
        "(c) 优先有跨源共振（>=2 源）或高单源热度背书；"
        "(d) 必须是真正的新变化，禁止将标记为「近几日已报道」的条目选入 top_picks。"
        "硬约束：当候选覆盖多个主线时，top_picks 至少覆盖 2 个不同主线，不要全挤在同一主线。\n"
        f"5. trends 包含 {min_tr} 到 {max_tr} 条跨事件趋势判断，每条含 title、body（80-180 字，给出明确判断与工程启示）和 evidence_ids（至少 {min_ev} 个存在于 items 中的不同 ID）。\n"
        "6. daily_take 用 2-3 句（70-160 字）概括当日主线。\n"
        f"7. 禁用公关套话与震惊体词表：{json.dumps(banned, ensure_ascii=False)}。\n"
        "输出 JSON 顶层结构：{\"date\": \"YYYY-MM-DD\", \"daily_take\": \"...\", \"top_picks\": [...], \"trends\": [...], \"items\": [...]}"
    )

    digest = format_candidates_for_agent(candidates_payload)
    user_prompt = f"日期：{target_date}\n\n请基于以下候选事件池完成策展并输出严格 JSON：\n\n{digest}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def build_repair_prompt(issues: list[ValidationIssue]) -> str:
    lines = [
        "你刚才输出的 JSON 未通过确定性门禁校验，请逐条修正以下问题，并重新输出完整的合法 JSON 对象（不要输出额外说明）："
    ]
    for err in issues[:20]:
        lines.append(f"- [{err.code}] {err.path}: {err.message}")
    return "\n".join(lines)


def curate_with_llm(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
    client: ChatClient,
    max_repair_rounds: int | None = None,
) -> CurationRunResult:
    cur_cfg = config.get("curation") or {}
    retries = int(cur_cfg.get("max_repair_rounds", 2)) if max_repair_rounds is None else max_repair_rounds
    messages = build_curation_messages(candidates_payload, config)

    total_latency = 0.0
    total_prompt_tok = 0
    total_comp_tok = 0
    total_tok = 0
    raw_outputs: list[str] = []
    initial_errors: list[ValidationIssue] = []
    last_errors: list[ValidationIssue] = []
    last_curated: dict[str, Any] | None = None
    first_pass_ok = False
    model_used = client.model

    for attempt in range(1, retries + 2):
        resp = client.chat(messages)
        total_latency += resp.latency_ms
        total_prompt_tok += resp.prompt_tokens
        total_comp_tok += resp.completion_tokens
        total_tok += resp.total_tokens
        model_used = resp.model or model_used
        raw_outputs.append(resp.content)

        try:
            parsed = extract_json_object(resp.content)
            errors = validate_curated(parsed, candidates_payload, config)
        except Exception as exc:
            parsed = None
            errors = [ValidationIssue("JSON_PARSE_ERROR", "$", str(exc))]

        if attempt == 1:
            initial_errors = list(errors)
            first_pass_ok = len(errors) == 0

        last_curated = parsed
        last_errors = errors
        if not errors and parsed is not None:
            return CurationRunResult(
                curated=parsed,
                attempts=attempt,
                first_pass_ok=first_pass_ok,
                final_ok=True,
                initial_errors=initial_errors,
                final_errors=[],
                latency_ms=round(total_latency, 1),
                prompt_tokens=total_prompt_tok,
                completion_tokens=total_comp_tok,
                total_tokens=total_tok,
                raw_outputs=raw_outputs,
                model=model_used,
            )

        if attempt <= retries:
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": build_repair_prompt(errors)})

    return CurationRunResult(
        curated=last_curated,
        attempts=retries + 1,
        first_pass_ok=first_pass_ok,
        final_ok=False,
        initial_errors=initial_errors,
        final_errors=last_errors,
        latency_ms=round(total_latency, 1),
        prompt_tokens=total_prompt_tok,
        completion_tokens=total_comp_tok,
        total_tokens=total_tok,
        raw_outputs=raw_outputs,
        model=model_used,
    )


def heuristic_curate(candidates_payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Deterministic offline fallback curator for local dry-runs without an LLM key."""
    cur_cfg = config.get("curation") or {}
    banned = [str(w) for w in (cur_cfg.get("banned_cliches") or []) if str(w).strip()]
    candidates = candidates_payload.get("candidates") or []
    target_n = min(max(int(cur_cfg.get("min_items", 15)), 20), int(cur_cfg.get("max_items", 35)), len(candidates))
    chosen = apply_tier_floors(candidates, target_n, cur_cfg.get("min_items_by_tier"))

    def scrub(text: str) -> str:
        out = text
        for word in banned:
            out = out.replace(word, "")
        return out.strip()

    top_count = min(int(cur_cfg.get("top_picks_count", 4)), len(chosen))
    fresh_pool = [c for c in chosen if not c.get("seen_recently")]
    pick_source = fresh_pool if len(fresh_pool) >= top_count else chosen

    # Select top_picks prioritizing score while enforcing track diversity (>= 2 primary tracks when available).
    top_ids: list[str] = []
    used_primary_tracks: set[str] = set()
    for c in pick_source:
        if len(top_ids) >= top_count:
            break
        primary_track = (c.get("suggested_tracks") or ["Frontier"])[0]
        if len(top_ids) == top_count - 1 and len(used_primary_tracks) == 1:
            alt = next(
                (
                    x for x in pick_source
                    if x["id"] not in top_ids
                    and (x.get("suggested_tracks") or ["Frontier"])[0] not in used_primary_tracks
                ),
                None,
            )
            if alt is not None:
                top_ids.append(alt["id"])
                used_primary_tracks.add((alt.get("suggested_tracks") or ["Frontier"])[0])
                continue
        top_ids.append(c["id"])
        used_primary_tracks.add(primary_track)

    items: list[dict[str, Any]] = []

    for c in chosen:
        title = scrub(str(c.get("title") or ""))
        if len(title) < 6:
            title = f"{c.get('primary_source', 'AI')} 动态更新"
        summary = scrub(str(c.get("summary") or ""))
        if len(summary) < 15:
            summary = f"来自 {c.get('primary_source', '公开信源')} 的最新更新：{title}。"
        note = ""
        if c["id"] in top_ids:
            tracks_txt = " / ".join(c.get("suggested_tracks") or ["Frontier"])
            note = f"启发式离线草案（主线 {tracks_txt}，综合得分 {c.get('score', 0)}，共振源 {c.get('resonance_count', 1)} 个）。"
        items.append(
            {
                "id": c["id"],
                "kind": c.get("suggested_kind") or "Industry",
                "tracks": list(c.get("suggested_tracks") or ["Frontier"]),
                "title": title,
                "summary": summary,
                "note": note,
            }
        )

    by_track: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_track.setdefault(it["tracks"][0], []).append(it)

    trends: list[dict[str, Any]] = []
    for tname, group in sorted(by_track.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(group) >= 2 and len(trends) < 4:
            ev = [g["id"] for g in group[:4]]
            sample_titles = "；".join(g["title"][:32] for g in group[:2])
            trends.append(
                {
                    "title": f"{tname} 方向今日动态集中（{len(group)} 条）",
                    "body": f"启发式离线汇总显示 {tname} 今日共有 {len(group)} 条入选进展，代表条目包括：{sample_titles}。建议配置 LLM_API_KEY 或使用本地 Agent 生成深度分析。",
                    "evidence_ids": ev,
                }
            )
    if not trends and len(items) >= 2:
        trends.append(
            {
                "title": "当日高分候选事件离线汇总",
                "body": f"离线启发式模式按相关度、时效与共振选出 {len(items)} 条重点进展，涵盖多个主线方向，待模型或人工进一步补充工程判断。",
                "evidence_ids": [it["id"] for it in items[: min(3, len(items))]],
            }
        )

    top_tracks = ", ".join(list(by_track.keys())[:3]) or "AI 工程"
    date_str = str(candidates_payload.get("date") or "")
    daily_take = (
        f"{date_str} 共筛出 {len(items)} 条多源情报，信号主要集中在 {top_tracks} 方向。"
        "当前为离线启发式草案，用于验证采集、去重、回填与静态站点构建链路。"
    )
    return {
        "date": date_str,
        "daily_take": daily_take,
        "top_picks": top_ids,
        "trends": trends,
        "items": items,
    }
