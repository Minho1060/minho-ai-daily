from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol

from .config import track_names
from .models import CurationRunResult, DEFAULT_KINDS, ValidationIssue
from .rank import (
    apply_tier_floors,
    format_candidates_for_stage1,
    format_candidates_for_stage2,
)
from .validate import validate_curated

EnrichFn = Callable[[dict[str, Any], list[str]], dict[str, int]]


class LLMResponse:
    def __init__(
        self,
        content: str,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        model: str = "",
        thinking_tokens: int = 0,
    ) -> None:
        self.content = content
        self.latency_ms = latency_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.thinking_tokens = thinking_tokens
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
        reasoning_effort: str = "",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.reasoning_effort = str(reasoning_effort or "").strip()

    @classmethod
    def from_env(
        cls,
        config: dict[str, Any],
        model_override: str | None = None,
        reasoning_effort_override: str | None = None,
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
        reasoning_effort = (
            reasoning_effort_override
            if reasoning_effort_override is not None
            else (os.environ.get("LLM_REASONING_EFFORT") or str(llm_cfg.get("reasoning_effort") or ""))
        ).strip()
        temp = float(llm_cfg.get("temperature", 0.2))
        timeout = float(llm_cfg.get("timeout_seconds", 90.0))
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temp,
            timeout_seconds=timeout,
            reasoning_effort=reasoning_effort,
        )

    @classmethod
    def stage1_from_env(
        cls,
        config: dict[str, Any],
        model_override: str | None = None,
    ) -> "OpenAICompatClient":
        llm_cfg = config.get("llm") or {}
        stage1_model = (
            model_override
            or os.environ.get("LLM_STAGE1_MODEL")
            or str(llm_cfg.get("stage1_model") or "")
        ).strip()
        stage1_effort = (
            os.environ.get("LLM_STAGE1_REASONING_EFFORT")
            or str(llm_cfg.get("stage1_reasoning_effort") or llm_cfg.get("reasoning_effort") or "")
        ).strip()
        return cls.from_env(
            config,
            model_override=stage1_model or None,
            reasoning_effort_override=stage1_effort,
        )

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
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        started = time.time()
        data: dict[str, Any] | None = None
        for drop_key in (None, "reasoning_effort", "response_format"):
            if drop_key is not None:
                if drop_key not in payload:
                    continue
                payload.pop(drop_key, None)
            try:
                data = self._post(payload)
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and ("reasoning_effort" in payload or "response_format" in payload):
                    continue
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc
        if data is None:
            raise RuntimeError("LLM API returned no payload after fallback retries.")

        latency_ms = (time.time() - started) * 1000.0
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("LLM API returned empty choices")
        content = str((choices[0].get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        think_tok = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
        if think_tok <= 0 and total_tok > prompt_tok + comp_tok:
            think_tok = total_tok - prompt_tok - comp_tok
        return LLMResponse(
            content=content,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            model=str(data.get("model") or self.model),
            thinking_tokens=think_tok,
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


def _format_track_guide(config: dict[str, Any]) -> str:
    lines: list[str] = []
    for t in config.get("tracks") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        name = str(t["name"]).strip()
        desc = str(t.get("description") or "").strip()
        if desc:
            lines.append(f"     * {name}：{desc}")
        else:
            lines.append(f"     * {name}")
    return "\n".join(lines)


def _format_editorial_preferences(config: dict[str, Any]) -> str:
    prefs = (config.get("curation") or {}).get("editorial_preferences") or {}
    prefer = [str(x).strip() for x in (prefs.get("prefer") or []) if str(x).strip()]
    deprioritize = [str(x).strip() for x in (prefs.get("deprioritize") or []) if str(x).strip()]
    parts: list[str] = []
    if prefer:
        parts.append("   - 优先入选：" + "；".join(prefer) + "。")
    if deprioritize:
        parts.append("   - 降权回避：" + "；".join(deprioritize) + "。")
    return "\n".join(parts)


def build_stage1_messages(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, str]]:
    cur_cfg = config.get("curation") or {}
    candidates = candidates_payload.get("candidates") or []
    cand_count = len(candidates)
    short_min = min(int(cur_cfg.get("stage1_shortlist_min", 35)), cand_count)
    short_max = min(max(int(cur_cfg.get("stage1_shortlist_max", 45)), short_min), cand_count)
    target_date = candidates_payload.get("date", "")
    pref_block = _format_editorial_preferences(config)
    pref_section = f"\n编辑品位偏好：\n{pref_block}\n" if pref_block else ""

    soft_papers = int(cur_cfg.get("soft_max_papers", 0) or 0)
    soft_per_src = int(cur_cfg.get("soft_max_per_source", 0) or 0)
    balance_parts: list[str] = []
    if soft_papers > 0:
        balance_parts.append(f"论文类入围建议不超过约 {soft_papers + 5} 条（最终精选控制在 {soft_papers} 条以内）")
    if soft_per_src > 0:
        balance_parts.append(f"单一来源建议不超过约 {soft_per_src + 4} 条")
    balance_hint = f"（软配比建议：{'，'.join(balance_parts)}，给开源仓库、HN 工程讨论、官方与个人技术博客及优质中文长文留足席位）" if balance_parts else ""

    system_prompt = (
        "你是 Minho AI Daily 的主策划编辑，正在执行两阶段策展的第一阶段（全量标题扫描与初筛）。\n"
        "严格遵守以下规则，只输出单个合法 JSON 对象，不要输出任何 Markdown 解释：\n"
        f"1. 从下方全量去重事件索引中，挑选 {short_min} 到 {short_max} 个最值得进入第二阶段深读精编的候选短 ID（shortlist_ids），绝不编造不存在的 ID，也不要重复 ID。\n"
        f"2. 兼顾信源多样性与主题均衡：不要让单一来源（如 HF Daily Papers、arXiv 或 GitHub）独占全部名额，主动发掘官方实验室博客、深度工程博客、HN/X 一线讨论、优质中文技术与人文思考，以及真正有实质技术增量的论文与开源仓库{balance_hint}。\n"
        "3. 避开标记为「近几日已报道」的旧闻（除非有重大新进展），优先保留跨源共振或高信噪比一手进展。\n"
        "4. macro_signals：基于今日**全部**事件（不仅是入围条目），给出 3 到 5 条简明全盘趋势观察（每条 35-95 字，用纯文字概括主题与转向，**不要**在 macro_signals 中写 E001 这类短 ID）。\n"
        f"{pref_section}"
        "输出 JSON 顶层结构：{\"shortlist_ids\": [\"E001\", ...], \"macro_signals\": [\"...\", ...]}"
    )

    digest = format_candidates_for_stage1(candidates_payload)
    user_prompt = f"日期：{target_date}\n\n请通览今日全量去重事件索引，完成第一阶段初筛并输出严格 JSON：\n\n{digest}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


RE_SIGNAL_IDS = re.compile(r"[（(]?\s*(?:E\d{3,4}(?:\s*[,，、/]\s*E\d{3,4})*)\s*[）)]?")


def _strip_signal_ids(text: str) -> str:
    cleaned = RE_SIGNAL_IDS.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ；;，,")


def validate_stage1_output(
    parsed: Any,
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[str], list[str], list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    if not isinstance(parsed, dict):
        return [], [], [ValidationIssue("INVALID_ROOT", "$", "Stage 1 output must be a JSON object.")]

    cur_cfg = config.get("curation") or {}
    candidates = candidates_payload.get("candidates") or []
    cand_ids = {str(c.get("id") or "") for c in candidates if c.get("id")}
    min_items = int(cur_cfg.get("min_items", 15))
    short_min = min(int(cur_cfg.get("stage1_shortlist_min", 35)), len(cand_ids))
    short_max = min(max(int(cur_cfg.get("stage1_shortlist_max", 45)), short_min), len(cand_ids))
    # Tolerate slight under-count (e.g. 32 vs 35) and top up deterministically instead of paying for a full retry.
    hard_min = min(max(min_items, short_min - 5), short_min)

    raw_ids = parsed.get("shortlist_ids")
    valid_ids: list[str] = []
    hallucinated_count = 0
    seen: set[str] = set()
    if not isinstance(raw_ids, list):
        issues.append(ValidationIssue("MISSING_SHORTLIST", "$.shortlist_ids", "shortlist_ids must be an array."))
    else:
        for item in raw_ids:
            cid = str(item or "").strip()
            if not cid:
                continue
            if cid not in cand_ids:
                hallucinated_count += 1
                continue
            if cid not in seen:
                seen.add(cid)
                valid_ids.append(cid)

    if len(valid_ids) < hard_min:
        issues.append(
            ValidationIssue(
                "SHORTLIST_TOO_SMALL",
                "$.shortlist_ids",
                f"Expected at least {short_min} valid unique IDs, got {len(valid_ids)} (dropped {hallucinated_count} unknown IDs).",
            )
        )
    if len(valid_ids) > short_max:
        valid_ids = valid_ids[:short_max]

    raw_signals = parsed.get("macro_signals")
    signals: list[str] = []
    if isinstance(raw_signals, list):
        for s in raw_signals:
            cleaned_s = _strip_signal_ids(str(s or "").strip())
            if cleaned_s:
                signals.append(cleaned_s)
    if not signals:
        issues.append(
            ValidationIssue(
                "MISSING_MACRO_SIGNALS",
                "$.macro_signals",
                "macro_signals must include at least 1 concise full-day observation.",
            )
        )
    return valid_ids, signals[:6], issues


def _finalize_shortlist(
    picked_ids: list[str],
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    """Ensure shortlist respects configured size bounds and optional tier minimums."""
    cur_cfg = config.get("curation") or {}
    all_cands = candidates_payload.get("candidates") or []
    cand_map = {str(c.get("id") or ""): c for c in all_cands if c.get("id")}
    short_min = min(int(cur_cfg.get("stage1_shortlist_min", 35)), len(all_cands))
    short_max = min(max(int(cur_cfg.get("stage1_shortlist_max", 45)), short_min), len(all_cands))

    out: list[str] = []
    seen: set[str] = set()
    for cid in picked_ids:
        if cid in cand_map and cid not in seen:
            out.append(cid)
            seen.add(cid)

    # Top up from pre-ranked pool if Stage 1 fell slightly short (or failed and fell back).
    if len(out) < short_min:
        target_fill = short_max if not out else short_min
        for c in all_cands:
            cid = str(c.get("id") or "")
            if cid and cid not in seen:
                out.append(cid)
                seen.add(cid)
            if len(out) >= target_fill:
                break

    # Respect optional min_items_by_tier if explicitly configured.
    min_by_tier = cur_cfg.get("min_items_by_tier") or {}
    for tier_key, req_raw in min_by_tier.items():
        tier = str(tier_key).strip()
        req = int(req_raw or 0)
        if not tier or req <= 0:
            continue
        have = sum(1 for cid in out if str((cand_map.get(cid) or {}).get("tier") or "") == tier)
        if have >= req:
            continue
        for c in all_cands:
            cid = str(c.get("id") or "")
            if cid and cid not in seen and str(c.get("tier") or "") == tier:
                out.append(cid)
                seen.add(cid)
                have += 1
                if have >= req:
                    break

    return out[:short_max] if len(out) > short_max else out


def run_stage1_screening(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
    client: ChatClient,
    max_repair_rounds: int = 1,
) -> dict[str, Any]:
    base_messages = build_stage1_messages(candidates_payload, config)
    messages = list(base_messages)
    total_latency = 0.0
    total_prompt = 0
    total_comp = 0
    total_think = 0
    total_tok = 0
    raw_outputs: list[str] = []
    model_used = client.model
    best_ids: list[str] = []
    best_signals: list[str] = []
    ok = False
    attempts_used = 0

    for attempt in range(1, max_repair_rounds + 2):
        attempts_used = attempt
        resp = client.chat(messages)
        total_latency += resp.latency_ms
        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
        total_think += resp.thinking_tokens
        total_tok += resp.total_tokens
        model_used = resp.model or model_used
        raw_outputs.append(resp.content)

        try:
            parsed = extract_json_object(resp.content)
            valid_ids, signals, issues = validate_stage1_output(parsed, candidates_payload, config)
        except Exception as exc:
            valid_ids, signals = [], []
            issues = [ValidationIssue("JSON_PARSE_ERROR", "$", str(exc))]

        if len(valid_ids) > len(best_ids):
            best_ids = valid_ids
        if len(signals) > len(best_signals):
            best_signals = signals

        if not issues:
            ok = True
            best_ids = valid_ids
            best_signals = signals
            break

        if attempt <= max_repair_rounds:
            messages = [
                *base_messages,
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": build_repair_prompt(issues)},
            ]

    final_ids = _finalize_shortlist(best_ids, candidates_payload, config)
    return {
        "shortlist_ids": final_ids,
        "macro_signals": best_signals,
        "ok": ok,
        "attempts": attempts_used,
        "latency_ms": total_latency,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "thinking_tokens": total_think,
        "total_tokens": total_tok,
        "raw_outputs": raw_outputs,
        "model": model_used,
    }


def build_curation_messages(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
    shortlist_ids: list[str] | None = None,
    macro_signals: list[str] | None = None,
) -> list[dict[str, str]]:
    cur_cfg = config.get("curation") or {}
    allowed_tracks = track_names(config)
    allowed_kinds = list(config.get("kinds") or DEFAULT_KINDS)
    banned = cur_cfg.get("banned_cliches") or []
    enrich_max_chars = int(cur_cfg.get("enrich_max_chars", 1600))

    all_candidates = candidates_payload.get("candidates") or []
    if shortlist_ids is not None:
        id_set = set(shortlist_ids)
        candidates = [c for c in all_candidates if str(c.get("id") or "") in id_set]
    else:
        candidates = list(all_candidates)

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
        f" 硬约束（来源档位下限）：items 中必须包含 {'、'.join(tier_floor_parts)}。"
        if tier_floor_parts
        else ""
    )

    track_guide = _format_track_guide(config)
    track_guide_block = f"\n   各主线边界定义（请严格按核心主题独立分类，宁缺毋滥）：\n{track_guide}\n" if track_guide else "\n"
    pref_block = _format_editorial_preferences(config)
    pref_section = f"\n编辑品位偏好：\n{pref_block}\n" if pref_block else ""

    trend_hint = (
        "请结合 Stage 1 的全盘宏观扫描信号与本批深读正文，提炼当日全局性的跨事件趋势判断；"
        if macro_signals
        else "提炼跨事件趋势判断；"
    )

    soft_papers = int(cur_cfg.get("soft_max_papers", 0) or 0)
    soft_per_src = int(cur_cfg.get("soft_max_per_source", 0) or 0)
    s2_balance_parts: list[str] = []
    if soft_papers > 0:
        s2_balance_parts.append(f"论文类（Paper）建议不超过 {soft_papers} 条")
    if soft_per_src > 0:
        s2_balance_parts.append(f"单一来源建议不超过 {soft_per_src} 条")
    s2_balance_rule = (
        f" 软配比建议：{'，'.join(s2_balance_parts)}，优先为高价值开源仓库、工程博客、官方技术报告与社区实测留出名额，避免变成纯论文列表。"
        if s2_balance_parts
        else ""
    )

    system_prompt = (
        "你是 Minho AI Daily 的技术编辑，长期关注 AI Agent & Harness、Agent Eval、RSI、Training & Post-Training、"
        "AI Infra、Diffusion & Multimodal、前沿基础模型与人文思考。\n"
        "严格遵守以下规则，只输出单个合法 JSON 对象，不要输出任何 Markdown 解释：\n"
        f"1. 只能引用下方「入围候选详情」中真实存在的短 ID（例如 E001），绝不编造新 ID，也不要在 JSON 中写 URL。\n"
        f"2. items 精选 {min_items} 到 {max_items} 条高信噪比进展（建议聚焦 20–28 条，绝不超过 {max_items} 条）；优先选有实质技术细节、开源代码、评测数字、一线工程复盘或跨源共振的事件，避开近几日已重复报道的旧闻，保持多信源均衡。{s2_balance_rule}{tier_floor_rule}\n"
        f"3. 每条 item 包含字段：id, kind, tracks, title, summary, note。\n"
        f"   - kind 必须互斥单选，取值仅限：{json.dumps(allowed_kinds, ensure_ascii=False)}\n"
        f"   - tracks 为 1 到 3 个标签的数组（优先 1-2 个最精准的主线），取值仅限：{json.dumps(allowed_tracks, ensure_ascii=False)}"
        f"{track_guide_block}"
        "   - title：去掉震惊体，直说「谁 + 做了什么 + 关键指标」。\n"
        "   - summary：40-100 字客观事实陈述，充分提炼正文摘录里的关键做法与实测数字，绝不编造未出现的数据。\n"
        "   - note：工程或研究视角简评（30-80 字）。top_picks 中的条目必填 >=15 字的 note，其余条目无额外判断可留空字符串。\n"
        f"4. top_picks 必须恰好包含 {top_n} 个头版重点 item ID（按重要度从高到低排序，且都在 items 中）。"
        "入选标准必须同时参考以下 4 条："
        "(a) 有一手可验证产物（论文+代码/权重、正式发布、官方技术报告或带实测数据的工程文章），排除纯二手转述或无数据预告；"
        "(b) 对 Agent Harness、Eval、RSI、后训练、推理系统、扩散蒸馏或基础模型有实质做法或成本增量；"
        "(c) 优先有跨源共振（>=2 源）或高单源热度背书；"
        "(d) 必须是真正的新变化，严禁将任何标有「近几日已报道(禁止选入top_picks)」的条目选入 top_picks。"
        "硬约束：当候选覆盖多个主线时，top_picks 的首主线（tracks[0]）必须至少覆盖 2 个不同主线，不要全挤在同一主线。\n"
        f"5. trends 包含 {min_tr} 到 {max_tr} 条趋势判断（{trend_hint}每条含 title、body（80-180 字，给出明确判断与工程启示）和 evidence_ids（至少 {min_ev} 个存在于 items 中的不同 ID））。\n"
        "6. daily_take 用 2-3 句（70-160 字）概括当日主线。\n"
        f"7. 严禁出现以下公关套话与震惊体词表（整份 JSON 任何字段均不得包含）：{json.dumps(banned, ensure_ascii=False)}。\n"
        f"{pref_section}"
        f"8. 输出前逐项自检：(a) date 为 \"{target_date}\"；(b) items 数量在 {min_items}–{max_items} 且无重复 ID；(c) top_picks 恰好 {top_n} 条、都在 items 中、均有 >=15 字 note、不含近几日已报道、首主线 >=2 种；(d) 每条 trend 的 evidence_ids 全部存在于 items 且 >= {min_ev} 个不同 ID；(e) 全文零禁用词。\n"
        "输出 JSON 顶层结构：{\"date\": \"YYYY-MM-DD\", \"daily_take\": \"...\", \"top_picks\": [...], \"trends\": [...], \"items\": [...]}"
    )

    digest = format_candidates_for_stage2(
        candidates_payload,
        shortlist_ids=shortlist_ids,
        macro_signals=macro_signals,
        max_text_chars=enrich_max_chars,
    )
    user_prompt = f"日期：{target_date}\n\n请基于以下深读候选材料完成策展并输出严格 JSON：\n\n{digest}"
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


def _normalize_curated_mechanically(
    parsed: dict[str, Any],
    validation_payload: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Fix harmless mechanical formatting slips (whitespace, casing, duplicate IDs, slight item overflow)
    without ever fabricating content or hiding hallucinated item IDs / banned clichés.
    """
    cur_cfg = config.get("curation") or {}
    max_items = int(cur_cfg.get("max_items", 35))
    top_n = int(cur_cfg.get("top_picks_count", 4))
    min_ev = int(cur_cfg.get("min_evidence_per_trend", 2))
    allowed_kinds_lc = {str(k).lower(): str(k) for k in (config.get("kinds") or DEFAULT_KINDS)}
    allowed_tracks_lc = {str(t).lower(): str(t) for t in track_names(config)}

    date_val = str(parsed.get("date") or "").strip()
    fallback_date = str(validation_payload.get("date") or "").strip()
    if (len(date_val) != 10 or date_val[4] != "-" or date_val[7] != "-") and len(fallback_date) == 10:
        parsed["date"] = fallback_date

    raw_items = parsed.get("items")
    if isinstance(raw_items, list):
        dedup_items: list[Any] = []
        seen_ids: set[str] = set()
        for item in raw_items:
            if not isinstance(item, dict):
                dedup_items.append(item)
                continue
            cid = str(item.get("id") or "").strip()
            if cid:
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                item["id"] = cid
            kind_raw = str(item.get("kind") or "").strip()
            if kind_raw.lower() in allowed_kinds_lc:
                item["kind"] = allowed_kinds_lc[kind_raw.lower()]
            tracks = item.get("tracks")
            if isinstance(tracks, list):
                norm_tracks: list[str] = []
                seen_t: set[str] = set()
                for t in tracks:
                    ts = str(t or "").strip()
                    if not ts:
                        continue
                    mapped = allowed_tracks_lc.get(ts.lower(), ts)
                    if mapped not in seen_t:
                        seen_t.add(mapped)
                        norm_tracks.append(mapped)
                item["tracks"] = norm_tracks[:3]
            dedup_items.append(item)
        parsed["items"] = dedup_items

    # Normalize top_picks (dedup, cap to top_n if over-selected)
    raw_tp = parsed.get("top_picks")
    tp_set: set[str] = set()
    if isinstance(raw_tp, list):
        norm_tp: list[str] = []
        for tid in raw_tp:
            ts = str(tid or "").strip()
            if ts and ts not in tp_set:
                tp_set.add(ts)
                norm_tp.append(ts)
        if top_n > 0 and len(norm_tp) > top_n:
            norm_tp = norm_tp[:top_n]
            tp_set = set(norm_tp)
        parsed["top_picks"] = norm_tp

    # Collect referenced evidence IDs before trimming overflow items
    ev_protected: set[str] = set()
    raw_trends = parsed.get("trends")
    if isinstance(raw_trends, list):
        item_ids_now = {
            str(it.get("id") or "")
            for it in (parsed.get("items") or [])
            if isinstance(it, dict) and it.get("id")
        }
        for tr in raw_trends:
            if not isinstance(tr, dict) or not isinstance(tr.get("evidence_ids"), list):
                continue
            uniq_ev: list[str] = []
            for eid in tr["evidence_ids"]:
                es = str(eid or "").strip()
                if es and es not in uniq_ev:
                    uniq_ev.append(es)
            valid_ev = [es for es in uniq_ev if es in item_ids_now]
            # Only drop stray non-item IDs when >= min_ev valid item IDs already anchor the trend.
            if len(valid_ev) >= min_ev:
                tr["evidence_ids"] = valid_ev
                ev_protected.update(valid_ev)
            else:
                tr["evidence_ids"] = uniq_ev
                ev_protected.update(valid_ev)

    # Trim slight item overflow (> max_items) from the tail while preserving top_picks & trend evidence
    if isinstance(parsed.get("items"), list) and max_items > 0 and len(parsed["items"]) > max_items:
        items_list = parsed["items"]
        protected = tp_set | ev_protected
        idx = len(items_list) - 1
        while len(items_list) > max_items and idx >= 0:
            it = items_list[idx]
            cid = str(it.get("id") or "") if isinstance(it, dict) else ""
            if cid not in protected:
                items_list.pop(idx)
            idx -= 1

    return parsed


def curate_with_llm(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
    client: ChatClient,
    max_repair_rounds: int | None = None,
    enable_two_stage: bool | None = None,
    enrich_fn: EnrichFn | None = None,
    stage1_client: ChatClient | None = None,
) -> CurationRunResult:
    cur_cfg = config.get("curation") or {}
    retries = int(cur_cfg.get("max_repair_rounds", 2)) if max_repair_rounds is None else max_repair_rounds
    use_two_stage = bool(cur_cfg.get("two_stage", True)) if enable_two_stage is None else enable_two_stage
    trigger_n = int(cur_cfg.get("stage1_min_trigger", 45))

    all_candidates = candidates_payload.get("candidates") or []
    cand_count = len(all_candidates)

    total_latency = 0.0
    total_prompt_tok = 0
    total_comp_tok = 0
    total_think_tok = 0
    total_tok = 0
    raw_outputs: list[str] = []
    model_used = client.model
    stage1_model_used = ""

    stage1_used = False
    stage1_attempts = 0
    shortlist_ids: list[str] | None = None
    macro_signals: list[str] = []
    enriched_count = 0

    if use_two_stage and cand_count > trigger_n:
        stage1_used = True
        s1_client = stage1_client or client
        s1 = run_stage1_screening(candidates_payload, config, s1_client, max_repair_rounds=1)
        stage1_attempts = int(s1.get("attempts") or 1)
        shortlist_ids = s1["shortlist_ids"]
        macro_signals = s1["macro_signals"]
        total_latency += s1["latency_ms"]
        total_prompt_tok += s1["prompt_tokens"]
        total_comp_tok += s1["completion_tokens"]
        total_think_tok += int(s1.get("thinking_tokens") or 0)
        total_tok += s1["total_tokens"]
        raw_outputs.extend(s1["raw_outputs"])
        stage1_model_used = str(s1.get("model") or s1_client.model or "")

    if enrich_fn is not None:
        target_ids = shortlist_ids if shortlist_ids is not None else [str(c.get("id") or "") for c in all_candidates if c.get("id")]
        enrich_stats = enrich_fn(candidates_payload, target_ids) or {}
        enriched_count = int(enrich_stats.get("enriched") or 0)

    if shortlist_ids is not None:
        id_set = set(shortlist_ids)
        validation_payload = {
            **candidates_payload,
            "candidates": [c for c in all_candidates if str(c.get("id") or "") in id_set],
        }
    else:
        validation_payload = candidates_payload

    base_messages = build_curation_messages(
        candidates_payload,
        config,
        shortlist_ids=shortlist_ids,
        macro_signals=macro_signals,
    )
    messages = list(base_messages)

    initial_errors: list[ValidationIssue] = []
    last_errors: list[ValidationIssue] = []
    last_curated: dict[str, Any] | None = None
    first_pass_ok = False

    for attempt in range(1, retries + 2):
        resp = client.chat(messages)
        total_latency += resp.latency_ms
        total_prompt_tok += resp.prompt_tokens
        total_comp_tok += resp.completion_tokens
        total_think_tok += resp.thinking_tokens
        total_tok += resp.total_tokens
        model_used = resp.model or model_used
        raw_outputs.append(resp.content)

        try:
            parsed = extract_json_object(resp.content)
            parsed = _normalize_curated_mechanically(parsed, validation_payload, config)
            errors = validate_curated(parsed, validation_payload, config)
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
                thinking_tokens=total_think_tok,
                total_tokens=total_tok,
                raw_outputs=raw_outputs,
                model=model_used,
                stage1_model=stage1_model_used,
                stage1_used=stage1_used,
                stage1_attempts=stage1_attempts,
                stage1_shortlist_count=len(shortlist_ids) if shortlist_ids is not None else cand_count,
                stage1_macro_signals=macro_signals,
                enriched_count=enriched_count,
            )

        if attempt <= retries:
            # Replace prior failed turn instead of stacking multiple failed JSON dumps into context.
            messages = [
                *base_messages,
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": build_repair_prompt(errors)},
            ]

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
        thinking_tokens=total_think_tok,
        total_tokens=total_tok,
        raw_outputs=raw_outputs,
        model=model_used,
        stage1_model=stage1_model_used,
        stage1_used=stage1_used,
        stage1_attempts=stage1_attempts,
        stage1_shortlist_count=len(shortlist_ids) if shortlist_ids is not None else cand_count,
        stage1_macro_signals=macro_signals,
        enriched_count=enriched_count,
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
