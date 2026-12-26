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

    system_prompt = (
        "你是 Minho AI Daily 的主策划编辑，正在执行两阶段策展的第一阶段（全量标题扫描与初筛）。\n"
        "严格遵守以下规则，只输出单个合法 JSON 对象，不要输出任何 Markdown 解释：\n"
        f"1. 从下方全量去重事件索引中，挑选 {short_min} 到 {short_max} 个最值得进入第二阶段深读精编的候选短 ID（shortlist_ids），绝不编造不存在的 ID，也不要重复 ID。\n"
        "2. 兼顾信源多样性与主题均衡：不要让单一来源（如 arXiv 或 GitHub）独占全部名额，主动发掘官方实验室博客、深度工程博客、一线研究者讨论、优质中文技术与人文思考，以及真正有实质技术增量的论文与开源仓库。\n"
        "3. 避开标记为「近几日已报道」的旧闻（除非有重大新进展），优先保留跨源共振或高信噪比一手进展。\n"
        "4. macro_signals：基于今日**全部**事件（不仅是入围条目），给出 3 到 5 条简明全盘趋势观察（每条 35-95 字，可在句尾括注 2-3 个代表性 ID），帮助第二阶段把握当日全局主线。\n"
        f"{pref_section}"
        "输出 JSON 顶层结构：{\"shortlist_ids\": [\"E001\", ...], \"macro_signals\": [\"...\", ...]}"
    )

    digest = format_candidates_for_stage1(candidates_payload)
    user_prompt = f"日期：{target_date}\n\n请通览今日全量去重事件索引，完成第一阶段初筛并输出严格 JSON：\n\n{digest}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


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
    short_min = min(int(cur_cfg.get("stage1_shortlist_min", 35)), len(cand_ids))
    short_max = min(max(int(cur_cfg.get("stage1_shortlist_max", 45)), short_min), len(cand_ids))

    raw_ids = parsed.get("shortlist_ids")
    valid_ids: list[str] = []
    seen: set[str] = set()
    if not isinstance(raw_ids, list):
        issues.append(ValidationIssue("MISSING_SHORTLIST", "$.shortlist_ids", "shortlist_ids must be an array."))
    else:
        for idx, item in enumerate(raw_ids):
            cid = str(item or "").strip()
            if not cid:
                continue
            if cid not in cand_ids:
                issues.append(
                    ValidationIssue(
                        "HALLUCINATED_ID",
                        f"$.shortlist_ids[{idx}]",
                        f"ID '{cid}' does not exist in candidate pool.",
                    )
                )
                continue
            if cid not in seen:
                seen.add(cid)
                valid_ids.append(cid)

    if len(valid_ids) < short_min:
        issues.append(
            ValidationIssue(
                "SHORTLIST_TOO_SMALL",
                "$.shortlist_ids",
                f"Expected at least {short_min} valid unique IDs, got {len(valid_ids)}.",
            )
        )
    if len(valid_ids) > short_max:
        valid_ids = valid_ids[:short_max]

    raw_signals = parsed.get("macro_signals")
    signals: list[str] = []
    if isinstance(raw_signals, list):
        signals = [str(s).strip() for s in raw_signals if str(s or "").strip()]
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
    messages = build_stage1_messages(candidates_payload, config)
    total_latency = 0.0
    total_prompt = 0
    total_comp = 0
    total_tok = 0
    raw_outputs: list[str] = []
    model_used = client.model
    best_ids: list[str] = []
    best_signals: list[str] = []
    ok = False

    for attempt in range(1, max_repair_rounds + 2):
        resp = client.chat(messages)
        total_latency += resp.latency_ms
        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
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
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": build_repair_prompt(issues)})

    final_ids = _finalize_shortlist(best_ids, candidates_payload, config)
    return {
        "shortlist_ids": final_ids,
        "macro_signals": best_signals,
        "ok": ok,
        "latency_ms": total_latency,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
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

    system_prompt = (
        "你是 Minho AI Daily 的技术编辑，长期关注 AI Agent & Harness、Agent Eval、RSI、Training & Post-Training、"
        "AI Infra、Diffusion & Multimodal、前沿基础模型与人文思考。\n"
        "严格遵守以下规则，只输出单个合法 JSON 对象，不要输出任何 Markdown 解释：\n"
        f"1. 只能引用下方候选详情中真实存在的短 ID（例如 E001），绝不编造新 ID，也不要在 JSON 中写 URL。\n"
        f"2. items 精选 {min_items} 到 {max_items} 条高信噪比进展；优先选有实质技术细节、开源代码、评测数字、一线工程复盘或跨源共振的事件，避开近几日已重复报道的旧闻，保持多信源均衡。{tier_floor_rule}\n"
        f"3. 每条 item 包含字段：id, kind, tracks, title, summary, note。\n"
        f"   - kind 必须互斥单选，取值仅限：{json.dumps(allowed_kinds, ensure_ascii=False)}\n"
        f"   - tracks 为 1 到 3 个标签的数组（优先 1-2 个最精准的主线），取值仅限：{json.dumps(allowed_tracks, ensure_ascii=False)}"
        f"{track_guide_block}"
        "   - title：去掉震惊体，直说「谁 + 做了什么 + 关键指标」。\n"
        "   - summary：40-100 字客观事实陈述，充分提炼正文摘录里的关键做法与实测数字，绝不编造未出现的数据。\n"
        "   - note：工程或研究视角简评（30-80 字）。top_picks 中的条目必填 note，其余条目无额外判断可留空字符串。\n"
        f"4. top_picks 必须恰好包含 {top_n} 个头版重点 item ID（按重要度从高到低排序，且都在 items 中）。"
        "入选标准必须同时参考以下 4 条："
        "(a) 有一手可验证产物（论文+代码/权重、正式发布、官方技术报告或带实测数据的工程文章），排除纯二手转述或无数据预告；"
        "(b) 对 Agent Harness、Eval、RSI、后训练、推理系统、扩散蒸馏或基础模型有实质做法或成本增量；"
        "(c) 优先有跨源共振（>=2 源）或高单源热度背书；"
        "(d) 必须是真正的新变化，禁止将标记为「近几日已报道」的条目选入 top_picks。"
        "硬约束：当候选覆盖多个主线时，top_picks 至少覆盖 2 个不同主线，不要全挤在同一主线。\n"
        f"5. trends 包含 {min_tr} 到 {max_tr} 条趋势判断（{trend_hint}每条含 title、body（80-180 字，给出明确判断与工程启示）和 evidence_ids（至少 {min_ev} 个存在于 items 中的不同 ID））。\n"
        "6. daily_take 用 2-3 句（70-160 字）概括当日主线。\n"
        f"7. 禁用公关套话与震惊体词表：{json.dumps(banned, ensure_ascii=False)}。\n"
        f"{pref_section}"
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


def curate_with_llm(
    candidates_payload: dict[str, Any],
    config: dict[str, Any],
    client: ChatClient,
    max_repair_rounds: int | None = None,
    enable_two_stage: bool | None = None,
    enrich_fn: EnrichFn | None = None,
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
    total_tok = 0
    raw_outputs: list[str] = []
    model_used = client.model

    stage1_used = False
    shortlist_ids: list[str] | None = None
    macro_signals: list[str] = []
    enriched_count = 0

    if use_two_stage and cand_count > trigger_n:
        stage1_used = True
        s1 = run_stage1_screening(candidates_payload, config, client, max_repair_rounds=1)
        shortlist_ids = s1["shortlist_ids"]
        macro_signals = s1["macro_signals"]
        total_latency += s1["latency_ms"]
        total_prompt_tok += s1["prompt_tokens"]
        total_comp_tok += s1["completion_tokens"]
        total_tok += s1["total_tokens"]
        raw_outputs.extend(s1["raw_outputs"])
        model_used = s1["model"] or model_used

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

    messages = build_curation_messages(
        candidates_payload,
        config,
        shortlist_ids=shortlist_ids,
        macro_signals=macro_signals,
    )

    initial_errors: list[ValidationIssue] = []
    last_errors: list[ValidationIssue] = []
    last_curated: dict[str, Any] | None = None
    first_pass_ok = False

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
                total_tokens=total_tok,
                raw_outputs=raw_outputs,
                model=model_used,
                stage1_used=stage1_used,
                stage1_shortlist_count=len(shortlist_ids) if shortlist_ids is not None else cand_count,
                stage1_macro_signals=macro_signals,
                enriched_count=enriched_count,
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
        stage1_used=stage1_used,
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
