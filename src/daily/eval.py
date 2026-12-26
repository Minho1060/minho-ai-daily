from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .curate import ChatClient, LLMResponse, OpenAICompatClient, curate_with_llm, heuristic_curate
from .models import BEIJING_TZ, CurationRunResult


class ScriptedMockClient:
    """Deterministic mock LLM client for offline regression & repair-loop evaluation."""

    def __init__(self, model_name: str, responses: list[str]) -> None:
        self.model = model_name
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        if self._idx < len(self._responses):
            content = self._responses[self._idx]
            self._idx += 1
        else:
            content = self._responses[-1] if self._responses else "{}"
        return LLMResponse(
            content=content,
            latency_ms=12.5,
            prompt_tokens=600,
            completion_tokens=420,
            total_tokens=1020,
            model=self.model,
        )


def _build_mock_profiles(candidates_payload: dict[str, Any], config: dict[str, Any]) -> list[tuple[str, ChatClient]]:
    cur_cfg = config.get("curation") or {}
    cands = candidates_payload.get("candidates") or []
    use_s1 = bool(cur_cfg.get("two_stage", True)) and len(cands) > int(cur_cfg.get("stage1_min_trigger", 45))

    s1_prefix: list[str] = []
    stage2_payload = candidates_payload
    if use_s1:
        short_max = min(int(cur_cfg.get("stage1_shortlist_max", 45)), len(cands))
        short_ids = [str(c["id"]) for c in cands[:short_max] if c.get("id")]
        s1_json = json.dumps(
            {
                "shortlist_ids": short_ids,
                "macro_signals": ["Mock Stage 1 宏观信号：Agent Harness 与底层推理优化并行推进。"],
            },
            ensure_ascii=False,
        )
        s1_prefix = [s1_json]
        id_set = set(short_ids)
        stage2_payload = {**candidates_payload, "candidates": [c for c in cands if c.get("id") in id_set]}

    clean = heuristic_curate(stage2_payload, config)
    clean_json = json.dumps(clean, ensure_ascii=False)

    # Profile 2: First attempt injects a banned cliché + a hallucinated ID (E999); second attempt repairs both.
    flawed = json.loads(clean_json)
    flawed["daily_take"] = "重磅突发！今天有多项颠覆性进展。" + flawed["daily_take"]
    if flawed["items"]:
        flawed["items"][0]["id"] = "E999"
    flawed_json = json.dumps(flawed, ensure_ascii=False)

    # Profile 3: Unrecoverable broken JSON across all rounds.
    broken_json = "{not valid json"

    return [
        ("mock-clean-pass", ScriptedMockClient("mock-clean-pass", [*s1_prefix, clean_json])),
        ("mock-repair-loop", ScriptedMockClient("mock-repair-loop", [*s1_prefix, flawed_json, clean_json])),
        (
            "mock-unrecoverable",
            ScriptedMockClient("mock-unrecoverable", [*s1_prefix, broken_json, broken_json, broken_json]),
        ),
    ]


def _score_case(result: CurationRunResult, candidates_payload: dict[str, Any]) -> dict[str, Any]:
    candidates = candidates_payload.get("candidates") or []
    top_cand_ids = {c["id"] for c in candidates[: min(6, len(candidates))]}

    init_codes = [e.code for e in result.initial_errors]
    final_codes = [e.code for e in result.final_errors]

    selected_ids: set[str] = set()
    if isinstance(result.curated, dict) and isinstance(result.curated.get("items"), list):
        selected_ids = {str(it.get("id") or "") for it in result.curated["items"] if isinstance(it, dict)}

    top_recall = (len(selected_ids & top_cand_ids) / len(top_cand_ids)) if top_cand_ids else 0.0

    json_ok = "JSON_PARSE_ERROR" not in final_codes
    return {
        "model": result.model,
        "attempts": result.attempts,
        "json_valid": json_ok,
        "first_pass_ok": result.first_pass_ok,
        "final_ok": result.final_ok,
        "repaired": (not result.first_pass_ok) and result.final_ok,
        "initial_hallucinated_ids": init_codes.count("HALLUCINATED_ID"),
        "final_hallucinated_ids": final_codes.count("HALLUCINATED_ID"),
        "initial_cliche_violations": init_codes.count("BANNED_CLICHE"),
        "final_cliche_violations": final_codes.count("BANNED_CLICHE"),
        "evidence_ok": json_ok and not any(c in ("INVALID_EVIDENCE_ID", "INSUFFICIENT_EVIDENCE", "MISSING_EVIDENCE") for c in final_codes),
        "top_picks_policy_ok": json_ok and not any(c in ("TOP_PICK_SEEN_RECENTLY", "TOP_PICKS_LOW_DIVERSITY") for c in final_codes),
        "top_candidate_recall": round(top_recall, 3),
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "final_error_codes": final_codes,
    }


def _aggregate_model_scores(model_name: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases) or 1
    needed_repair = [c for c in cases if not c["first_pass_ok"]]
    repaired_count = sum(1 for c in cases if c["repaired"])
    return {
        "model": model_name,
        "cases": len(cases),
        "json_valid_rate": round(sum(1 for c in cases if c["json_valid"]) / n, 3),
        "first_pass_rate": round(sum(1 for c in cases if c["first_pass_ok"]) / n, 3),
        "final_pass_rate": round(sum(1 for c in cases if c["final_ok"]) / n, 3),
        "repair_recovery_rate": round(repaired_count / len(needed_repair), 3) if needed_repair else 1.0,
        "avg_attempts": round(sum(c["attempts"] for c in cases) / n, 2),
        "initial_hallucinated_ids": sum(c["initial_hallucinated_ids"] for c in cases),
        "final_hallucinated_ids": sum(c["final_hallucinated_ids"] for c in cases),
        "initial_cliches": sum(c["initial_cliche_violations"] for c in cases),
        "final_cliches": sum(c["final_cliche_violations"] for c in cases),
        "evidence_ok_rate": round(sum(1 for c in cases if c["evidence_ok"]) / n, 3),
        "avg_top_recall": round(sum(c["top_candidate_recall"] for c in cases) / n, 3),
        "avg_latency_ms": round(sum(c["latency_ms"] for c in cases) / n, 1),
        "total_tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in cases),
    }


def render_eval_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Curation Eval Report ({report['mode']})",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Fixtures: `{len(report['fixtures'])}` ({', '.join(report['fixtures'])})",
        "",
        "| Model | Cases | First-Pass | Final-Pass | Repair Recovery | Avg Attempts | Final Halluc. IDs | Final Clichés | Evidence OK | Top Recall | Avg Latency (ms) | Total Tokens |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["summary"]:
        lines.append(
            f"| `{row['model']}` | {row['cases']} | {row['first_pass_rate']*100:.0f}% | "
            f"{row['final_pass_rate']*100:.0f}% | {row['repair_recovery_rate']*100:.0f}% | "
            f"{row['avg_attempts']:.2f} | {row['final_hallucinated_ids']} | {row['final_cliches']} | "
            f"{row['evidence_ok_rate']*100:.0f}% | {row['avg_top_recall']*100:.0f}% | "
            f"{row['avg_latency_ms']:.1f} | {row['total_tokens']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_eval_suite(
    fixtures_dir: Path,
    config: dict[str, Any],
    mock: bool = True,
    models: list[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    if not fixture_files:
        raise FileNotFoundError(f"No golden candidate fixtures found in {fixtures_dir}")

    fixtures = [(f.name, json.loads(f.read_text(encoding="utf-8"))) for f in fixture_files]
    per_model_cases: dict[str, list[dict[str, Any]]] = {}

    if mock:
        for fname, payload in fixtures:
            for profile_name, client in _build_mock_profiles(payload, config):
                res = curate_with_llm(payload, config, client)
                scored = _score_case(res, payload)
                scored["fixture"] = fname
                per_model_cases.setdefault(profile_name, []).append(scored)
    else:
        target_models = models or [str((config.get("llm") or {}).get("model") or "gemini-3.8-flash")]
        for model_name in target_models:
            client = OpenAICompatClient.from_env(config, model_override=model_name)
            for fname, payload in fixtures:
                res = curate_with_llm(payload, config, client)
                scored = _score_case(res, payload)
                scored["fixture"] = fname
                per_model_cases.setdefault(model_name, []).append(scored)

    summary = [_aggregate_model_scores(m, cases) for m, cases in per_model_cases.items()]
    report = {
        "generated_at": datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "mock" if mock else "live",
        "fixtures": [f for f, _ in fixtures],
        "summary": summary,
        "cases": per_model_cases,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "eval_report.md").write_text(render_eval_markdown(report), encoding="utf-8")

    return report
