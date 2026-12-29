from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .build import build_static_site, ingest_day
from .config import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config
from .curate import OpenAICompatClient, curate_with_llm, heuristic_curate
from .enrich import enrich_candidates
from .eval import render_eval_markdown, run_eval_suite
from .models import BEIJING_TZ
from .net import post_webhook_alert
from .rank import cluster_and_rank, format_candidates_for_agent
from .sources import collect_from_sources
from .validate import validate_curated, validate_site


def _make_enrich_fn(config: dict[str, Any], no_enrich: bool = False):
    cur_cfg = config.get("curation") or {}
    if no_enrich or not cur_cfg.get("enrich_enabled", True):
        return None
    min_chars = int(cur_cfg.get("enrich_min_chars", 400))
    max_chars = int(cur_cfg.get("enrich_max_chars", 1600))

    def _enrich(payload: dict[str, Any], target_ids: list[str]) -> dict[str, int]:
        return enrich_candidates(
            payload,
            target_ids=target_ids,
            min_chars=min_chars,
            max_chars=max_chars,
        )

    return _enrich


def _today_cst() -> str:
    return datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")


def cmd_sources(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    print(f"{'ID':<20} {'ENABLED':<9} {'TYPE':<18} {'TIER':<12} NAME")
    print("-" * 78)
    for src in config.get("sources") or []:
        enabled = "yes" if src.get("enabled", True) else "no"
        print(
            f"{str(src.get('id', '')):<20} {enabled:<9} {str(src.get('type', '')):<18} "
            f"{str(src.get('tier', '')):<12} {src.get('name', '')}"
        )
    return 0


def _collect_payload(
    config: dict[str, Any],
    target_date: str,
    data_dir: Path,
    use_cache: bool,
    force_refresh: bool,
    only_sources: list[str] | None,
) -> dict[str, Any]:
    cache_path = data_dir / "cache" / "sources_cache.json"
    raw_entries, telemetry = collect_from_sources(
        config=config,
        target_date=target_date,
        cache_path=cache_path,
        use_cache=use_cache,
        force_refresh=force_refresh,
        only_source_ids=only_sources,
    )
    candidates, stats = cluster_and_rank(
        raw_entries=raw_entries,
        config=config,
        target_date=target_date,
        data_daily_dir=data_dir / "daily",
    )
    stats.update(
        {
            "live_sources": sum(1 for m in telemetry if m["status"] == "live"),
            "degraded_sources": sum(1 for m in telemetry if m["status"] == "degraded"),
            "cached_sources": sum(1 for m in telemetry if m["status"] == "cached"),
            "failed_sources": sum(1 for m in telemetry if m["status"] == "failed"),
            "total_sources": len(telemetry),
        }
    )
    return {
        "schema_version": "1.0",
        "date": target_date,
        "update_time": datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "stats": stats,
        "sources": telemetry,
        "candidates": candidates,
    }


def report_source_health(
    telemetry: list[dict[str, Any]],
    target_date: str,
    *,
    send_webhook: bool = False,
) -> None:
    """Emit GitHub Actions warnings/summary and optional webhook alert for degraded or failed sources."""
    abnormal = [m for m in telemetry if m.get("status") != "live"]
    if not abnormal:
        return

    if os.environ.get("GITHUB_ACTIONS") == "true":
        for m in abnormal:
            st = str(m.get("status") or "unknown")
            sname = str(m.get("source_name") or m.get("source_id") or "unknown")
            note = str(m.get("note") or st).replace("\r", " ").replace("\n", " ")
            print(f"::warning title=Source {st}: {sname}::{note}", flush=True)

        summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if summary_file:
            lines = [
                f"### Source Health Warnings ({target_date})",
                "",
                "| Source | Status | Articles | Detail |",
                "| :--- | :--- | ---: | :--- |",
            ]
            for m in abnormal:
                sname = str(m.get("source_name") or m.get("source_id") or "").replace("|", "/")
                st = str(m.get("status") or "")
                cnt = int(m.get("article_count") or 0)
                note = str(m.get("note") or "").replace("|", "/").replace("\n", " ")
                lines.append(f"| {sname} | `{st}` | {cnt} | {note} |")
            try:
                with Path(summary_file).open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n\n")
            except OSError:
                pass

    webhook_url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    alert_targets = [m for m in abnormal if m.get("status") in ("degraded", "failed")]
    if send_webhook and webhook_url and alert_targets:
        msg_lines = [f"[Minho AI Daily] {target_date} 信源异常告警 ({len(alert_targets)} 项):"]
        for m in alert_targets:
            sname = str(m.get("source_name") or m.get("source_id") or "")
            msg_lines.append(f"- [{m.get('status')}] {sname}: {m.get('note') or '无详情'}")
        try:
            post_webhook_alert(webhook_url, "\n".join(msg_lines))
            print(f"[alert] sent source health alert via webhook ({len(alert_targets)} item(s))", file=sys.stderr)
        except Exception as exc:
            print(f"[alert] webhook notification failed: {exc}", file=sys.stderr)


def cmd_collect(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    data_dir = Path(args.data_dir)
    only_ids = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None

    payload = _collect_payload(
        config=config,
        target_date=args.date,
        data_dir=data_dir,
        use_cache=not args.no_cache,
        force_refresh=args.force,
        only_sources=only_ids,
    )

    out_path = Path(args.out) if args.out else (REPO_ROOT / "out" / f"{args.date}_candidates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    st = payload["stats"]
    print(
        f"[collect] {args.date}: live={st['live_sources']} degraded={st['degraded_sources']} "
        f"cached={st['cached_sources']} failed={st['failed_sources']} / total={st['total_sources']} | "
        f"raw={st['raw_articles']} -> clusters={st['unique_clusters']} "
        f"(dropped_pub={st.get('dropped_published_clusters', 0)}, resonance={st['multi_source_clusters']}) "
        f"-> candidates={st['candidate_count']}",
        file=sys.stderr,
    )
    for m in payload["sources"]:
        if m["status"] != "live":
            print(f"  - [{m['status']}] {m['source_id']} ({m['source_name']}): {m['note']}", file=sys.stderr)
    report_source_health(payload["sources"], args.date, send_webhook=False)
    print(f"[collect] wrote {out_path}", file=sys.stderr)

    if args.dump_for_agent:
        print(format_candidates_for_agent(payload))
    return 0


def cmd_curate(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    cand_payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    out_path = Path(args.out) if args.out else (REPO_ROOT / "out" / f"{cand_payload.get('date', _today_cst())}_curated.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.fallback_heuristic:
        curated = heuristic_curate(cand_payload, config)
        issues = validate_curated(curated, cand_payload, config)
        if issues:
            for e in issues:
                print(f"[error] [{e.code}] {e.path}: {e.message}", file=sys.stderr)
            return 1
        out_path.write_text(json.dumps(curated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[curate] heuristic mode wrote {out_path} ({len(curated['items'])} items)", file=sys.stderr)
        return 0

    client = OpenAICompatClient.from_env(config, model_override=args.model or None)
    stage1_client = OpenAICompatClient.stage1_from_env(config, model_override=getattr(args, "stage1_model", "") or None)
    enrich_fn = _make_enrich_fn(config, no_enrich=bool(getattr(args, "no_enrich", False)))
    enable_two_stage = False if getattr(args, "single_stage", False) else None
    result = curate_with_llm(
        cand_payload,
        config,
        client,
        enable_two_stage=enable_two_stage,
        enrich_fn=enrich_fn,
        stage1_client=stage1_client,
    )
    if not result.final_ok or result.curated is None:
        print(f"[curate] failed after {result.attempts} attempt(s) on {result.model}:", file=sys.stderr)
        for e in result.final_errors:
            print(f"  - [{e.code}] {e.path}: {e.message}", file=sys.stderr)
        return 1

    out_path.write_text(json.dumps(result.curated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage_info = (
        f"two-stage(s1={result.stage1_model or result.model}, s1_attempts={result.stage1_attempts}, "
        f"shortlist={result.stage1_shortlist_count}, enriched={result.enriched_count})"
        if result.stage1_used
        else f"single-stage(enriched={result.enriched_count})"
    )
    print(
        f"[curate] {result.model} {stage_info} succeeded in {result.attempts} Stage-2 attempt(s), "
        f"{result.latency_ms:.0f} ms, tokens={result.total_tokens} "
        f"(prompt={result.prompt_tokens}, completion={result.completion_tokens}, thinking={result.thinking_tokens}) -> {out_path}",
        file=sys.stderr,
    )
    if result.initial_errors:
        err_summary = ", ".join(f"{e.code}({e.path})" for e in result.initial_errors[:10])
        print(f"[curate] stage2 repaired initial_errors: {err_summary}", file=sys.stderr)
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    data_dir = Path(args.data_dir)
    site_dir = Path(args.site_dir)

    if args.candidates and args.curated:
        cand = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
        cur = json.loads(Path(args.curated).read_text(encoding="utf-8"))
        saved = ingest_day(
            candidates_payload=cand,
            curated_payload=cur,
            data_daily_dir=data_dir / "daily",
            config=config,
            curation_mode=args.curation_mode,
        )
        print(f"[build] ingested {saved}", file=sys.stderr)

    manifest = build_static_site(data_dir=data_dir, site_dir=site_dir, config=config)
    print(
        f"[build] compiled {manifest['total_days']} day(s), {manifest['total_items']} total items -> {site_dir}",
        file=sys.stderr,
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    errors = validate_site(Path(args.site_dir), Path(args.data_dir))
    if errors:
        for err in errors:
            print(f"[validate] FAIL: {err}", file=sys.stderr)
        return 1
    print("[validate] OK: site artifacts, monthly search shards, and Atom RSS verified.", file=sys.stderr)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    fixtures_dir = Path(args.fixtures_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "out" / "eval")
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None

    report = run_eval_suite(
        fixtures_dir=fixtures_dir,
        config=config,
        mock=args.mock,
        models=models,
        out_dir=out_dir,
    )
    print(render_eval_markdown(report))
    print(f"[eval] reports saved to {out_dir}", file=sys.stderr)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    data_dir = Path(args.data_dir)
    site_dir = Path(args.site_dir)
    out_dir = REPO_ROOT / "out" / args.date
    out_dir.mkdir(parents=True, exist_ok=True)
    only_ids = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None

    cand_payload = _collect_payload(
        config=config,
        target_date=args.date,
        data_dir=data_dir,
        use_cache=not args.no_cache,
        force_refresh=args.force,
        only_sources=only_ids,
    )
    for m in cand_payload["sources"]:
        if m["status"] != "live":
            print(f"  - [{m['status']}] {m['source_id']} ({m['source_name']}): {m['note']}", file=sys.stderr)
    report_source_health(cand_payload["sources"], args.date, send_webhook=True)
    cand_path = out_dir / "candidates.json"
    cand_path.write_text(json.dumps(cand_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if not cand_payload.get("candidates"):
        print("[run] 0 candidates collected; skipping curation and leaving archive unchanged.", file=sys.stderr)
        return 0

    if args.fallback_heuristic:
        curated = heuristic_curate(cand_payload, config)
        mode = "heuristic"
    else:
        client = OpenAICompatClient.from_env(config, model_override=args.model or None)
        stage1_client = OpenAICompatClient.stage1_from_env(config, model_override=getattr(args, "stage1_model", "") or None)
        enrich_fn = _make_enrich_fn(config, no_enrich=bool(getattr(args, "no_enrich", False)))
        enable_two_stage = False if getattr(args, "single_stage", False) else None
        res = curate_with_llm(
            cand_payload,
            config,
            client,
            enable_two_stage=enable_two_stage,
            enrich_fn=enrich_fn,
            stage1_client=stage1_client,
        )
        if not res.final_ok or res.curated is None:
            for e in res.final_errors:
                print(f"[run] curation error [{e.code}] {e.path}: {e.message}", file=sys.stderr)
            return 1
        curated = res.curated
        mode = f"llm:{res.model}"
        cand_payload.setdefault("stats", {}).update(
            {
                "stage1_used": res.stage1_used,
                "stage1_model": res.stage1_model,
                "stage1_shortlist_count": res.stage1_shortlist_count,
                "enriched_count": res.enriched_count,
                "llm_prompt_tokens": res.prompt_tokens,
                "llm_completion_tokens": res.completion_tokens,
                "llm_thinking_tokens": res.thinking_tokens,
                "llm_total_tokens": res.total_tokens,
            }
        )
        cand_path.write_text(json.dumps(cand_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"[run] curated via {res.model} (two_stage={res.stage1_used}, s1_model={res.stage1_model or res.model}, "
            f"s1_attempts={res.stage1_attempts}, shortlist={res.stage1_shortlist_count}, enriched={res.enriched_count}, "
            f"s2_attempts={res.attempts}, latency={res.latency_ms:.0f}ms, tokens={res.total_tokens} "
            f"[prompt={res.prompt_tokens}, completion={res.completion_tokens}, thinking={res.thinking_tokens}])",
            file=sys.stderr,
        )
        if res.initial_errors:
            err_summary = ", ".join(f"{e.code}({e.path})" for e in res.initial_errors[:10])
            print(f"[run] stage2 repaired initial_errors: {err_summary}", file=sys.stderr)
        cand_tier_by_id = {str(c.get("id") or ""): str(c.get("tier") or "") for c in (cand_payload.get("candidates") or [])}
        tier_dist: dict[str, int] = {}
        track_dist: dict[str, int] = {}
        for it in curated.get("items") or []:
            t = cand_tier_by_id.get(str(it.get("id") or ""), "unknown")
            tier_dist[t] = tier_dist.get(t, 0) + 1
            for trk in it.get("tracks") or []:
                track_dist[str(trk)] = track_dist.get(str(trk), 0) + 1
        print(
            f"[run] selected={len(curated.get('items') or [])} | tiers={tier_dist} | tracks={track_dist}",
            file=sys.stderr,
        )
        for tr in curated.get("trends") or []:
            print(f"  [trend] {tr.get('title', '')} (ev={tr.get('evidence_ids', [])})", file=sys.stderr)

    cur_path = out_dir / "curated.json"
    cur_path.write_text(json.dumps(curated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    saved = ingest_day(cand_payload, curated, data_dir / "daily", config, curation_mode=mode)
    manifest = build_static_site(data_dir=data_dir, site_dir=site_dir, config=config)
    errors = validate_site(site_dir, data_dir)
    if errors:
        for err in errors:
            print(f"[run] validate FAIL: {err}", file=sys.stderr)
        return 1
    print(f"[run] published {saved} ({manifest['total_days']} days total, mode={mode})", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="daily", description="Minho AI Daily CLI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to site.config.json")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"), help="Path to SSOT data directory")
    parser.add_argument("--site-dir", default=str(REPO_ROOT / "site"), help="Path to static site directory")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("sources", help="List configured sources and their enabled state")

    p_col = sub.add_parser("collect", help="Collect, deduplicate, and rank candidates")
    p_col.add_argument("--date", default=_today_cst(), help="Target date YYYY-MM-DD (Asia/Shanghai)")
    p_col.add_argument("--sources", default="", help="Optional comma-separated source IDs override")
    p_col.add_argument("--out", default="", help="Output candidates JSON path")
    p_col.add_argument("--force", action="store_true", help="Bypass fresh local cache")
    p_col.add_argument("--no-cache", action="store_true", help="Disable cache read/write")
    p_col.add_argument("--dump-for-agent", action="store_true", help="Print URL-free candidate digest to stdout")

    p_cur = sub.add_parser("curate", help="Curate candidates via OpenAI-compatible LLM or heuristic")
    p_cur.add_argument("--candidates", required=True, help="Input candidates.json path")
    p_cur.add_argument("--out", default="", help="Output curated.json path")
    p_cur.add_argument("--model", default="", help="Optional Stage-2 LLM model ID override")
    p_cur.add_argument("--stage1-model", default="", help="Optional Stage-1 screening LLM model ID override")
    p_cur.add_argument("--fallback-heuristic", action="store_true", help="Use offline heuristic curator")
    p_cur.add_argument("--no-enrich", action="store_true", help="Skip on-demand full-text enrichment")
    p_cur.add_argument("--single-stage", action="store_true", help="Bypass Stage 1 screening and curate directly")

    p_bld = sub.add_parser("build", help="Optionally ingest curated day and compile static site + RSS")
    p_bld.add_argument("--candidates", default="", help="Optional candidates.json to ingest")
    p_bld.add_argument("--curated", default="", help="Optional curated.json to ingest")
    p_bld.add_argument("--curation-mode", default="agent", help="Mode tag stored in daily JSON")

    sub.add_parser("validate", help="Validate built static site, monthly search shards, and Atom RSS")

    p_eval = sub.add_parser("eval", help="Run curation evaluation harness on golden fixtures")
    p_eval.add_argument("--mock", action="store_true", help="Run offline deterministic mock evaluation suite")
    p_eval.add_argument("--models", default="", help="Comma-separated model IDs for live comparison")
    p_eval.add_argument("--fixtures-dir", default=str(REPO_ROOT / "evals" / "golden"), help="Golden fixtures directory")
    p_eval.add_argument("--out-dir", default="", help="Output directory for eval reports")

    p_run = sub.add_parser("run", help="Run full collect -> curate -> build -> validate pipeline")
    p_run.add_argument("--date", default=_today_cst(), help="Target date YYYY-MM-DD (Asia/Shanghai)")
    p_run.add_argument("--sources", default="", help="Optional comma-separated source IDs override")
    p_run.add_argument("--model", default="", help="Optional Stage-2 LLM model ID override")
    p_run.add_argument("--stage1-model", default="", help="Optional Stage-1 screening LLM model ID override")
    p_run.add_argument("--force", action="store_true", help="Bypass fresh local cache")
    p_run.add_argument("--no-cache", action="store_true", help="Disable cache read/write")
    p_run.add_argument("--fallback-heuristic", action="store_true", help="Use offline heuristic curator")
    p_run.add_argument("--no-enrich", action="store_true", help="Skip on-demand full-text enrichment")
    p_run.add_argument("--single-stage", action="store_true", help="Bypass Stage 1 screening and curate directly")

    return parser


def _load_local_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main(argv: list[str] | None = None) -> int:
    _load_local_dotenv(REPO_ROOT / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "sources": cmd_sources,
        "collect": cmd_collect,
        "curate": cmd_curate,
        "build": cmd_build,
        "validate": cmd_validate,
        "eval": cmd_eval,
        "run": cmd_run,
    }
    return handlers[args.command](args)
