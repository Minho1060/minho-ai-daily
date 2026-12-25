from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daily.config import load_config  # noqa: E402
from daily.dedup import deduplicate_entries  # noqa: E402
from daily.net import SourceCache, assert_public_host, extract_entity_keys, normalize_url  # noqa: E402
from daily.rank import cluster_and_rank, freshness_score  # noqa: E402
from daily.sources import ADAPTER_REGISTRY, collect_from_sources  # noqa: E402
from daily.sources import wechat_mp  # noqa: E402


class TestNetAndDedup(unittest.TestCase):
    def test_ssrf_guard_blocks_private_and_loopback(self) -> None:
        for bad in (
            "http://127.0.0.1/admin",
            "http://localhost:8080/health",
            "http://192.168.1.10/status",
            "http://10.0.0.1/internal",
            "file:///etc/passwd",
        ):
            with self.assertRaises((PermissionError, ValueError)):
                assert_public_host(bad)

    def test_normalize_url_strips_tracking_params(self) -> None:
        raw = "https://Example.COM/post/123/?utm_source=x&spm=abc&id=42&ref=hn"
        self.assertEqual(normalize_url(raw), "https://example.com/post/123?id=42")

    def test_extract_entity_keys_cross_platform(self) -> None:
        k1 = extract_entity_keys("https://arxiv.org/abs/2612.14001v2")
        k2 = extract_entity_keys("https://huggingface.co/papers/2612.14001")
        k3 = extract_entity_keys("https://www.qbitai.com/news/1.html", "论文编号 arXiv:2612.14001 提出新方法")
        self.assertEqual(k1, ["arxiv:2612.14001"])
        self.assertEqual(k2, ["arxiv:2612.14001"])
        self.assertEqual(k3, ["arxiv:2612.14001"])

        gh = extract_entity_keys("https://github.com/Minho1060/SkillHub.git")
        self.assertEqual(gh, ["github:minho1060/skillhub"])
        self.assertEqual(extract_entity_keys("https://github.com/trending"), [])

    def test_cross_lingual_union_find_merges_by_entity_key(self) -> None:
        entries = [
            {
                "title": "ModularHarness: Self-Evolving Tool Suites for Coding Agents",
                "url": "https://huggingface.co/papers/2612.14001",
                "summary": "Decomposes agent harness into independently evolved modules.",
                "source_id": "hf-papers",
                "source_name": "HF Daily Papers",
                "tier": "papers",
                "heat": 140,
                "heat_unit": "upvotes",
                "rank": 1,
                "entity_keys": ["arxiv:2612.14001"],
            },
            {
                "title": "量子位：模块化智能体框架实现自进化，SWE任务提升6.4%",
                "url": "https://www.qbitai.com/2026/12/modular.html",
                "summary": "最新论文 arXiv:2612.14001 提出基于执行反馈的模块化演化方法。",
                "source_id": "rss-qbitai",
                "source_name": "量子位",
                "tier": "media",
                "heat": None,
                "heat_unit": "",
                "rank": 3,
                "entity_keys": [],
            },
        ]
        clusters = deduplicate_entries(entries)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["resonance_count"], 2)
        self.assertIn("arxiv:2612.14001", clusters[0]["entity_keys"])
        self.assertEqual(clusters[0]["primary_source"], "HF Daily Papers")

    def test_cross_day_dedup_applies_penalty(self) -> None:
        config = load_config()
        now_dt = datetime(2026, 12, 24, 9, 0, 0, tzinfo=timezone.utc)
        iso = now_dt.isoformat()

        with tempfile.TemporaryDirectory() as tmp:
            daily_dir = Path(tmp) / "daily"
            daily_dir.mkdir()
            prev_day = {
                "date": "2026-12-23",
                "items": [
                    {
                        "id": "E001",
                        "primary_url": "https://github.com/org/old-agent",
                        "entity_keys": ["github:org/old-agent"],
                        "sources": [],
                    }
                ],
            }
            (daily_dir / "2026-12-23.json").write_text(json.dumps(prev_day), encoding="utf-8")

            entries = [
                {
                    "title": "org/old-agent: Agent Harness Framework",
                    "url": "https://github.com/org/old-agent",
                    "summary": "Agent harness tool use evaluation framework.",
                    "date": iso,
                    "source_id": "github-hot",
                    "source_name": "GitHub Hot AI",
                    "tier": "opensource",
                    "heat": 500,
                    "heat_unit": "stars",
                    "rank": 1,
                },
                {
                    "title": "org/new-agent: Agent Harness Framework",
                    "url": "https://github.com/org/new-agent",
                    "summary": "Agent harness tool use evaluation framework.",
                    "date": iso,
                    "source_id": "github-hot",
                    "source_name": "GitHub Hot AI",
                    "tier": "opensource",
                    "heat": 500,
                    "heat_unit": "stars",
                    "rank": 2,
                },
            ]
            candidates, stats = cluster_and_rank(
                entries,
                config,
                target_date="2026-12-24",
                data_daily_dir=daily_dir,
                now_ts=now_dt.timestamp(),
            )
            self.assertEqual(len(candidates), 2)
            self.assertEqual(stats["seen_recently_clusters"], 1)
            self.assertEqual(candidates[0]["primary_url"], "https://github.com/org/new-agent")
            self.assertFalse(candidates[0]["seen_recently"])
            self.assertTrue(candidates[1]["seen_recently"])
            self.assertLess(candidates[1]["score"], candidates[0]["score"])

    def test_freshness_half_life_decay(self) -> None:
        now_dt = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
        t0 = now_dt.isoformat()
        t36 = (now_dt - timedelta(hours=36)).isoformat()
        t72 = (now_dt - timedelta(hours=72)).isoformat()
        self.assertAlmostEqual(freshness_score(t0, now_dt.timestamp(), 36.0), 1.0, places=3)
        self.assertAlmostEqual(freshness_score(t36, now_dt.timestamp(), 36.0), 0.5, places=3)
        self.assertAlmostEqual(freshness_score(t72, now_dt.timestamp(), 36.0), 0.25, places=3)

    def test_three_state_source_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "sources_cache.json"
            cache = SourceCache(cache_path)
            cache.put(
                "src-cached",
                [{"title": "Old cached item", "url": "https://example.com/1", "source_id": "src-cached", "source_name": "CachedSrc"}],
                now_ts=time.time() - 7200,
            )
            cache.save()

            def ok_fetcher(cfg, d):
                return ([{"title": "Live item", "url": "https://example.com/2", "source_id": cfg["id"], "source_name": cfg["name"]}], None)

            def fail_fetcher(cfg, d):
                raise RuntimeError("simulated upstream 503")

            ADAPTER_REGISTRY["_test_ok"] = ok_fetcher
            ADAPTER_REGISTRY["_test_fail"] = fail_fetcher
            try:
                cfg = {
                    "sources": [
                        {"id": "src-live", "type": "_test_ok", "name": "LiveSrc", "enabled": True},
                        {"id": "src-cached", "type": "_test_fail", "name": "CachedSrc", "enabled": True},
                        {"id": "src-fail", "type": "_test_fail", "name": "FailSrc", "enabled": True},
                    ]
                }
                entries, telemetry = collect_from_sources(cfg, "2026-12-24", cache_path=cache_path, force_refresh=True)
                by_id = {m["source_id"]: m["status"] for m in telemetry}
                self.assertEqual(by_id["src-live"], "live")
                self.assertEqual(by_id["src-cached"], "cached")
                self.assertEqual(by_id["src-fail"], "failed")
                self.assertEqual(len(entries), 2)
            finally:
                ADAPTER_REGISTRY.pop("_test_ok", None)
                ADAPTER_REGISTRY.pop("_test_fail", None)

    def test_wechat_mp_adapter_json_and_atom_with_default_tracks(self) -> None:
        sample_json = json.dumps(
            {
                "items": [
                    {
                        "title": "深度访谈：AI 时代工程品位与人文思考",
                        "url": "https://mp.weixin.qq.com/s/test123",
                        "summary": "讨论技术演进下的人类判断力与长期积累。",
                        "date_published": "2026-12-24T08:00:00+08:00",
                    }
                ]
            },
            ensure_ascii=False,
        )
        orig_fetch = wechat_mp.safe_fetch_text
        wechat_mp.safe_fetch_text = lambda url, timeout=10.0, extra_headers=None: sample_json
        try:
            cfg = {
                "id": "wechat-mp",
                "type": "wechat_mp",
                "name": "微信公众号",
                "tier": "media",
                "feed_base_url": "https://rss.example.com/feeds",
                "accounts": [
                    {
                        "name": "晚点LatePost",
                        "feed_id": "MP_WXS_001",
                        "format": "json",
                        "default_tracks": ["人文思考"],
                        "enabled": True,
                    }
                ],
            }
            rows, note = wechat_mp.fetch_wechat_mp(cfg, "2026-12-24")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source_name"], "公众号 · 晚点LatePost")
            self.assertEqual(rows[0]["default_tracks"], ["人文思考"])
            self.assertIn("1/1", note or "")

            # Graceful unconfigured state when no accounts are enabled
            empty_rows, empty_note = wechat_mp.fetch_wechat_mp({"id": "wechat-mp", "accounts": []}, "2026-12-24")
            self.assertEqual(empty_rows, [])
            self.assertIn("尚未启用", empty_note or "")
        finally:
            wechat_mp.safe_fetch_text = orig_fetch

    def test_ranking_enforces_min_candidates_by_tier(self) -> None:
        now_iso = "2026-12-26T00:00:00+00:00"
        old_iso = "2026-12-20T00:00:00+00:00"
        raw = []
        for i in range(6):
            raw.append(
                {
                    "title": f"Fresh Agent Paper {i}: Autonomous Harness Optimization",
                    "url": f"https://arxiv.org/abs/2612.9000{i}",
                    "summary": "Agent harness benchmark with code and evaluation numbers.",
                    "date": now_iso,
                    "source_id": "arxiv-multi",
                    "source_name": "arXiv",
                    "tier": "papers",
                    "heat": 50 + i,
                    "heat_unit": "pts",
                    "entity_keys": [f"arxiv:2612.9000{i}"],
                }
            )
        media_titles = [
            "字节 Seedance 视频模型全链路复盘与成本剖析",
            "千问办公发布企业级应用平台与开放生态",
            "起底大模型基准评测生态的商业与权力结构",
        ]
        for i, mtitle in enumerate(media_titles):
            raw.append(
                {
                    "title": mtitle,
                    "url": f"https://mp.weixin.qq.com/s/test_media_{i}",
                    "summary": f"中文深度媒体独立专题分析第 {i + 1} 期。",
                    "date": old_iso,
                    "source_id": "wechat-mp:Z Finance",
                    "source_name": "公众号 · Z Finance",
                    "tier": "media",
                    "heat": None,
                    "heat_unit": "",
                    "entity_keys": [],
                }
            )
        cfg = {
            "tracks": [{"name": "Agent & Harness", "keywords": ["agent", "harness"]}],
            "ranking": {
                "candidate_pool_max": 5,
                "min_candidates_by_tier": {"media": 2},
                "freshness_half_life_hours": 36.0,
            },
        }
        cands, _ = cluster_and_rank(raw, cfg, "2026-12-26", now_ts=datetime(2026, 12, 26, tzinfo=timezone.utc).timestamp())
        self.assertEqual(len(cands), 5)
        media_cands = [c for c in cands if c["tier"] == "media"]
        self.assertGreaterEqual(len(media_cands), 2)


if __name__ == "__main__":
    unittest.main()
