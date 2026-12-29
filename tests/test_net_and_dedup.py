from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daily.config import load_config  # noqa: E402
from daily.dedup import deduplicate_entries  # noqa: E402
from daily.net import SourceCache, assert_public_host, extract_entity_keys, normalize_url  # noqa: E402
from daily.rank import cluster_and_rank, freshness_score  # noqa: E402
from daily.sources import ADAPTER_REGISTRY, collect_from_sources  # noqa: E402
from daily.sources import github_hot, rss_feeds, wechat_mp  # noqa: E402


class TestNetAndDedup(unittest.TestCase):
    def test_ssrf_guard_blocks_private_and_loopback(self) -> None:
        for bad in (
            "http://127.0.0.1/admin",
            "https://127.0.0.2/admin",
            "http://localhost:8080/health",
            "http://192.168.1.10/status",
            "http://10.0.0.1/internal",
            "http://198.18.0.1/admin",
            "file:///etc/passwd",
        ):
            with self.assertRaises((PermissionError, ValueError)):
                assert_public_host(bad)

    def test_ssrf_guard_allows_trusted_loopback_and_actions_egress_proxy(self) -> None:
        loopback_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.2", 0))]
        fake_ip_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.42", 0))]

        # Trusted first-party GitHub HTTPS endpoints pass through loopback SNI proxies (e.g. 127.0.0.2:443)
        with mock.patch("daily.net.socket.getaddrinfo", return_value=loopback_info):
            assert_public_host("https://api.github.com/search/repositories?q=agent")
            assert_public_host("https://raw.githubusercontent.com/org/repo/HEAD/README.md")

            # Plain HTTP, non-443 ports, lookalike domains, and untrusted domains must still be blocked
            for blocked in (
                "http://api.github.com/search/repositories",
                "https://api.github.com:8443/search/repositories",
                "https://evilgithub.com/payload",
                "https://github.com.evil.example/payload",
                "https://untrusted.example.com/article",
            ):
                with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": ""}, clear=False):
                    with self.assertRaises(PermissionError):
                        assert_public_host(blocked)

            # On GitHub Actions hosted runners, HCA outbound-proxy (127.0.0.2:443) is allowed for HTTPS domains
            with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=False):
                assert_public_host("https://huggingface.co/api/daily_papers")
                with self.assertRaises(PermissionError):
                    assert_public_host("http://huggingface.co/api/daily_papers")
                with self.assertRaises(PermissionError):
                    assert_public_host("https://127.0.0.2/internal")

        # Fake-IP DNS (198.18.0.0/15) remains allowed for domain names
        with mock.patch("daily.net.socket.getaddrinfo", return_value=fake_ip_info):
            assert_public_host("https://openai.com/news/rss.xml")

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

    def test_wechat_mp_adapter_json_preserves_full_text_without_default_tracks(self) -> None:
        long_body = "讨论技术演进下的人类判断力与长期积累。" * 25
        sample_json = json.dumps(
            {
                "items": [
                    {
                        "title": "深度访谈：AI 时代工程品位与人文思考",
                        "url": "https://mp.weixin.qq.com/s/test123",
                        "summary": "简短导语。",
                        "content_text": long_body,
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
                        "enabled": True,
                    }
                ],
            }
            rows, note = wechat_mp.fetch_wechat_mp(cfg, "2026-12-24")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source_name"], "公众号 · 晚点LatePost")
            self.assertNotIn("default_tracks", rows[0])
            self.assertGreater(len(rows[0]["full_text"]), 300)
            self.assertIn("1/1", note or "")

            # Graceful unconfigured state when no accounts are enabled
            empty_rows, empty_note = wechat_mp.fetch_wechat_mp({"id": "wechat-mp", "accounts": []}, "2026-12-24")
            self.assertEqual(empty_rows, [])
            self.assertIn("尚未启用", empty_note or "")
        finally:
            wechat_mp.safe_fetch_text = orig_fetch

    def test_rss_preserves_full_content_and_strips_scripts(self) -> None:
        long_text = "Detailed engineering architecture analysis of KV cache sharing across transformer layers. " * 12
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
          <channel>
            <item>
              <title>KV Cache Sharing Deep Dive</title>
              <link>https://blog.example.com/kv-cache</link>
              <description>Short intro.</description>
              <content:encoded><![CDATA[<style>.nav{{display:none}}</style><script>alert(1)</script><p>{long_text}</p>]]></content:encoded>
            </item>
          </channel>
        </rss>"""
        rows = rss_feeds.parse_rss_or_atom(xml, "https://blog.example.com/feed.xml", {"id": "rss-test", "name": "TestBlog", "tier": "engineering", "max_items": 5})
        self.assertEqual(len(rows), 1)
        self.assertGreater(len(rows[0]["full_text"]), 500)
        self.assertNotIn("alert(1)", rows[0]["full_text"])
        self.assertNotIn("display:none", rows[0]["full_text"])
        self.assertLessEqual(len(rows[0]["summary"]), 245)

    def test_ranking_neutral_heat_baseline_and_tier_half_life(self) -> None:
        now_dt = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
        old_48h = (now_dt - timedelta(hours=48)).isoformat()
        raw = [
            {
                "title": "Official DeepMind Agent Architecture Report",
                "url": "https://deepmind.google/blog/agent-arch",
                "summary": "Official deep dive into agent harness architecture.",
                "date": old_48h,
                "source_id": "rss-deepmind",
                "source_name": "Google DeepMind",
                "tier": "official",
                "heat": None,
                "heat_unit": "",
            },
            {
                "title": "Community Agent Architecture Post",
                "url": "https://community.example.com/agent-arch",
                "summary": "Community post about agent harness architecture.",
                "date": old_48h,
                "source_id": "rss-other",
                "source_name": "Other",
                "tier": "media",
                "heat": None,
                "heat_unit": "",
            },
        ]
        cfg = load_config()
        cands, _ = cluster_and_rank(raw, cfg, "2026-12-26", now_ts=now_dt.timestamp())
        by_src = {c["primary_source"]: c for c in cands}
        self.assertAlmostEqual(by_src["Google DeepMind"]["score_parts"]["heat"], 0.45, places=3)
        self.assertGreater(
            by_src["Google DeepMind"]["score_parts"]["freshness"],
            by_src["Other"]["score_parts"]["freshness"],
        )

    def test_github_trending_uses_neutral_date_while_recent_api_keeps_real_date(self) -> None:
        sample_html = """
        <article class="Box-row">
          <h2><a href="/acme/agent-harness">acme / agent-harness</a></h2>
          <p class="col-9">Fast agent harness toolkit for coding agents</p>
          <span>250 stars today</span>
        </article>
        """
        sample_api = {
            "items": [
                {
                    "full_name": "acme/new-llm-eval",
                    "html_url": "https://github.com/acme/new-llm-eval",
                    "description": "Evaluation suite for LLM agents",
                    "stargazers_count": 320,
                    "language": "Python",
                    "created_at": "2026-12-25T10:00:00Z",
                }
            ]
        }
        orig_text = github_hot.safe_fetch_text
        orig_json = github_hot.safe_fetch_json
        github_hot.safe_fetch_text = lambda url, timeout=9.0: sample_html
        github_hot.safe_fetch_json = lambda url, timeout=10.0, extra_headers=None: sample_api
        try:
            src_cfg = {"id": "github-hot", "name": "GitHub Hot AI", "tier": "opensource", "max_items": 10}
            rows, _ = github_hot.fetch_github_hot(src_cfg, "2026-12-26")
            by_url = {r["url"]: r for r in rows}
            self.assertIsNone(by_url["https://github.com/acme/agent-harness"]["date"])
            self.assertIsNotNone(by_url["https://github.com/acme/new-llm-eval"]["date"])
        finally:
            github_hot.safe_fetch_text = orig_text
            github_hot.safe_fetch_json = orig_json

    def test_ranking_source_cap_when_truncating(self) -> None:
        now_iso = "2026-12-26T08:00:00+00:00"
        raw = []
        for i in range(6):
            raw.append(
                {
                    "title": f"High-Score GitHub Agent Tool #{i}",
                    "url": f"https://github.com/org/tool-{i}",
                    "summary": "Agent harness tool use workflow.",
                    "date": now_iso,
                    "source_id": "github-hot",
                    "source_name": "GitHub Hot AI",
                    "tier": "opensource",
                    "heat": 1000 - i,
                    "heat_unit": "stars",
                }
            )
        openai_titles = [
            "OpenAI Publishes Reasoning Alignment Evaluation Report",
            "Multimodal Safety Red-Teaming Protocol for Frontier Models",
            "Long-Context Calibration Scaling Across Enterprise Benchmarks",
        ]
        for i, title in enumerate(openai_titles):
            raw.append(
                {
                    "title": title,
                    "url": f"https://openai.com/news/post-{i}",
                    "summary": f"Foundation model safety analysis section {i}.",
                    "date": now_iso,
                    "source_id": "rss-openai",
                    "source_name": "OpenAI News",
                    "tier": "official",
                    "heat": None,
                    "heat_unit": "",
                }
            )
        cfg = {
            "tracks": [{"name": "Agent & Harness", "keywords": ["agent", "harness"]}],
            "ranking": {
                "candidate_pool_max": 5,
                "max_candidates_per_source": 3,
                "freshness_half_life_hours": 36.0,
            },
        }
        cands, _ = cluster_and_rank(raw, cfg, "2026-12-26", now_ts=datetime(2026, 12, 26, 9, tzinfo=timezone.utc).timestamp())
        self.assertEqual(len(cands), 5)
        gh_count = sum(1 for c in cands if c["primary_source"] == "GitHub Hot AI")
        self.assertEqual(gh_count, 3)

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
