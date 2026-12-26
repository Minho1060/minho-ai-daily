from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daily import enrich  # noqa: E402


class TestEnrich(unittest.TestCase):
    def test_clean_markdown_excerpt_strips_badges_and_codeblocks(self) -> None:
        raw_md = """
# SuperHarness
[![CI](https://img.shields.io/badge/ci-pass-green)](https://example.com/ci)
![diagram](https://example.com/arch.png)

SuperHarness is a deterministic [execution engine](https://example.com) for autonomous coding agents that cuts p99 latency by 42%.

```python
for i in range(1000):
    print("noisy code dump")
```

## Benchmarks
Evaluated on 500 real repositories with 74.2% pass@1.
"""
        out = enrich.clean_markdown_excerpt(raw_md, max_chars=500)
        self.assertIn("SuperHarness is a deterministic execution engine", out)
        self.assertIn("74.2% pass@1", out)
        self.assertNotIn("img.shields.io", out)
        self.assertNotIn("noisy code dump", out)

    def test_extract_html_excerpt_prefers_article_and_drops_boilerplate(self) -> None:
        raw_html = """
        <html>
          <head>
            <meta name="description" content="Official engineering postmortem on distributed KV cache scheduling.">
            <style>.nav { color: red; }</style>
          </head>
          <body>
            <header><nav><a href="/">Home</a><a href="/about">About</a></nav></header>
            <article>
              <p>We redesigned our multi-node KV cache router to cut tail latency by 38% across 64 GPUs.</p>
              <p>By pinning prefix blocks to warm workers and streaming metadata asynchronously, throughput doubled under long-context workloads.</p>
              <script>console.log("tracking_noise")</script>
            </article>
            <footer>Copyright 2026 Example Corp</footer>
          </body>
        </html>
        """
        out = enrich.extract_html_excerpt(raw_html, max_chars=800)
        self.assertIn("Official engineering postmortem", out)
        self.assertIn("cut tail latency by 38%", out)
        self.assertIn("throughput doubled", out)
        self.assertNotIn("tracking_noise", out)
        self.assertNotIn("Copyright 2026", out)

    def test_extract_html_excerpt_ignores_tiny_card_article_and_picks_richest_main(self) -> None:
        raw_html = """
        <html><body>
          <article class="card"><div class="padding-wrapper-making-html-over-200-chars-long-like-a-model-card">
            <a href="/related">Related Model Card • 2B • Updated 9 days ago</a>
          </div></article>
          <main>
            <p>DFlash2 introduces lightweight speculative drafters for LFM3 models running on laptops and phones.</p>
            <p>Across standard coding and chat benchmarks, the drafter delivers up to 4.5x decoding speedup with lossless output quality.</p>
          </main>
        </body></html>
        """
        out = enrich.extract_html_excerpt(raw_html, max_chars=800)
        self.assertIn("DFlash2 introduces lightweight speculative drafters", out)
        self.assertIn("4.5x decoding speedup", out)

    def test_enrich_candidates_selectively_fetches_github_hn_and_skips_rich_or_blocked(self) -> None:
        rich_text = "A" * 500
        payload = {
            "candidates": [
                {
                    "id": "E001",
                    "title": "Already Rich Paper",
                    "summary": "Short summary",
                    "full_text": rich_text,
                    "primary_url": "https://arxiv.org/abs/2612.11111",
                    "tier": "papers",
                    "entity_keys": ["arxiv:2612.11111"],
                },
                {
                    "id": "E002",
                    "title": "acme/fast-harness: Lightweight harness",
                    "summary": "Lightweight harness | Language: Rust",
                    "full_text": "Lightweight harness",
                    "primary_url": "https://github.com/acme/fast-harness",
                    "tier": "opensource",
                    "entity_keys": ["github:acme/fast-harness"],
                },
                {
                    "id": "E003",
                    "title": "Show HN: Local KV Quantizer",
                    "summary": "Hacker News 讨论（320 points，88 条评论）",
                    "full_text": "",
                    "hn_id": "420001",
                    "primary_url": "https://news.ycombinator.com/item?id=420001",
                    "tier": "community",
                    "entity_keys": [],
                },
                {
                    "id": "E004",
                    "title": "WeChat Article",
                    "summary": "简短微信摘要",
                    "full_text": "简短微信摘要",
                    "primary_url": "https://mp.weixin.qq.com/s/abcdef",
                    "tier": "media",
                    "entity_keys": [],
                },
            ]
        }

        fetched_urls: list[str] = []

        def fake_fetch_text(url: str, timeout: float = 6.0, extra_headers=None, max_bytes: int = 512 * 1024) -> str:
            fetched_urls.append(url)
            if "api.github.com/repos/acme/fast-harness/readme" in url:
                return (
                    "# fast-harness\n\n"
                    "A zero-overhead Rust execution harness with deterministic sandbox replay, "
                    "structured tool contracts, and sub-5ms startup overhead verified across 200 tasks."
                )
            raise RuntimeError("unexpected URL")

        def fake_fetch_json(url: str, timeout: float = 6.0, extra_headers=None):
            fetched_urls.append(url)
            if "hn.algolia.com/api/v1/items/420001" in url:
                return {
                    "text": "I built a 4-bit KV cache quantizer in pure C++ with <0.3% perplexity drop on Qwen-32B.",
                    "children": [
                        {"author": "alice", "text": "Benchmarked this on an RTX 4090 and saved 9.2GB VRAM at 64k context!"},
                        {"author": "bob", "text": "Does it support paged attention and speculative decoding out of the box?"},
                    ],
                }
            raise RuntimeError("unexpected JSON URL")

        orig_text = enrich.safe_fetch_text
        orig_json = enrich.safe_fetch_json
        enrich.safe_fetch_text = fake_fetch_text
        enrich.safe_fetch_json = fake_fetch_json
        try:
            stats = enrich.enrich_candidates(payload, target_ids=["E001", "E002", "E003", "E004"], min_chars=400, max_chars=1200)
            self.assertEqual(stats["already_rich"], 1)
            self.assertEqual(stats["attempted"], 3)
            self.assertEqual(stats["enriched"], 2)
            self.assertEqual(stats["unchanged"], 1)

            by_id = {c["id"]: c for c in payload["candidates"]}
            self.assertNotIn("enriched_text", by_id["E001"])
            self.assertIn("sub-5ms startup overhead", by_id["E002"]["enriched_text"])
            self.assertIn("saved 9.2GB VRAM", by_id["E003"]["enriched_text"])
            self.assertNotIn("enriched_text", by_id["E004"])
            # Ensure we never attempted to fetch mp.weixin.qq.com or already-rich arxiv
            self.assertFalse(any("weixin.qq.com" in u or "arxiv.org" in u for u in fetched_urls))
        finally:
            enrich.safe_fetch_text = orig_text
            enrich.safe_fetch_json = orig_json


if __name__ == "__main__":
    unittest.main()
