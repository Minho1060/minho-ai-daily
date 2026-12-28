from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daily.config import load_config  # noqa: E402
from daily.curate import build_curation_messages, curate_with_llm, heuristic_curate  # noqa: E402
from daily.eval import ScriptedMockClient, render_eval_markdown, run_eval_suite  # noqa: E402
from daily.rank import format_candidates_for_stage1, format_candidates_for_stage2  # noqa: E402
from daily.validate import validate_curated  # noqa: E402


class TestCurateAndEval(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.fixture_path = REPO_ROOT / "evals" / "golden" / "sample_2026_12_24.json"
        self.candidates = json.loads(self.fixture_path.read_text(encoding="utf-8"))

    def test_validator_catches_hallucination_cliche_and_bad_evidence(self) -> None:
        curated = heuristic_curate(self.candidates, self.config)
        self.assertEqual(validate_curated(curated, self.candidates, self.config), [])

        broken = json.loads(json.dumps(curated))
        broken["daily_take"] = "重磅突发！这是颠覆性的大事件。" + broken["daily_take"]
        broken["items"][0]["id"] = "E999"
        broken["items"][1]["kind"] = "NotAKind"
        broken["items"][2]["tracks"] = ["NonExistentTrack"]
        broken["items"][3]["note"] = ""
        broken["trends"][0]["evidence_ids"] = ["E999"]

        issues = validate_curated(broken, self.candidates, self.config)
        codes = {i.code for i in issues}
        self.assertIn("BANNED_CLICHE", codes)
        self.assertIn("HALLUCINATED_ID", codes)
        self.assertIn("INVALID_KIND", codes)
        self.assertIn("INVALID_TRACK", codes)
        self.assertIn("TOP_PICK_MISSING_NOTE", codes)
        self.assertIn("INVALID_EVIDENCE_ID", codes)

    def test_validator_enforces_top_picks_freshness_and_track_diversity(self) -> None:
        curated = heuristic_curate(self.candidates, self.config)
        # Put seen_recently item (E010) into top_picks and collapse all top_picks to one primary track
        broken = json.loads(json.dumps(curated))
        e010_item = next(it for it in broken["items"] if it["id"] == "E010")
        e010_item["note"] = "补充一条超过十二个字的工程点评以专门测试旧闻拦截。"
        broken["top_picks"][-1] = "E010"
        for it in broken["items"]:
            if it["id"] in broken["top_picks"]:
                it["tracks"] = ["Agent & Harness"]

        issues = validate_curated(broken, self.candidates, self.config)
        codes = {i.code for i in issues}
        self.assertIn("TOP_PICK_SEEN_RECENTLY", codes)
        self.assertIn("TOP_PICKS_LOW_DIVERSITY", codes)

    def test_validator_and_heuristic_enforce_min_items_by_tier(self) -> None:
        # Build a 12-candidate payload with 8 papers + 4 media at the tail
        base = json.loads(json.dumps(self.candidates))
        cands = base["candidates"][:8]
        for idx in range(4):
            cid = f"E{9 + idx:03d}"
            cands.append(
                {
                    "id": cid,
                    "title": f"公众号深度解析第 {idx + 1} 篇：Agent 工程实践与商业化",
                    "summary": f"一线工程团队复盘 Agent Harness 落地细节与成本结构，含实测数据样本 #{idx + 1}。",
                    "primary_url": f"https://mp.weixin.qq.com/s/media_sample_{idx + 1}",
                    "primary_source": "公众号 · Z Finance",
                    "tier": "media",
                    "author": "Z Finance",
                    "date": "2026-12-24T08:00:00+00:00",
                    "resonance_count": 1,
                    "sources": [
                        {
                            "source_id": "wechat-mp:Z Finance",
                            "name": "公众号 · Z Finance",
                            "url": f"https://mp.weixin.qq.com/s/media_sample_{idx + 1}",
                            "heat": None,
                            "heat_unit": "",
                            "tier": "media",
                        }
                    ],
                    "entity_keys": [],
                    "seen_recently": False,
                    "suggested_tracks": ["Frontier", "人文思考"],
                    "suggested_kind": "Industry",
                    "score": round(0.40 - 0.01 * idx, 3),
                }
            )
        base["candidates"] = cands
        cfg = json.loads(json.dumps(self.config))
        cfg["curation"]["min_items"] = 6
        cfg["curation"]["max_items"] = 8
        cfg["curation"]["min_trends"] = 2
        cfg["curation"]["min_items_by_tier"] = {"media": 3}

        curated = heuristic_curate(base, cfg)
        self.assertEqual(validate_curated(curated, base, cfg), [])
        cand_tiers = {c["id"]: c["tier"] for c in cands}
        selected_media = [it for it in curated["items"] if cand_tiers[it["id"]] == "media"]
        self.assertGreaterEqual(len(selected_media), 3)

        # Dropping media items below floor must trigger TIER_QUOTA_UNMET
        broken = json.loads(json.dumps(curated))
        broken["items"] = [it for it in broken["items"] if cand_tiers[it["id"]] != "media"]
        broken["top_picks"] = [it["id"] for it in broken["items"][:4]]
        issues = validate_curated(broken, base, cfg)
        self.assertIn("TIER_QUOTA_UNMET", {i.code for i in issues})

    def test_repair_loop_recovers_from_cliche_and_hallucinated_id(self) -> None:
        clean = heuristic_curate(self.candidates, self.config)
        flawed = json.loads(json.dumps(clean))
        flawed["daily_take"] = "刚刚！引爆全网的最新进展。" + flawed["daily_take"]
        flawed["items"][0]["id"] = "E888"

        client = ScriptedMockClient(
            "mock-repair",
            [json.dumps(flawed, ensure_ascii=False), json.dumps(clean, ensure_ascii=False)],
        )
        res = curate_with_llm(self.candidates, self.config, client, max_repair_rounds=2)
        self.assertFalse(res.first_pass_ok)
        self.assertTrue(res.final_ok)
        self.assertEqual(res.attempts, 2)
        init_codes = {e.code for e in res.initial_errors}
        self.assertIn("BANNED_CLICHE", init_codes)
        self.assertIn("HALLUCINATED_ID", init_codes)
        self.assertEqual(res.final_errors, [])

    def test_offline_eval_suite_reports_metrics_and_writes_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "eval_out"
            report = run_eval_suite(
                fixtures_dir=REPO_ROOT / "evals" / "golden",
                config=self.config,
                mock=True,
                out_dir=out_dir,
            )
            by_model = {row["model"]: row for row in report["summary"]}
            self.assertEqual(by_model["mock-clean-pass"]["first_pass_rate"], 1.0)
            self.assertEqual(by_model["mock-clean-pass"]["final_pass_rate"], 1.0)
            self.assertEqual(by_model["mock-repair-loop"]["first_pass_rate"], 0.0)
            self.assertEqual(by_model["mock-repair-loop"]["final_pass_rate"], 1.0)
            self.assertEqual(by_model["mock-repair-loop"]["repair_recovery_rate"], 1.0)
            self.assertEqual(by_model["mock-unrecoverable"]["final_pass_rate"], 0.0)

            self.assertTrue((out_dir / "eval_report.json").exists())
            self.assertTrue((out_dir / "eval_report.md").exists())
            md = render_eval_markdown(report)
            self.assertIn("| `mock-repair-loop` |", md)

    def test_prompts_are_deanchored_and_include_track_guide_and_preferences(self) -> None:
        s1_digest = format_candidates_for_stage1(self.candidates)
        s2_digest = format_candidates_for_stage2(
            self.candidates,
            shortlist_ids=["E001", "E002"],
            macro_signals=["全盘宏观信号：Agent Harness 与 Eval 密集发布（E001、E002）。"],
        )
        # Neither stage should leak rule-guessed tracks/kinds or raw URLs
        self.assertNotIn("主线:", s1_digest)
        self.assertNotIn("主线:", s2_digest)
        self.assertNotIn("https://", s1_digest)
        self.assertNotIn("https://", s2_digest)
        self.assertIn("全盘宏观信号", s2_digest)

        msgs = build_curation_messages(
            self.candidates,
            self.config,
            shortlist_ids=["E001", "E002"],
            macro_signals=["全盘宏观信号：Agent Harness 与 Eval 密集发布。"],
        )
        sys_prompt = msgs[0]["content"]
        self.assertIn("各主线边界定义", sys_prompt)
        self.assertIn("编辑品位偏好", sys_prompt)
        self.assertIn("Frontier", sys_prompt)

    def test_two_stage_curation_shortlists_enriches_and_validates_against_shortlist(self) -> None:
        # Build a 55-item candidate pool (> stage1_min_trigger=45)
        tracks_cycle = [
            ["Agent & Harness"],
            ["AI Infra"],
            ["Training & Post-Training"],
            ["Diffusion & Multimodal"],
            ["Frontier"],
        ]
        large_cands = []
        for idx in range(1, 56):
            cid = f"E{idx:03d}"
            large_cands.append(
                {
                    "id": cid,
                    "title": f"Technical Engineering Milestone #{idx}: Concrete Benchmark Update",
                    "summary": f"Short summary for item #{idx}.",
                    "full_text": "",
                    "primary_url": f"https://example.com/item-{idx}",
                    "primary_source": "Official Blog" if idx % 2 == 0 else "arXiv",
                    "tier": "official" if idx % 2 == 0 else "papers",
                    "author": "Author",
                    "date": "2026-12-26T08:00:00+00:00",
                    "resonance_count": 1,
                    "sources": [
                        {
                            "source_id": "src-a",
                            "name": "Official Blog" if idx % 2 == 0 else "arXiv",
                            "url": f"https://example.com/item-{idx}",
                            "heat": None,
                            "heat_unit": "",
                            "tier": "official" if idx % 2 == 0 else "papers",
                        }
                    ],
                    "entity_keys": [],
                    "seen_recently": False,
                    "suggested_tracks": tracks_cycle[idx % len(tracks_cycle)],
                    "suggested_kind": "Paper",
                    "score": round(0.95 - idx * 0.005, 4),
                }
            )
        payload = {
            "schema_version": "1.0",
            "date": "2026-12-26",
            "update_time": "2026-12-26 09:00:00",
            "stats": {"raw_articles": 60, "unique_clusters": 55, "candidate_count": 55},
            "sources": [],
            "candidates": large_cands,
        }

        shortlist_ids = [f"E{i:03d}" for i in range(1, 37)]
        s1_response = json.dumps(
            {
                "shortlist_ids": shortlist_ids,
                "macro_signals": [
                    "当日全量 55 条事件显示 Agent Harness 与底层推理系统并行演进（E001、E002）。",
                    "多模态与后训练方向持续降低算力门槛（E003、E004）。",
                ],
            },
            ensure_ascii=False,
        )

        enriched_seen_ids: list[str] = []

        def fake_enrich(p: dict, target_ids: list[str]) -> dict[str, int]:
            enriched_seen_ids.extend(target_ids)
            id_set = set(target_ids)
            cnt = 0
            for c in p["candidates"]:
                if c["id"] in id_set:
                    c["enriched_text"] = f"ENRICHED_MARKER_{c['id']}: Deep technical details with benchmarks and code."
                    cnt += 1
            return {"target_count": len(target_ids), "already_rich": 0, "attempted": cnt, "enriched": cnt, "unchanged": 0}

        short_payload = {**payload, "candidates": [c for c in large_cands if c["id"] in set(shortlist_ids)]}
        valid_s2 = heuristic_curate(short_payload, self.config)
        # First Stage 2 attempt cites E055 (outside shortlist!) -> must be rejected by Stage 2 gate and repaired!
        bad_s2 = json.loads(json.dumps(valid_s2))
        bad_s2["items"][0]["id"] = "E055"
        if bad_s2["top_picks"][0] == valid_s2["items"][0]["id"]:
            bad_s2["top_picks"][0] = "E055"

        captured_prompts: list[str] = []

        class RecordingMockClient(ScriptedMockClient):
            def chat(self, messages):
                captured_prompts.append(messages[-1]["content"])
                return super().chat(messages)

        client = RecordingMockClient(
            "mock-two-stage",
            [
                s1_response,
                json.dumps(bad_s2, ensure_ascii=False),
                json.dumps(valid_s2, ensure_ascii=False),
            ],
        )

        res = curate_with_llm(payload, self.config, client, enrich_fn=fake_enrich)
        self.assertTrue(res.stage1_used)
        self.assertEqual(res.stage1_shortlist_count, 36)
        self.assertEqual(res.enriched_count, 36)
        self.assertEqual(enriched_seen_ids, shortlist_ids)
        self.assertFalse(res.first_pass_ok)
        self.assertTrue(res.final_ok)
        self.assertIn("HALLUCINATED_ID", {e.code for e in res.initial_errors})
        # Stage 2 prompt received enriched text and Stage 1 macro signals, and excluded non-shortlisted E055
        stage2_user_prompt = captured_prompts[1]
        self.assertIn("ENRICHED_MARKER_E001", stage2_user_prompt)
        self.assertIn("当日全量 55 条事件显示", stage2_user_prompt)
        self.assertNotIn("ENRICHED_MARKER_E055", stage2_user_prompt)

    def test_stage1_broken_json_falls_back_cleanly_to_preranked_shortlist(self) -> None:
        tracks_cycle = [
            ["Agent & Harness"],
            ["AI Infra"],
            ["Training & Post-Training"],
            ["Diffusion & Multimodal"],
        ]
        large_cands = []
        for idx in range(1, 51):
            large_cands.append(
                {
                    "id": f"E{idx:03d}",
                    "title": f"Agent Engineering Paper #{idx}",
                    "summary": f"Benchmark paper summary #{idx} with concrete results.",
                    "primary_url": f"https://example.com/p/{idx}",
                    "primary_source": "arXiv",
                    "tier": "papers",
                    "author": "Author",
                    "date": "2026-12-26T08:00:00+00:00",
                    "resonance_count": 1,
                    "sources": [{"source_id": "arxiv", "name": "arXiv", "url": f"https://example.com/p/{idx}", "heat": None, "heat_unit": "", "tier": "papers"}],
                    "entity_keys": [],
                    "seen_recently": False,
                    "suggested_tracks": tracks_cycle[idx % len(tracks_cycle)],
                    "suggested_kind": "Paper",
                    "score": round(0.9 - idx * 0.005, 4),
                }
            )
        payload = {"date": "2026-12-26", "candidates": large_cands}
        fallback_subset = {**payload, "candidates": large_cands[:45]}
        valid_s2 = heuristic_curate(fallback_subset, self.config)

        # Stage 1 fails twice (initial + 1 repair), falls back to top 45, then Stage 2 succeeds.
        client = ScriptedMockClient(
            "mock-s1-fallback",
            ["{bad json", "{still bad", json.dumps(valid_s2, ensure_ascii=False)],
        )
        res = curate_with_llm(payload, self.config, client)
        self.assertTrue(res.stage1_used)
        self.assertEqual(res.stage1_shortlist_count, 45)
        self.assertTrue(res.final_ok)

    def test_mechanical_normalization_avoids_unnecessary_retry_and_strips_signal_ids(self) -> None:
        base = heuristic_curate(self.candidates, self.config)
        # Inject purely mechanical slips: wrong date, duplicate item, case mismatch, stray extra trend ID
        sloppy = json.loads(json.dumps(base))
        sloppy["date"] = ""
        sloppy["items"][0]["kind"] = sloppy["items"][0]["kind"].lower()
        sloppy["items"][0]["tracks"] = [sloppy["items"][0]["tracks"][0].lower(), sloppy["items"][0]["tracks"][0]]
        sloppy["items"].append(json.loads(json.dumps(sloppy["items"][0])))  # duplicate ID
        sloppy["trends"][0]["evidence_ids"].append("E999")  # stray ID alongside >=2 valid item IDs

        client = ScriptedMockClient("mock-mech", [json.dumps(sloppy, ensure_ascii=False)])
        res = curate_with_llm(self.candidates, self.config, client, enable_two_stage=False)
        self.assertTrue(res.first_pass_ok)
        self.assertTrue(res.final_ok)
        self.assertEqual(res.attempts, 1)
        self.assertEqual(res.curated["date"], self.candidates["date"])
        self.assertNotIn("E999", res.curated["trends"][0]["evidence_ids"])

    def test_repair_loop_does_not_stack_multiple_failed_turns(self) -> None:
        clean = heuristic_curate(self.candidates, self.config)
        bad1 = json.loads(json.dumps(clean))
        bad1["daily_take"] = "重磅突发！" + bad1["daily_take"]
        bad2 = json.loads(json.dumps(clean))
        bad2["daily_take"] = "引爆全网！" + bad2["daily_take"]

        msg_counts: list[int] = []

        class CountingClient(ScriptedMockClient):
            def chat(self, messages):
                msg_counts.append(len(messages))
                return super().chat(messages)

        client = CountingClient(
            "mock-no-snowball",
            [
                json.dumps(bad1, ensure_ascii=False),
                json.dumps(bad2, ensure_ascii=False),
                json.dumps(clean, ensure_ascii=False),
            ],
        )
        res = curate_with_llm(self.candidates, self.config, client, max_repair_rounds=2, enable_two_stage=False)
        self.assertTrue(res.final_ok)
        self.assertEqual(res.attempts, 3)
        # Attempt 1: 2 msgs [sys, user]; Attempt 2 & 3: always 4 msgs [sys, user, latest_assistant, latest_repair]
        self.assertEqual(msg_counts, [2, 4, 4])

    def test_mixed_stage1_stage2_clients_thinking_tokens_and_soft_balance_prompt(self) -> None:
        from daily.curate import LLMResponse, OpenAICompatClient, build_stage1_messages
        import urllib.error

        # Verify soft balance rules appear in Stage 1 and Stage 2 prompts
        s1_sys = build_stage1_messages(self.candidates, self.config)[0]["content"]
        s2_sys = build_curation_messages(self.candidates, self.config)[0]["content"]
        self.assertIn("9 条", s1_sys)
        self.assertIn("不超过 9 条", s2_sys)
        self.assertIn("单一来源建议不超过 6 条", s2_sys)

        # Verify separate stage1_client is called for Stage 1 and thinking_tokens aggregate cleanly
        tracks_cycle = [["Agent & Harness"], ["AI Infra"], ["Training & Post-Training"], ["Frontier"]]
        large_cands = [
            {
                "id": f"E{idx:03d}",
                "title": f"Concrete Engineering Update #{idx}",
                "summary": f"Measured benchmark detail for item #{idx}.",
                "primary_url": f"https://example.com/{idx}",
                "primary_source": "GitHub Hot AI",
                "tier": "opensource",
                "author": "Author",
                "date": "2026-12-28T08:00:00+00:00",
                "resonance_count": 1,
                "sources": [{"source_id": "github-hot", "name": "GitHub Hot AI", "url": f"https://example.com/{idx}", "heat": 100, "heat_unit": "stars", "tier": "opensource"}],
                "entity_keys": [],
                "seen_recently": False,
                "suggested_tracks": tracks_cycle[idx % len(tracks_cycle)],
                "suggested_kind": "Open Source",
                "score": round(0.9 - idx * 0.004, 4),
            }
            for idx in range(1, 51)
        ]
        payload = {"date": "2026-12-28", "candidates": large_cands}
        shortlist = [f"E{i:03d}" for i in range(1, 37)]
        s1_json = json.dumps({"shortlist_ids": shortlist, "macro_signals": ["全盘信号：开源工具链活跃。"]}, ensure_ascii=False)
        s2_json = json.dumps(
            heuristic_curate({**payload, "candidates": large_cands[:36]}, self.config),
            ensure_ascii=False,
        )

        class StubClient:
            def __init__(self, model: str, text: str, p_tok: int, c_tok: int, th_tok: int) -> None:
                self.model = model
                self.text = text
                self.calls = 0
                self.p_tok, self.c_tok, self.th_tok = p_tok, c_tok, th_tok

            def chat(self, messages):
                self.calls += 1
                return LLMResponse(
                    content=self.text,
                    latency_ms=10.0,
                    prompt_tokens=self.p_tok,
                    completion_tokens=self.c_tok,
                    total_tokens=self.p_tok + self.c_tok + self.th_tok,
                    model=self.model,
                    thinking_tokens=self.th_tok,
                )

        s1_client = StubClient("gemini-3.5-flash-lite", s1_json, 12000, 400, 200)
        s2_client = StubClient("gemini-3.8-flash", s2_json, 22000, 5000, 900)
        res = curate_with_llm(payload, self.config, s2_client, stage1_client=s1_client)
        self.assertTrue(res.final_ok)
        self.assertEqual(s1_client.calls, 1)
        self.assertEqual(s2_client.calls, 1)
        self.assertEqual(res.stage1_model, "gemini-3.5-flash-lite")
        self.assertEqual(res.model, "gemini-3.8-flash")
        self.assertEqual(res.thinking_tokens, 1100)
        self.assertEqual(res.total_tokens, 40500)

        # Verify OpenAICompatClient drops unsupported reasoning_effort cleanly on HTTP 400
        seen_payloads: list[dict] = []

        class FakeCompatClient(OpenAICompatClient):
            def _post(self, req_payload: dict) -> dict:
                seen_payloads.append(dict(req_payload))
                if "reasoning_effort" in req_payload:
                    raise urllib.error.HTTPError("https://example.com", 400, "Bad Request", {}, None)
                return {
                    "model": self.model,
                    "choices": [{"message": {"content": "{}"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 150},
                }

        fake = FakeCompatClient("k", "https://example.com/v1", "test-model", reasoning_effort="low")
        resp = fake.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(len(seen_payloads), 2)
        self.assertEqual(seen_payloads[0].get("reasoning_effort"), "low")
        self.assertNotIn("reasoning_effort", seen_payloads[1])
        self.assertEqual(resp.thinking_tokens, 30)


if __name__ == "__main__":
    unittest.main()
