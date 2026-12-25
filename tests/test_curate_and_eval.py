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
from daily.curate import curate_with_llm, heuristic_curate  # noqa: E402
from daily.eval import ScriptedMockClient, render_eval_markdown, run_eval_suite  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
