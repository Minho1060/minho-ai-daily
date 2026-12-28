from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from daily.build import build_static_site, ingest_day  # noqa: E402
from daily.config import load_config  # noqa: E402
from daily.curate import heuristic_curate  # noqa: E402
from daily.validate import validate_site  # noqa: E402


class TestBuildAndValidate(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()
        self.fixture_path = REPO_ROOT / "evals" / "golden" / "sample_2026_12_24.json"
        self.candidates = json.loads(self.fixture_path.read_text(encoding="utf-8"))

    def test_anti_hallucination_hydration_and_full_static_build(self) -> None:
        curated = heuristic_curate(self.candidates, self.config)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            site_dir = Path(tmp) / "site"
            site_dir.mkdir(parents=True)
            # Minimal static frontend stubs for site validation check
            (site_dir / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
            (site_dir / "style.css").write_text("body{}", encoding="utf-8")
            (site_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

            saved = ingest_day(
                candidates_payload=self.candidates,
                curated_payload=curated,
                data_daily_dir=data_dir / "daily",
                config=self.config,
                curation_mode="heuristic",
            )
            self.assertTrue(saved.exists())

            daily = json.loads(saved.read_text(encoding="utf-8"))
            e001 = next(it for it in daily["items"] if it["id"] == "E001")
            # Hydrated strictly from candidates.json
            self.assertEqual(e001["primary_url"], "https://huggingface.co/papers/2612.14001")
            self.assertEqual(e001["published_at"], "2026-12-23T18:00:00+00:00")
            self.assertEqual(e001["resonance_count"], 3)
            self.assertEqual(e001["heat_badge"], "142 upvotes")
            self.assertEqual(daily["stats"]["live_sources"], 4)
            self.assertEqual(daily["stats"]["cached_sources"], 1)
            self.assertEqual(daily["stats"]["failed_sources"], 1)

            manifest = build_static_site(data_dir=data_dir, site_dir=site_dir, config=self.config)
            self.assertEqual(manifest["total_days"], 1)
            self.assertEqual(manifest["latest_date"], "2026-12-24")

            # Monthly search shard check
            shard_idx = json.loads((site_dir / "data" / "search" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(len(shard_idx["shards"]), 1)
            self.assertEqual(shard_idx["shards"][0]["month"], "2026-12")
            shard_path = site_dir / "data" / "search" / "2026-12.json"
            self.assertTrue(shard_path.exists())
            shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
            self.assertEqual(len(shard_data["items"]), len(daily["items"]))

            # Atom XML check
            atom_root = ET.parse(site_dir / "feed" / "atom.xml").getroot()
            self.assertTrue(atom_root.tag.endswith("feed"))

            # Full post-build validation passes cleanly
            self.assertEqual(validate_site(site_dir, data_dir), [])

    def test_ingest_rejects_hallucinated_id(self) -> None:
        curated = heuristic_curate(self.candidates, self.config)
        curated["items"][0]["id"] = "E999"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                ingest_day(self.candidates, curated, Path(tmp) / "daily", self.config)


if __name__ == "__main__":
    unittest.main()
