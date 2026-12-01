"""Only anonymous, existing display images may be prefetched for the next page."""

import json
import os
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
import annotation_app as ui


class Metadata(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.urls = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if "data-preload-images" in attributes:
            self.urls = json.loads(attributes["data-preload-images"])


class NextImagePreloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="next-images-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "cache"
        cache_patch = patch.object(ui, "IMAGE_CACHE", self.cache)
        cache_patch.start()
        self.addCleanup(cache_patch.stop)
        self.pairs = {}
        for index in range(2):
            raw = self.root / f"scene_{index}_raw.png"
            enhanced = self.root / f"scene_{index}_mmle.png"
            Image.new("RGB", (48, 24), (index, 60, 120)).save(raw)
            Image.new("RGB", (64, 32), (60, index, 120)).save(enhanced)
            self.pairs[f"res{index + 1:02d}"] = {
                "raw_path": str(raw), "enhanced_path": str(enhanced),
                "img_name": raw.name, "method": "mmle",
            }
        self.state = {"idx": 0, "items": ["current", "next"], "task": "task1",
                      "choices": {"current": self.pairs, "next": self.pairs}}

    def test_cold_next_page_is_not_generated_during_current_page_render(self):
        with patch.object(ui.Image, "open", side_effect=AssertionError("must not decode")):
            self.assertEqual(ui.next_images_html(self.state), "")
        self.assertFalse(self.cache.exists())

    def test_task1_only_prefetches_existing_anonymous_raw_and_labeled_candidates(self):
        first = next(iter(self.pairs.values()))
        ui.display_copy(first["raw_path"])
        for label, pair in self.pairs.items():
            ui.display_copy(pair["enhanced_path"], label, size=ui.TASK1_IMAGE_SIDE)
        with patch.object(ui.Image, "open", side_effect=AssertionError("must not decode")):
            markup = ui.next_images_html(self.state)
        self.assertEqual(len(Metadata(markup).urls), 3)
        self.assertNotIn("<img", markup)
        self.assertNotIn("scene_", markup)
        self.assertNotIn("mmle", markup)
        self.assertTrue(all(url.startswith("/gradio_api/file=") for url in Metadata(markup).urls))
        self.state["idx"] = 1
        self.assertEqual(ui.next_images_html(self.state), "")

    def test_task2_prefetches_both_square_halves_and_ignores_missing_source(self):
        self.state["task"] = "task2"
        for pair in self.pairs.values():
            ui.display_copy(pair["raw_path"], size=ui.PAIR_IMAGE_SIDE)
            ui.display_copy(pair["enhanced_path"], size=ui.PAIR_IMAGE_SIDE)
        self.assertEqual(len(Metadata(ui.next_images_html(self.state)).urls), 4)
        Path(self.pairs["res01"]["raw_path"]).unlink()
        with patch.object(ui.Image, "open", side_effect=AssertionError("must not decode")):
            self.assertEqual(len(Metadata(ui.next_images_html(self.state)).urls), 3)


if __name__ == "__main__":
    unittest.main()
