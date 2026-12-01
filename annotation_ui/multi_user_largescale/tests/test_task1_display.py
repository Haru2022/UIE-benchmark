"""Keep mixed-resolution task-one candidates uniform without changing sources."""

import hashlib
from html.parser import HTMLParser
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

import annotation_app as ui


class DisplayMarkup(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.images = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        if tag == "img":
            attributes = dict(attributes)
            attributes["path"] = Path(unquote(attributes["src"].split("/gradio_api/file=", 1)[1]))
            self.images.append(attributes)


class Task1DisplayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="task1-display-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        cache_patch = patch.object(ui, "IMAGE_CACHE", self.cache)
        cache_patch.start()
        self.addCleanup(cache_patch.stop)
        self.sources = {}
        for name, size, color in [
            ("mmle", (1536, 864), (40, 100, 160)),
            ("other", (256, 256), (120, 80, 160)),
            ("raw", (1024, 768), (80, 120, 160)),
        ]:
            path = self.root / f"{name}.png"
            Image.new("RGB", size, color).save(path)
            self.sources[name] = {"path": path, "size": size,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        raw = str(self.sources["raw"]["path"])
        self.choices = {
            "res01": {"img_name": "scene.png", "method": "mmle", "raw_path": raw,
                      "enhanced_path": str(self.sources["mmle"]["path"])},
            "res02": {"img_name": "scene.png", "method": "other", "raw_path": raw,
                      "enhanced_path": str(self.sources["other"]["path"])},
        }

    @staticmethod
    def size(path):
        with Image.open(path) as picture:
            return picture.size

    def test_mixed_candidate_resolutions_render_as_labeled_512_squares(self):
        markup = ui.candidates_html(self.choices, "task1")
        images = DisplayMarkup(markup).images
        self.assertEqual(len(images), 2)
        self.assertEqual([image["alt"] for image in images], ["res01", "res02"])
        black_label_heights = []
        for image in images:
            self.assertEqual(self.size(image["path"]), (512, 512))
            self.assertIn(image["alt"], markup)
            with Image.open(image["path"]) as picture:
                rgb = picture.convert("RGB")
                label_pixels = list(rgb.crop((0, 0, 256, 128)).getdata())
                self.assertTrue(any(red >= 200 and green >= 200 and blue <= 80
                                    for red, green, blue in label_pixels),
                                "res label must remain visibly yellow on its black background")
                height = 0
                while height < rgb.height and rgb.getpixel((0, height)) == (0, 0, 0):
                    height += 1
                self.assertGreater(height, 0)
                black_label_heights.append(height)
        # Drawing after resizing gives both candidates the same readable label size.
        self.assertEqual(black_label_heights[0], black_label_heights[1])

    def test_native_size_cache_is_not_reused_and_source_files_stay_unchanged(self):
        original_caches = [ui.display_copy(pair["enhanced_path"], label)
                           for label, pair in self.choices.items()]
        original_cache_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in original_caches}
        self.assertEqual([self.size(path) for path in original_caches], [(1536, 864), (256, 256)])
        displayed = [image["path"] for image in DisplayMarkup(ui.candidates_html(self.choices, "task1")).images]
        self.assertTrue(set(displayed).isdisjoint(original_caches))
        self.assertTrue(all(self.size(path) == (512, 512) for path in displayed))
        for source in self.sources.values():
            self.assertEqual(hashlib.sha256(source["path"].read_bytes()).hexdigest(), source["sha256"])
            self.assertEqual(self.size(source["path"]), source["size"])
        for path, digest in original_cache_hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_identical_candidate_requests_reuse_cache_without_decoding_or_rewriting(self):
        first = ui.candidates_html(self.choices, "task1")
        paths = [image["path"] for image in DisplayMarkup(first).images]
        timestamps = {path: path.stat().st_mtime_ns for path in paths}
        with patch.object(ui.Image, "open", side_effect=AssertionError("existing cache should be reused")):
            repeated = ui.candidates_html(self.choices, "task1")
        self.assertEqual(repeated, first)
        self.assertEqual({path: path.stat().st_mtime_ns for path in paths}, timestamps)
        self.assertEqual(len(list(self.cache.glob("*.png"))), 2)

    def test_task1_original_keeps_native_size_and_task2_pair_views_stay_512(self):
        state = {"name": "alice", "dataset": "example", "task": "task1",
                 "items": ["scene.png"], "idx": 0, "entries": {},
                 "choices": {"scene.png": self.choices}, "generation": None}
        with patch.object(ui.SERVICE, "task1_complete", return_value=False):
            output = ui.render(state)
        raw_images = DisplayMarkup(output[2]["value"]).images
        self.assertEqual(len(raw_images), 1)
        self.assertEqual(self.size(raw_images[0]["path"]), self.sources["raw"]["size"])
        self.assertTrue(all(self.size(image["path"]) == (512, 512)
                            for image in DisplayMarkup(output[3]).images))
        task2 = DisplayMarkup(ui.candidates_html(self.choices, "task2")).images
        self.assertEqual(len(task2), 4)
        self.assertTrue(all(self.size(image["path"]) == (512, 512) for image in task2))


if __name__ == "__main__":
    unittest.main()
