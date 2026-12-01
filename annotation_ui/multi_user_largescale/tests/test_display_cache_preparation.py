"""Cache compatibility and offline preparation with real temporary images."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from annotation_core import AnnotationService, atomic_write_json, read_json
from image_cache import PAIR_IMAGE_SIDE, TASK1_IMAGE_SIDE, cache_path, display_copy
from prepare_display_cache import prepare_cache


class DisplayCachePreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="display-cache-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = "sample"
        self.data_root = self.root / "datasets"
        self.dataset_dir = self.data_root / self.dataset
        for directory, color in (
            (self.dataset_dir / "input", "navy"),
            (self.dataset_dir / "res" / "imgs" / "alpha", "green"),
            (self.dataset_dir / "res" / "imgs" / "beta", "red"),
        ):
            directory.mkdir(parents=True)
            for index in range(10):
                Image.new("RGB", (96, 64), color).save(directory / f"scene_{index:02d}.png")
        self.service = AnnotationService(self.root / "app", self.data_root)
        self.service.initialize()
        self.cache = self.root / "display-cache"

    def prepare_snapshot(self):
        state = self.service.build_state("volunteer", self.dataset)
        for index, item in enumerate(state["items"]):
            state["idx"] = index
            label = next(label for label, choice in state["choices"][item].items()
                         if choice["method"] == "alpha")
            state = self.service.save_selection(state, label)
        atomic_write_json(self.service.task2_config_path,
                          {"default_cycles": 2, "dataset_cycles": {}})
        atomic_write_json(self.service.gate_path, {self.dataset: 1})
        self.service.prepare_task2(self.dataset)
        atomic_write_json(self.service.gate_path, {self.dataset: 0})

    def json_contents(self):
        return {str(path.relative_to(self.service.app_dir)): path.read_bytes()
                for path in self.service.app_dir.rglob("*.json")}

    def test_paths_and_image_variants_keep_existing_ui_cache_format(self):
        source = self.dataset_dir / "input" / "scene_00.png"
        stat = source.stat()
        key = f"{source.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:res03:size=512"
        expected = self.cache / f"image_{hashlib.sha256(key.encode()).hexdigest()[:24]}.png"
        self.assertEqual(cache_path(source, "res03", size=512, cache_dir=self.cache), expected)
        self.assertFalse(self.cache.exists())
        source_bytes = source.read_bytes()
        native = display_copy(source, cache_dir=self.cache)
        tagged = display_copy(source, "res03", size=TASK1_IMAGE_SIDE, cache_dir=self.cache)
        pair = display_copy(source, size=PAIR_IMAGE_SIDE, cache_dir=self.cache)
        self.assertEqual(tagged, expected)
        self.assertEqual(len({native, tagged, pair}), 3)
        with Image.open(native) as picture:
            self.assertEqual(picture.size, (96, 64))
        with Image.open(tagged) as picture:
            self.assertEqual(picture.size, (512, 512))
            self.assertEqual(picture.getpixel((0, 0)), (0, 0, 0))
        with Image.open(pair) as picture:
            self.assertEqual(picture.size, (512, 512))
            self.assertEqual(picture.getpixel((0, 0)), (0, 0, 128))
        self.assertEqual(source.read_bytes(), source_bytes)

    def test_both_tasks_deduplicate_pairs_and_cache_locked_snapshot_without_json_writes(self):
        self.prepare_snapshot()
        original_json = self.json_contents()
        progress = []
        with patch("prepare_display_cache.display_copy", wraps=display_copy) as generated:
            report = prepare_cache(self.service, self.dataset, workers=4,
                                   cache_dir=self.cache, progress=progress.append)
        # Task one: 10 native originals and 20 labeled enhancements. Task two:
        # 60 groups reuse 10 squared originals and both real methods per scene.
        # The B groups must retain beta rather than being replaced by winner alpha.
        self.assertEqual((report["total"], report["generated"], report["existing"],
                          report["failed"]), (60, 60, 0, 0))
        self.assertEqual(len(list(self.cache.glob("image_*.png"))), 60)
        actual_unlabeled_enhancements = {
            Path(call.args[0]) for call in generated.call_args_list
            if call.args[1] is None and call.kwargs["size"] == 512
            and "res/imgs" in str(call.args[0])
        }
        expected_unlabeled_enhancements = {
            (self.dataset_dir / "res" / "imgs" / method / f"scene_{index:02d}.png").resolve()
            for method in ("alpha", "beta") for index in range(10)
        }
        self.assertEqual(actual_unlabeled_enhancements, expected_unlabeled_enhancements)
        for method, color in (("alpha", (0, 128, 0)), ("beta", (255, 0, 0))):
            source = self.dataset_dir / "res" / "imgs" / method / "scene_00.png"
            with Image.open(cache_path(source, size=512, cache_dir=self.cache)) as picture:
                self.assertEqual(picture.getpixel((256, 256)), color)
        self.assertEqual(progress[0]["completed"], 0)
        self.assertEqual(progress[-1]["completed"], 60)
        self.assertEqual(self.json_contents(), original_json)
        self.assertFalse(self.service.task1_complete(self.dataset))

    def test_second_pass_uses_all_existing_files_without_decoding(self):
        self.prepare_snapshot()
        prepare_cache(self.service, self.dataset, cache_dir=self.cache)
        with patch("image_cache.Image.open", side_effect=AssertionError("unexpected decode")):
            report = prepare_cache(self.service, self.dataset, cache_dir=self.cache)
        self.assertEqual((report["total"], report["existing"], report["generated"],
                          report["failed"]), (60, 60, 0, 0))

    def test_missing_task2_is_skipped_only_for_all_and_never_initialized(self):
        before = self.json_contents()
        report = prepare_cache(self.service, self.dataset, cache_dir=self.cache)
        self.assertEqual(report["total"], 30)
        self.assertEqual(report["skipped_tasks"], ["task2"])
        self.assertEqual(self.json_contents(), before)
        with self.assertRaisesRegex(ValueError, "尚未初始化"):
            prepare_cache(self.service, self.dataset, task="task2", cache_dir=self.cache)
        scene_path = self.service.scene_dir / f"{self.dataset}.json"
        self.assertFalse(scene_path.exists())
        self.assertFalse((self.service.task2_map_dir / f"{self.dataset}.json").exists())
        atomic_write_json(scene_path, {})
        with self.assertRaisesRegex(ValueError, "只有一个文件"):
            prepare_cache(self.service, self.dataset, cache_dir=self.cache)
        self.assertEqual(read_json(scene_path), {})

    def test_single_bad_image_continues_with_bounded_parallelism_and_cli_failure(self):
        bad = self.dataset_dir / "res" / "imgs" / "alpha" / "scene_00.png"
        bad.write_bytes(b"invalid png")
        active = 0
        maximum = 0
        lock = threading.Lock()

        def tracked(*args, **kwargs):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            try:
                time.sleep(0.005)
                return display_copy(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        with patch("prepare_display_cache.display_copy", side_effect=tracked):
            report = prepare_cache(self.service, self.dataset, task="task1", workers=4,
                                   cache_dir=self.cache)
        self.assertEqual((report["total"], report["generated"], report["failed"]), (30, 29, 1))
        self.assertEqual(report["failures"][0]["source"], str(bad.resolve()))
        self.assertGreater(maximum, 1)
        self.assertLessEqual(maximum, 4)
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "prepare_display_cache.py"),
                   "--app-dir", str(self.service.app_dir), "--datasets-root", str(self.data_root),
                   "--cache-dir", str(self.cache), "--task", "task1", "--workers", "2",
                   "--dataset", self.dataset, "--dataset", self.dataset]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("已有 29", result.stdout)
        self.assertIn(str(bad), result.stderr)

    def test_invalid_or_missing_shared_maps_are_rejected_without_initialization(self):
        mapping_path = self.service.map_dir / f"{self.dataset}.json"
        mapping = read_json(mapping_path)
        mapping_path.unlink()
        with self.assertRaisesRegex(ValueError, "缺少任务一初始化映射"):
            prepare_cache(self.service, self.dataset, task="task1", cache_dir=self.cache)
        self.assertFalse(mapping_path.exists())
        atomic_write_json(mapping_path, mapping)
        self.prepare_snapshot()
        method_path = self.service.task2_map_dir / f"{self.dataset}.json"
        method_map = read_json(method_path)
        group = next(iter(method_map["mappings"].values()))
        group["res01"]["method"] = "beta"
        atomic_write_json(method_path, method_map)
        before = self.json_contents()
        with self.assertRaisesRegex(ValueError, "匿名映射"):
            prepare_cache(self.service, self.dataset, task="task2", cache_dir=self.cache)
        self.assertFalse(self.cache.exists())
        self.assertEqual(self.json_contents(), before)


if __name__ == "__main__":
    unittest.main()
