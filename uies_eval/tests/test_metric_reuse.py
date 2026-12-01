"""End-to-end metric archive/cache tests using synthetic images and fake scores."""

from contextlib import ExitStack, redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT_ROOT / "uies_eval" / "scripts"))
import unified_test as benchmark


class MetricReuseTests(unittest.TestCase):
    METRICS = ("uiqm", "uciqe")
    METHODS = ("method_a", "method_b")

    def setUp(self):
        runtime_tmp = PROJECT_ROOT / "runtime" / "tmp"
        runtime_tmp.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="metric_reuse_test_", dir=runtime_tmp)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.datasets = self.root / "datasets"
        self.dataset = self.datasets / "synthetic"
        self.inputs = self.dataset / "input"
        self.metrics_dir = self.dataset / "res" / "metrics"
        self.templates = self.root / "generated_templates"
        self.inputs.mkdir(parents=True)
        self.templates.mkdir()
        self.original_sizes = {"a.png": (13, 9), "b.png": (11, 7)}
        Image.new("RGB", (13, 9), (20, 60, 100)).save(self.inputs / "a.jpg")
        Image.new("RGB", (11, 7), (90, 40, 10)).save(self.inputs / "b.bmp")
        for index, method in enumerate(self.METHODS, 1):
            enhanced = self.dataset / "res" / "imgs" / method
            enhanced.mkdir(parents=True)
            for filename, size in self.original_sizes.items():
                Image.new("RGB", size, (30 * index, 80, 120)).save(enhanced / filename)
                # Repeated fake inference preserves timestamps so the fresh flag,
                # rather than an incidental source change, must invalidate scores.
                template = self.templates / method / filename
                template.parent.mkdir(exist_ok=True)
                shutil.copy2(enhanced / filename, template)
        self.original_bytes = {path.name: path.read_bytes() for path in self.inputs.iterdir()}
        self.jobs = []
        self.staged_images = []
        registry = benchmark.load_metric_registry()
        self.registry = {name: registry[name] for name in self.METRICS}
        models = {
            method: {
                "runner": "current", "env": "bench_ui",
                "script": benchmark.__file__, "workdir": str(self.root),
                "mode": "infer", "allow_empty_output": False,
            }
            for method in self.METHODS
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        stack.enter_context(patch.object(benchmark, "UE_DATASETS", str(self.datasets)))
        stack.enter_context(patch.object(benchmark, "UE_METHODS", str(self.root / "methods")))
        work = self.root / "work"
        work.mkdir()
        stack.enter_context(patch.object(benchmark, "TMP_ROOT", str(work)))
        stack.enter_context(patch.object(benchmark, "discover_models", return_value=(models, [])))
        stack.enter_context(patch.object(benchmark, "load_metric_registry", return_value=self.registry))
        self.scorer = stack.enter_context(patch.object(
            benchmark, "run_metrics", side_effect=self.fake_metrics))
        self.inference = stack.enter_context(patch.object(
            benchmark, "run_model", side_effect=self.fake_inference))

    def fake_metrics(self, metric_names, registry, preds, gt_dir, metric_size,
                     gpu, metrics_dir, log):
        outputs = {}
        raw_dir = Path(metrics_dir) / "fake_raw"
        raw_dir.mkdir(exist_ok=True)
        for metric in metric_names:
            self.jobs.append((metric, frozenset(preds)))
            generation = len(self.jobs)
            path = raw_dir / (metric + ".csv")
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["model", "image", "value"])
                for model_index, (model, directory) in enumerate(sorted(preds.items())):
                    for image_index, image_path in enumerate(benchmark.collect_images(directory)):
                        with Image.open(image_path) as image:
                            self.staged_images.append((model, Path(image_path).name,
                                                       image.format, image.size))
                        writer.writerow([model, Path(image_path).name,
                                         generation * 100 + model_index * 10 + image_index])
            outputs[metric] = str(path)
        return outputs

    def fake_inference(self, name, cfg, in_dir, out_dir, gpu, input_size, log):
        for path in (self.templates / name).iterdir():
            shutil.copy2(path, Path(out_dir) / path.name)
        return True

    def run_analysis(self, methods=None, flags=(), use_existing=True):
        methods = self.METHODS if methods is None else methods
        argv = ["unified_test.py", "--dataset", "synthetic", "--methods", ",".join(methods),
                "--metrics", ",".join(self.METRICS), "--gpu", "0"]
        if use_existing:
            argv.append("--use_existing")
        argv.extend(flags)
        before = len(self.jobs)
        self.scorer.reset_mock()
        self.inference.reset_mock()
        self.last_log = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(self.last_log):
            benchmark.main()
        return self.jobs[before:]

    @staticmethod
    def pairs(jobs):
        return {(metric, model) for metric, models in jobs for model in models}

    def expected_pairs(self, models):
        return {(metric, model) for metric in self.METRICS for model in models}

    def matrix(self, metric):
        with (self.metrics_dir / (metric + ".csv")).open(newline="") as handle:
            return {row["image"]: row for row in csv.DictReader(handle)}

    def column(self, metric, model):
        return {name: row[model] for name, row in self.matrix(metric).items()}

    def manifest(self):
        return json.loads((self.metrics_dir / "metric_cache.json").read_text())

    def replace_cell(self, metric, model, value):
        path = self.metrics_dir / (metric + ".csv")
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        rows[1][rows[0].index(model)] = value
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)

    def change_image(self, path):
        Image.new("RGB", (17, 15), (120, 130, 140)).save(path)
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    def test_defaults_archive_original_column_and_summary_row(self):
        jobs = self.run_analysis()
        models = (*self.METHODS, "original")
        self.assertEqual(self.pairs(jobs), self.expected_pairs(models))
        for metric in self.METRICS:
            self.assertEqual(set(self.matrix(metric)["MEAN"]), {"image", *models})
        with (self.metrics_dir / "summary.csv").open(newline="") as handle:
            summary = list(csv.DictReader(handle))
        self.assertEqual({row["model"] for row in summary}, set(models))
        original_staged = [row for row in self.staged_images if row[0] == "original"]
        self.assertTrue(original_staged)
        self.assertTrue(all(row[2:] == ("PNG", (256, 256)) for row in original_staged))
        self.assertEqual({path.name: path.read_bytes() for path in self.inputs.iterdir()},
                         self.original_bytes)
        self.inference.assert_not_called()

    def test_second_run_reuses_every_pair_without_scorer(self):
        self.run_analysis()
        before = {metric: self.matrix(metric) for metric in self.METRICS}
        self.assertEqual(self.run_analysis(), [])
        self.scorer.assert_not_called()
        self.assertEqual({metric: self.matrix(metric) for metric in self.METRICS}, before)

    def test_adding_original_only_scores_missing_original(self):
        self.run_analysis(flags=["--no_evaluate_original"])
        before = self.column("uiqm", "method_a")
        jobs = self.run_analysis()
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["original"]))
        self.assertEqual(self.column("uiqm", "method_a"), before)

    def test_missing_nan_or_infinite_cell_only_invalidates_its_pair(self):
        self.run_analysis()
        for invalid in ("", "NaN", "Inf", "-Inf"):
            with self.subTest(invalid=invalid):
                other = self.column("uciqe", "method_a")
                original = self.column("uiqm", "original")
                self.replace_cell("uiqm", "method_a", invalid)
                jobs = self.run_analysis()
                self.assertEqual(self.pairs(jobs), {("uiqm", "method_a")})
                self.assertEqual(self.column("uciqe", "method_a"), other)
                self.assertEqual(self.column("uiqm", "original"), original)
                self.assertTrue(all(benchmark.finite_value(value)
                                    for value in self.column("uiqm", "method_a").values()))

    def test_original_only_and_zero_size_preserve_input_dimensions(self):
        jobs = self.run_analysis(methods=[], flags=["--pred_size", "0"])
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["original"]))
        self.inference.assert_not_called()
        for model, name, image_format, size in self.staged_images:
            self.assertEqual(model, "original")
            self.assertEqual(image_format, "PNG")
            self.assertEqual(size, self.original_sizes[name])
        self.assertFalse((self.dataset / "res" / "imgs" / "original").exists())

    def test_disabling_original_preserves_historical_unselected_columns(self):
        self.run_analysis()
        before = {metric: {model: self.column(metric, model)
                           for model in ("original", "method_b")} for metric in self.METRICS}
        jobs = self.run_analysis(methods=["method_a"],
                                 flags=["--no_evaluate_original", "--no_reuse_metrics"])
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["method_a"]))
        for metric in self.METRICS:
            for model in ("original", "method_b"):
                self.assertEqual(self.column(metric, model), before[metric][model])

    def test_disabling_reuse_recomputes_all_selected_pairs(self):
        self.run_analysis()
        before = self.column("uiqm", "original")
        jobs = self.run_analysis(flags=["--no_reuse_metrics"])
        self.assertEqual(self.pairs(jobs), self.expected_pairs((*self.METHODS, "original")))
        self.assertNotEqual(self.column("uiqm", "original"), before)

    def test_jpeg_bmp_inputs_and_png_results_align_by_stem(self):
        self.run_analysis()
        for metric in self.METRICS:
            matrix = self.matrix(metric)
            self.assertEqual(set(matrix), {"a.png", "b.png", "MEAN"})
            for filename in ("a.png", "b.png"):
                self.assertTrue(all(benchmark.finite_value(matrix[filename][model])
                                    for model in (*self.METHODS, "original")))

    def test_fresh_inference_does_not_reuse_even_identical_source_stamp(self):
        self.run_analysis(methods=["method_a"], use_existing=False)
        signature = self.manifest()["entries"]["uiqm"]["method_a"]["signature"]
        jobs = self.run_analysis(methods=["method_a"], use_existing=False)
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["method_a"]))
        self.inference.assert_called_once()
        self.assertEqual(self.manifest()["entries"]["uiqm"]["method_a"]["signature"],
                         signature)

    def test_size_and_source_metadata_changes_invalidate_relevant_pairs(self):
        all_models = (*self.METHODS, "original")
        self.run_analysis()
        jobs = self.run_analysis(flags=["--metric_size", "128"])
        self.assertEqual(self.pairs(jobs), self.expected_pairs(all_models))
        flags = ["--metric_size", "128", "--pred_size", "0"]
        jobs = self.run_analysis(flags=flags)
        self.assertEqual(self.pairs(jobs), self.expected_pairs(all_models))
        self.change_image(self.dataset / "res" / "imgs" / "method_a" / "a.png")
        jobs = self.run_analysis(flags=flags)
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["method_a"]))
        self.change_image(self.inputs / "a.jpg")
        jobs = self.run_analysis(flags=flags)
        self.assertEqual(self.pairs(jobs), self.expected_pairs(all_models))
        signature = self.manifest()["entries"]["uiqm"]["original"]["signature"]
        self.assertEqual(signature["metric_size"], 128)
        self.assertEqual(signature["staged_size"], 0)

    def test_complete_legacy_csv_is_reused_with_unverified_source_notice(self):
        self.run_analysis()
        before = {metric: self.matrix(metric) for metric in self.METRICS}
        (self.metrics_dir / "metric_cache.json").unlink()
        self.assertEqual(self.run_analysis(), [])
        self.scorer.assert_not_called()
        self.assertIn("来源未验证", self.last_log.getvalue())
        self.assertEqual(self.run_analysis(), [])
        self.scorer.assert_not_called()
        self.assertEqual({metric: self.matrix(metric) for metric in self.METRICS}, before)

    def test_rewriting_shared_legacy_csv_does_not_refresh_untouched_method(self):
        self.run_analysis(flags=["--no_evaluate_original"])
        (self.metrics_dir / "metric_cache.json").unlink()
        csv_times = {metric: (self.metrics_dir / (metric + ".csv")).stat().st_mtime_ns
                     for metric in self.METRICS}
        source = self.dataset / "res" / "imgs" / "method_b" / "a.png"
        # Put B just after the old matrices, but before the following real writes.
        # No sleeping is necessary to demonstrate the shared-file timestamp trap.
        source_time = max(csv_times.values()) + 1
        os.utime(source, ns=(source.stat().st_atime_ns, source_time))
        jobs = self.run_analysis(methods=["method_a"], flags=["--no_evaluate_original"])
        self.assertEqual(jobs, [])
        manifest = self.manifest()
        for metric in self.METRICS:
            self.assertEqual(manifest["legacy_csv_times"][metric], csv_times[metric])
            self.assertNotIn("method_b", manifest["entries"][metric])
            self.assertGreater((self.metrics_dir / (metric + ".csv")).stat().st_mtime_ns,
                               source_time)
        jobs = self.run_analysis(methods=["method_b"], flags=["--no_evaluate_original"])
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["method_b"]))

    def test_malformed_nested_manifest_recomputes_instead_of_crashing(self):
        self.run_analysis()
        (self.metrics_dir / "metric_cache.json").write_text(json.dumps({
            "version": 1, "entries": {"uiqm": []},
        }))
        jobs = self.run_analysis()
        self.assertEqual(self.pairs(jobs), self.expected_pairs((*self.METHODS, "original")))
        self.assertIn("元数据不可读", self.last_log.getvalue())
        self.assertIsInstance(self.manifest()["entries"]["uiqm"], dict)

    def test_failed_partial_or_nonfinite_scores_remove_only_stale_pair_values(self):
        self.run_analysis()
        untouched = {model: self.column("uiqm", model)
                     for model in ("original", "method_b")}
        other_metric = self.matrix("uciqe")
        for failure in ("failed", "partial", "nonfinite"):
            with self.subTest(failure=failure):
                old_scores = self.column("uiqm", "method_a")
                self.replace_cell("uiqm", "method_a", "")

                def incomplete_scores(*args, **kwargs):
                    output = self.fake_metrics(*args, **kwargs)
                    if failure == "failed":
                        return {}
                    path = Path(output["uiqm"])
                    with path.open(newline="") as handle:
                        rows = list(csv.reader(handle))
                    if failure == "partial":
                        rows = rows[:-1]
                    else:
                        rows[-1][-1] = "NaN"
                    with path.open("w", newline="") as handle:
                        csv.writer(handle).writerows(rows)
                    return output

                self.scorer.side_effect = incomplete_scores
                try:
                    jobs = self.run_analysis(methods=["method_a"],
                                             flags=["--no_evaluate_original"])
                finally:
                    self.scorer.side_effect = self.fake_metrics
                self.assertEqual(self.pairs(jobs), {("uiqm", "method_a")})
                self.assertIsNone(
                    self.manifest()["entries"]["uiqm"]["method_a"]["signature"])
                matrix = self.matrix("uiqm")
                self.assertEqual(matrix["b.png"].get("method_a", ""), "")
                for name in ("a.png", "b.png"):
                    if matrix[name].get("method_a", ""):
                        self.assertNotEqual(matrix[name]["method_a"], old_scores[name])
                for model in ("original", "method_b"):
                    self.assertEqual(self.column("uiqm", model), untouched[model])
                self.assertEqual(self.matrix("uciqe"), other_metric)
                jobs = self.run_analysis(methods=["method_a"],
                                         flags=["--no_evaluate_original"])
                self.assertEqual(self.pairs(jobs), {("uiqm", "method_a")})
                self.assertTrue(all(benchmark.finite_value(value)
                                    for value in self.column("uiqm", "method_a").values()))

    def test_external_import_is_fresh_even_when_signature_is_unchanged(self):
        flags = ["--external_results", "method_a:" + str(self.templates / "method_a")]
        self.run_analysis(methods=["method_a"], flags=flags)
        signature = self.manifest()["entries"]["uiqm"]["method_a"]["signature"]
        jobs = self.run_analysis(methods=["method_a"], flags=flags)
        self.assertEqual(self.pairs(jobs), self.expected_pairs(["method_a"]))
        self.inference.assert_not_called()
        self.assertEqual(self.manifest()["entries"]["uiqm"]["method_a"]["signature"],
                         signature)


if __name__ == "__main__":
    unittest.main()
