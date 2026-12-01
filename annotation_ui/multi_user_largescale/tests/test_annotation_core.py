"""Behavior checks using temporary datasets and results only."""

import base64
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from annotation_core import AnnotationService, atomic_write_json, read_json


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
)


class AnnotationCoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="largescale-core-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.datasets = self.root / "datasets"
        self.dataset = "example"
        self.methods = ["alpha", "beta", "gamma"]
        self.make_dataset(self.dataset, 12)
        self.service = AnnotationService(self.root / "application", self.datasets)
        self.service.initialize()

    def make_dataset(self, dataset, count):
        for directory in [self.datasets / dataset / "input", *(
            self.datasets / dataset / "res" / "imgs" / method
            for method in self.methods
        )]:
            directory.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                (directory / f"scene_{index:02d}.png").write_bytes(PNG)

    def gate(self, value, dataset=None, service=None):
        service = service or self.service
        gates = read_json(service.gate_path)
        gates[dataset or self.dataset] = value
        atomic_write_json(service.gate_path, gates)

    def write_task1(self, username, method, *, count=None, dataset=None,
                    service=None):
        service = service or self.service
        dataset = dataset or self.dataset
        mappings = read_json(service.map_dir / f"{dataset}.json")
        images = list(mappings)
        if count is not None:
            images = images[:count]
        data = {
            "schema_version": 1,
            "label_volunteer_name": username,
            "dataset": dataset,
            "task": "task1",
            "generation": None,
            "label_info": [
                {"img_name": image, "method_mapping": mappings[image],
                 "best": method(image) if callable(method) else method}
                for image in images
            ],
        }
        path = service.results_dir / dataset / "task1" / f"{username}_eval.json"
        atomic_write_json(path, data)
        return path

    def prepare(self):
        self.write_task1("alice", "alpha")
        self.gate(1)
        return self.service.prepare_task2(self.dataset)

    @staticmethod
    def label_for(state, method):
        item = state["items"][state["idx"]]
        return next(label for label, choice in state["choices"][item].items()
                    if choice["method"] == method)

    def assert_no_task2_files(self, dataset=None):
        dataset = dataset or self.dataset
        self.assertFalse((self.service.scene_dir / f"{dataset}.json").exists())
        self.assertFalse((self.service.task2_map_dir / f"{dataset}.json").exists())

    def test_initialization_keeps_shared_task1_order_and_defaults_gate_to_zero(self):
        path = self.service.map_dir / f"{self.dataset}.json"
        original = path.read_bytes()
        self.assertFalse(self.service.task1_complete(self.dataset))
        alice = self.service.build_state("alice", self.dataset)
        bob = self.service.build_state("bob", self.dataset)
        self.assertEqual(alice["choices"], bob["choices"])
        self.service.initialize()
        self.assertEqual(path.read_bytes(), original)
        self.assert_no_task2_files()

    def test_task2_is_locked_before_gate_opens_and_produces_no_snapshot(self):
        self.write_task1("alice", "alpha")
        for operation in (
            lambda: self.service.build_state("alice", self.dataset, "task2"),
            lambda: self.service.load_results("alice", self.dataset, "task2"),
            lambda: self.service.prepare_task2(self.dataset),
        ):
            with self.assertRaisesRegex(ValueError, "尚未解锁"):
                operation()
        self.assert_no_task2_files()

    def test_gate_one_freezes_task1_save_but_allows_review(self):
        state = self.service.build_state("alice", self.dataset)
        label = self.label_for(state, "alpha")
        self.gate(1)
        with self.assertRaisesRegex(ValueError, "冻结"):
            self.service.save_selection(state, label)
        self.assertEqual(self.service.build_state("alice", self.dataset)["task"],
                         "task1")
        self.assertEqual(self.service.load_results("alice", self.dataset, "task1")
                         ["label_info"], [])

    def test_closing_gate_blocks_loaded_task2_session_and_result_reads(self):
        self.prepare()
        state = self.service.build_state("alice", self.dataset, "task2")
        self.gate(0)
        with self.assertRaisesRegex(ValueError, "尚未解锁"):
            self.service.save_selection(state, "res01")
        with self.assertRaisesRegex(ValueError, "尚未解锁"):
            self.service.load_results("alice", self.dataset, "task2")

    def test_majority_uses_only_complete_legal_people(self):
        self.write_task1("alice", "alpha")
        self.write_task1("bob", "alpha")
        self.write_task1("carol", "beta")
        self.write_task1("unfinished", "gamma", count=11)
        self.write_task1("invalid", lambda image: None
                         if image == "scene_11.png" else "gamma")
        self.gate(1)
        scene, _ = self.service.prepare_task2(self.dataset)
        audit = scene["vote_audit"]
        self.assertEqual(audit["included_users"], ["alice", "bob", "carol"])
        self.assertEqual(set(audit["excluded_users"]), {"invalid", "unfinished"})
        self.assertEqual(audit["total_complete_users"], 3)
        self.assertEqual(set(audit["source_hashes"]), {"alice", "bob", "carol"})
        for winner in scene["winners"].values():
            self.assertEqual(winner["method"], "alpha")
            self.assertEqual(winner["votes"], {"alpha": 2, "beta": 1, "gamma": 0})
            self.assertEqual(winner["winning_votes"], 2)

    def test_ties_select_a_top_method_deterministically_across_independent_runs(self):
        self.write_task1("alice", "alpha")
        self.write_task1("bob", "beta")
        self.gate(1)
        first, _ = self.service.prepare_task2(self.dataset)
        other = AnnotationService(self.root / "second_application", self.datasets)
        other.initialize()
        self.write_task1("bob", "beta", service=other)
        self.write_task1("alice", "alpha", service=other)
        self.gate(1, service=other)
        second, _ = other.prepare_task2(self.dataset)
        self.assertEqual(first["winners"], second["winners"])
        for winner in first["winners"].values():
            self.assertIn(winner["method"], {"alpha", "beta"})
            self.assertEqual(winner["top_methods"], ["alpha", "beta"])

    def test_task2_has_three_n_groups_with_ten_one_and_zero_winners(self):
        scene, method_map = self.prepare()
        self.assertEqual(scene["schema_version"], 4)
        self.assertEqual(method_map["schema_version"], 4)
        self.assertEqual(len(scene["groups"]), 36)
        self.assertEqual(set(scene["anchors"].values()), set(scene["winners"]))
        labels = {f"res{index:02d}" for index in range(1, 11)}
        for group_id, group in scene["groups"].items():
            anchor = scene["anchors"][group_id]
            self.assertEqual(len(group), 10)
            self.assertEqual(len(set(group)), 10)
            self.assertIn(anchor, group)
            self.assertEqual(len(set(group) - {anchor}), 9)
            candidates = method_map["mappings"][group_id]
            self.assertEqual(set(candidates), labels)
            self.assertEqual({pair["img_name"] for pair in candidates.values()},
                             set(group))
            group_type = scene["group_metadata"][group_id]["type"]
            winner_images = set()
            for pair in candidates.values():
                winner = scene["winners"][pair["img_name"]]["method"]
                if pair["method"] == winner:
                    winner_images.add(pair["img_name"])
                if group_type == "A" or (group_type == "B1" and pair["img_name"] == anchor):
                    self.assertEqual(pair["method"], winner)
                else:
                    self.assertNotEqual(pair["method"], winner)
                self.assertEqual(pair["method"], scene["group_methods"][group_id][pair["img_name"]])
            expected_winners = set(group) if group_type == "A" else {anchor} if group_type == "B1" else set()
            self.assertEqual(winner_images, expected_winners)

    def test_b1_uses_each_anchors_frozen_task1_winner(self):
        self.write_task1("alice", lambda image: self.methods[int(image[6:8]) % len(self.methods)])
        self.gate(1)
        scene, mapping = self.service.prepare_task2(self.dataset)
        b1_groups = [identifier for identifier, metadata in scene["group_metadata"].items()
                     if metadata["type"] == "B1"]
        self.assertEqual(len(b1_groups), 12)
        self.assertEqual({scene["anchors"][identifier] for identifier in b1_groups}, set(scene["winners"]))
        for identifier in b1_groups:
            anchor = scene["anchors"][identifier]
            winner_pairs = [pair for pair in mapping["mappings"][identifier].values()
                            if pair["method"] == scene["winners"][pair["img_name"]]["method"]]
            self.assertEqual(winner_pairs, [{"img_name": anchor, "method": scene["winners"][anchor]["method"]}])
        self.write_task1("alice", "gamma")
        self.assertEqual(self.service.prepare_task2(self.dataset), (scene, mapping))

    def test_users_share_task2_mapping_and_restarts_keep_exact_snapshot(self):
        scene, mapping = self.prepare()
        first = self.service.build_state("alice", self.dataset, "task2")
        second = self.service.build_state("bob", self.dataset, "task2")
        self.assertEqual(first["choices"], second["choices"])
        original_scene = (self.service.scene_dir / f"{self.dataset}.json").read_bytes()
        original_mapping = (self.service.task2_map_dir / f"{self.dataset}.json").read_bytes()
        restarted = AnnotationService(self.service.app_dir, self.datasets)
        restarted.initialize()
        self.assertEqual(restarted.prepare_task2(self.dataset), (scene, mapping))
        self.assertEqual((self.service.scene_dir / f"{self.dataset}.json").read_bytes(),
                         original_scene)
        self.assertEqual((self.service.task2_map_dir / f"{self.dataset}.json").read_bytes(),
                         original_mapping)

    def test_task2_rejects_no_complete_people_without_writing_snapshot(self):
        self.write_task1("unfinished", "alpha", count=11)
        self.gate(1)
        with self.assertRaisesRegex(ValueError, "没有完整且合法"):
            self.service.prepare_task2(self.dataset)
        self.assert_no_task2_files()

    def test_task2_rejects_fewer_than_ten_complete_scenes(self):
        self.make_dataset("small", 9)
        self.service.initialize()
        self.write_task1("alice", "alpha", dataset="small")
        self.gate(1, dataset="small")
        with self.assertRaisesRegex(ValueError, "至少 10"):
            self.service.prepare_task2("small")
        self.assert_no_task2_files("small")

    def test_same_account_concurrent_saves_merge_different_images(self):
        first = self.service.build_state("alice", self.dataset)
        second = copy.deepcopy(first)
        first["idx"], second["idx"] = 2, 8
        barrier = threading.Barrier(2)

        def save(state, method):
            barrier.wait(timeout=5)
            return self.service.save_selection(state, self.label_for(state, method))

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(save, first, "alpha"),
                       executor.submit(save, second, "beta")]
            for future in futures:
                future.result(timeout=10)
        data = self.service.load_results("alice", self.dataset, "task1")
        selections = {entry["img_name"]: entry["best"] for entry in data["label_info"]}
        self.assertEqual(selections, {first["items"][2]: "alpha",
                                      first["items"][8]: "beta"})

    def test_save_keeps_current_index_and_resume_finds_first_incomplete_item(self):
        state = self.service.build_state("alice", self.dataset)
        for index in (0, 1, 4):
            state["idx"] = index
            state = self.service.save_selection(state, self.label_for(state, "alpha"))
            self.assertEqual(state["idx"], index)
        resumed = self.service.build_state("alice", self.dataset)
        self.assertEqual(resumed["idx"], 2)
        self.write_task1("alice", "alpha")
        self.assertEqual(self.service.build_state("alice", self.dataset)["idx"], 0)

    def test_task2_saves_real_pair_and_resumes_independently_from_task1(self):
        self.prepare()
        state = self.service.build_state("alice", self.dataset, "task2")
        pair = state["choices"][state["items"][0]]["res01"]
        updated = self.service.save_selection(state, "res01")
        self.assertEqual(updated["idx"], 0)
        data = self.service.load_results("alice", self.dataset, "task2")
        self.assertEqual(data["generation"], state["generation"])
        self.assertEqual(data["label_info"][0]["best"],
                         {"img_name": pair["img_name"], "method": pair["method"]})
        self.assertEqual(self.service.build_state("alice", self.dataset, "task2")
                         ["idx"], 1)
        self.assertTrue(self.service.validate_result("alice", self.dataset, "task1")
                        ["complete"])

    def test_partial_snapshot_recovers_anonymous_map_without_new_votes_or_groups(self):
        scene, method_map = self.prepare()
        (self.service.task2_map_dir / f"{self.dataset}.json").unlink()
        # Changing the source votes must not affect recovery of the saved snapshot.
        self.write_task1("alice", "gamma")
        restarted = AnnotationService(self.service.app_dir, self.datasets)
        self.assertEqual(restarted.prepare_task2(self.dataset), (scene, method_map))
        self.assertEqual(restarted.snapshot(self.dataset), (scene, method_map))

    def test_orphaned_anonymous_map_is_rejected_instead_of_redrawing_scenes(self):
        _, method_map = self.prepare()
        (self.service.scene_dir / f"{self.dataset}.json").unlink()
        with self.assertRaisesRegex(ValueError, "不能安全恢复"):
            self.service.prepare_task2(self.dataset)
        self.assertFalse((self.service.scene_dir / f"{self.dataset}.json").exists())
        self.assertEqual(read_json(self.service.task2_map_dir / f"{self.dataset}.json"),
                         method_map)

    def test_modified_anonymous_mapping_is_rejected_for_read_and_save(self):
        _, method_map = self.prepare()
        state = self.service.build_state("alice", self.dataset, "task2")
        item = state["items"][0]
        method_map["mappings"][item]["res01"]["method"] = "gamma"
        atomic_write_json(self.service.task2_map_dir / f"{self.dataset}.json", method_map)
        with self.assertRaisesRegex(ValueError, "匿名映射"):
            self.service.snapshot(self.dataset)
        with self.assertRaisesRegex(ValueError, "匿名映射"):
            self.service.save_selection(state, "res01")

    def test_modified_scene_group_is_rejected(self):
        scene, _ = self.prepare()
        group_id = next(iter(scene["groups"]))
        scene["groups"][group_id][1] = scene["groups"][group_id][0]
        atomic_write_json(self.service.scene_dir / f"{self.dataset}.json", scene)
        with self.assertRaisesRegex(ValueError, "重复"):
            self.service.snapshot(self.dataset)

    def test_stale_session_generation_is_rejected_without_creating_result(self):
        self.prepare()
        state = self.service.build_state("bob", self.dataset, "task2")
        state["generation"] = "previous-experiment"
        with self.assertRaisesRegex(ValueError, "映射已改变"):
            self.service.save_selection(state, "res01")
        path = self.service.results_dir / self.dataset / "task2" / "bob_eval.json"
        self.assertFalse(path.exists())

    def test_stale_result_generation_is_rejected_on_load_and_validation(self):
        self.prepare()
        state = self.service.build_state("alice", self.dataset, "task2")
        self.service.save_selection(state, "res01")
        path = self.service.results_dir / self.dataset / "task2" / "alice_eval.json"
        data = read_json(path)
        data["generation"] = "previous-experiment"
        atomic_write_json(path, data)
        with self.assertRaisesRegex(ValueError, "另一份初始化映射"):
            self.service.load_results("alice", self.dataset, "task2")
        validation = self.service.validate_result("alice", self.dataset, "task2")
        self.assertFalse(validation["complete"])
        self.assertIn("另一份初始化映射", validation["reason"])

    def test_task1_mapping_corruption_is_rejected(self):
        path = self.service.map_dir / f"{self.dataset}.json"
        mappings = read_json(path)
        mappings["scene_00.png"]["alpha"] = "res99"
        atomic_write_json(path, mappings)
        with self.assertRaisesRegex(ValueError, "匿名映射"):
            self.service.build_state("alice", self.dataset)
        with self.assertRaisesRegex(ValueError, "匿名映射"):
            self.service.initialize()


if __name__ == "__main__":
    unittest.main()
