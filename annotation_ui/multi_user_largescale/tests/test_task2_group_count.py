"""Cycle-based A/B1/B2 bundles and strict frozen task-two validation."""

import copy
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from annotation_core import AnnotationService, atomic_write_json, read_json


class Task2GroupCountTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="task2-cycles-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.datasets = self.root / "datasets"
        self.dataset = "example"
        self.images = [f"scene_{index:02d}.png" for index in range(12)]
        self.methods = ["alpha", "beta", "gamma"]
        self.make_dataset(self.dataset, 12, self.methods)
        self.service = self.new_service("application")

    def make_dataset(self, dataset, count, methods):
        for directory in [self.datasets / dataset / "input", *(
            self.datasets / dataset / "res" / "imgs" / method for method in methods
        )]:
            directory.mkdir(parents=True, exist_ok=True)
            for index in range(count):
                (directory / f"scene_{index:02d}.png").write_bytes(b"core fixture; no decoding")

    def new_service(self, name, dataset=None):
        dataset = dataset or self.dataset
        service = AnnotationService(self.root / name, self.datasets)
        service.initialize()
        mappings = read_json(service.map_dir / f"{dataset}.json")
        data = {"schema_version": 1, "label_volunteer_name": "voter", "dataset": dataset,
                "task": "task1", "generation": None,
                "label_info": [{"img_name": image, "method_mapping": mapping, "best": "alpha"}
                               for image, mapping in mappings.items()]}
        atomic_write_json(service.results_dir / dataset / "task1/voter_eval.json", data)
        gates = read_json(service.gate_path)
        gates[dataset] = 1
        atomic_write_json(service.gate_path, gates)
        return service

    def config(self, default=1, overrides=None, *, service=None):
        service = service or self.service
        atomic_write_json(service.task2_config_path, {
            "default_cycles": default, "dataset_cycles": {} if overrides is None else overrides})

    def paths(self, service=None, dataset=None):
        service = service or self.service
        dataset = dataset or self.dataset
        return service.scene_dir / f"{dataset}.json", service.task2_map_dir / f"{dataset}.json"

    def assert_no_snapshot(self, service, dataset=None):
        self.assertTrue(all(not path.exists() for path in self.paths(service, dataset)))

    def assert_schema4(self, scene, mapping, cycles):
        self.assertEqual(scene["schema_version"], 4)
        self.assertEqual(mapping["schema_version"], 4)
        self.assertIs(type(scene["cycles"]), int)
        self.assertEqual(scene["cycles"], cycles)
        count = 3 * len(self.images) * cycles
        self.assertEqual(scene["group_count"], count)
        identifiers = [f"group_{index:06d}" for index in range(1, count + 1)]
        self.assertEqual(list(scene["groups"]), identifiers)
        for key in ["anchors", "group_methods", "group_metadata"]:
            self.assertEqual(set(scene[key]), set(identifiers))
        self.assertEqual(set(mapping["mappings"]), set(identifiers))
        self.assertEqual(set(scene["winners"]), set(self.images))
        self.assertEqual(mapping["generation"], scene["generation"])
        bundles, cycle_anchors = defaultdict(dict), defaultdict(Counter)
        for offset, identifier in enumerate(identifiers):
            group, anchor = scene["groups"][identifier], scene["anchors"][identifier]
            meta = scene["group_metadata"][identifier]
            group_type = meta["type"]
            self.assertEqual(group_type, ["A", "B1", "B2"][offset % 3])
            self.assertIs(type(meta["cycle"]), int)
            self.assertTrue(1 <= meta["cycle"] <= cycles)
            self.assertNotIn(group_type, bundles[meta["bundle_id"]])
            bundles[meta["bundle_id"]][group_type] = identifier
            cycle_anchors[meta["cycle"]][anchor] += 1
            self.assertEqual(len(group), 10)
            self.assertEqual(len(set(group)), 10)
            self.assertTrue(set(group).issubset(self.images))
            self.assertIn(anchor, group)
            methods = scene["group_methods"][identifier]
            self.assertEqual(set(methods), set(group))
            candidates = mapping["mappings"][identifier]
            self.assertEqual(set(candidates), {f"res{index:02d}" for index in range(1, 11)})
            self.assertEqual({pair["img_name"] for pair in candidates.values()}, set(group))
            winner_images = set()
            for pair in candidates.values():
                image, method = pair["img_name"], pair["method"]
                self.assertEqual(method, methods[image])
                self.assertIn(method, self.methods)
                winner = scene["winners"][image]["method"]
                if method == winner:
                    winner_images.add(image)
                if group_type == "A" or (group_type == "B1" and image == anchor):
                    self.assertEqual(method, winner)
                else:
                    self.assertNotEqual(method, winner)
            expected_winners = set(group) if group_type == "A" else {anchor} if group_type == "B1" else set()
            self.assertEqual(winner_images, expected_winners)
        self.assertEqual(len(bundles), len(self.images) * cycles)
        self.assertEqual(Counter(meta["type"] for meta in scene["group_metadata"].values()),
                         Counter({group_type: len(self.images) * cycles for group_type in ["A", "B1", "B2"]}))
        self.assertEqual(set(cycle_anchors), set(range(1, cycles + 1)))
        for counts in cycle_anchors.values():
            self.assertEqual(counts, Counter({image: 3 for image in self.images}))
        for bundle in bundles.values():
            self.assertEqual(set(bundle), {"A", "B1", "B2"})
            first = bundle["A"]
            for identifier in bundle.values():
                self.assertEqual(set(scene["groups"][identifier]), set(scene["groups"][first]))
                self.assertEqual(scene["anchors"][identifier], scene["anchors"][first])
                self.assertEqual(scene["group_metadata"][identifier]["cycle"], scene["group_metadata"][first]["cycle"])

    def finish_and_validate(self, service, username, cycles):
        count = 3 * len(self.images) * cycles
        state = service.build_state(username, self.dataset, "task2")
        self.assertEqual(len(state["items"]), count)
        self.assertFalse(service.validate_result(username, self.dataset, "task2")["complete"])
        service.save_selection(state, "res03")
        restarted = AnnotationService(service.app_dir, self.datasets)
        state = restarted.build_state(username, self.dataset, "task2")
        self.assertEqual(state["idx"], 1)
        first = state["items"][0]
        pair = state["choices"][first]["res03"]
        self.assertEqual(state["entries"][first]["best"], {"img_name": pair["img_name"], "method": pair["method"]})
        for index in range(1, count):
            state["idx"] = index
            state = restarted.save_selection(state, "res02")
        validation = restarted.validate_result(username, self.dataset, "task2")
        self.assertTrue(validation["complete"], validation["reason"])
        result = restarted.load_results(username, self.dataset, "task2")
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(len(result["label_info"]), count)
        self.assertEqual(restarted.build_state(username, self.dataset, "task2")["idx"], 0)

    def test_missing_configuration_defaults_to_one_cycle_and_three_n_groups(self):
        if self.service.task2_config_path.exists():
            self.service.task2_config_path.unlink()
        self.assertEqual(self.service._task2_cycles(self.dataset), 1)
        self.assertEqual(self.service._task2_group_count(self.dataset, len(self.images)), 36)
        self.assert_schema4(*self.service.prepare_task2(self.dataset), 1)
        self.assertTrue(self.service.validate_result("voter", self.dataset, "task1")["complete"])

    def test_dataset_cycle_override_wins_over_global_default(self):
        self.config(2, {self.dataset: 1, "another_dataset": 3})
        self.assertEqual(self.service._task2_cycles(self.dataset), 1)
        self.assertEqual(self.service._task2_group_count(self.dataset, len(self.images)), 36)
        self.assert_schema4(*self.service.prepare_task2(self.dataset), 1)
        other = self.new_service("global_default")
        self.config(2, {"another_dataset": 3}, service=other)
        self.assertEqual(other._task2_group_count(self.dataset, len(self.images)), 72)
        self.assert_schema4(*other.prepare_task2(self.dataset), 2)

    def test_one_and_two_cycles_save_resume_and_validate_every_group(self):
        for cycles in [1, 2]:
            with self.subTest(cycles=cycles):
                service = self.new_service(f"cycles_{cycles}")
                self.config(cycles, service=service)
                self.assert_schema4(*service.prepare_task2(self.dataset), cycles)
                self.finish_and_validate(service, "alice", cycles)

    def test_two_methods_share_nonwinners_outside_b1s_winner_anchor(self):
        self.make_dataset("two_methods", 10, ["alpha", "beta"])
        service = self.new_service("two_method_application", "two_methods")
        scene, mapping = service.prepare_task2("two_methods")
        self.assertEqual(scene["group_count"], 30)
        bundles = defaultdict(dict)
        for identifier, meta in scene["group_metadata"].items():
            bundles[meta["bundle_id"]][meta["type"]] = identifier
            anchor = scene["anchors"][identifier]
            expected = {image: "alpha" if meta["type"] == "A" or (meta["type"] == "B1" and image == anchor)
                        else "beta" for image in scene["groups"][identifier]}
            self.assertEqual(scene["group_methods"][identifier], expected)
            self.assertEqual({pair["img_name"]: pair["method"] for pair in mapping["mappings"][identifier].values()}, expected)
        for bundle in bundles.values():
            anchor = scene["anchors"][bundle["B1"]]
            b1, b2 = (scene["group_methods"][bundle[group_type]] for group_type in ["B1", "B2"])
            self.assertEqual({image: method for image, method in b1.items() if image != anchor},
                             {image: method for image, method in b2.items() if image != anchor})
            self.assertEqual((b1[anchor], b2[anchor]), ("alpha", "beta"))

    def test_one_method_or_fewer_than_ten_scenes_produces_no_task2_files(self):
        for dataset, count, methods in [("one_method", 12, ["alpha"]), ("nine_scenes", 9, ["alpha", "beta"])]:
            with self.subTest(dataset=dataset):
                self.make_dataset(dataset, count, methods)
                service = self.new_service(f"reject_{dataset}", dataset)
                with self.assertRaises(ValueError):
                    service.prepare_task2(dataset)
                self.assert_no_snapshot(service, dataset)

    def test_scenes_and_nonwinner_draws_are_deterministic_across_independent_runs(self):
        self.config(2)
        first, mapping = self.service.prepare_task2(self.dataset)
        other = self.new_service("independent_application")
        self.config(2, service=other)
        second, second_mapping = other.prepare_task2(self.dataset)
        for key in ["groups", "anchors", "group_methods", "group_metadata"]:
            self.assertEqual(first[key], second[key])
        self.assertEqual(mapping["mappings"], second_mapping["mappings"])

    def test_frozen_snapshot_ignores_changed_or_broken_cycle_configuration(self):
        self.config(1)
        scene, mapping = self.service.prepare_task2(self.dataset)
        alice = self.service.build_state("alice", self.dataset, "task2")
        bob = self.service.build_state("bob", self.dataset, "task2")
        self.assertEqual(alice["choices"], bob["choices"])
        before = [path.read_bytes() for path in self.paths()]
        for raw in ['{"default_cycles":2,"dataset_cycles":{}}', '{"default_cycles":null,"dataset_cycles":{}}', 'not JSON']:
            with self.subTest(config=raw):
                self.service.task2_config_path.write_text(raw)
                restarted = AnnotationService(self.service.app_dir, self.datasets)
                self.assertEqual(restarted.prepare_task2(self.dataset), (scene, mapping))
                self.assertEqual(restarted.snapshot(self.dataset), (scene, mapping))
                self.assertEqual(restarted.build_state("carol", self.dataset, "task2")["choices"], alice["choices"])
                self.assertEqual([path.read_bytes() for path in self.paths()], before)
        self.finish_and_validate(self.service, "alice", 1)

    def test_partial_snapshot_recovers_method_file_despite_broken_configuration(self):
        self.config(2)
        scene, mapping = self.service.prepare_task2(self.dataset)
        scene_path, mapping_path = self.paths()
        before = scene_path.read_bytes(), mapping_path.read_bytes()
        mapping_path.unlink()
        self.service.task2_config_path.write_text("{broken")
        restarted = AnnotationService(self.service.app_dir, self.datasets)
        self.assertEqual(restarted.prepare_task2(self.dataset), (scene, mapping))
        self.assertEqual((scene_path.read_bytes(), mapping_path.read_bytes()), before)

    def test_schema_three_history_keeps_b1_and_b2_nonwinners_without_rewriting(self):
        scene, mapping = self.service.prepare_task2(self.dataset)
        scene["schema_version"] = 3
        for identifier, meta in scene["group_metadata"].items():
            if meta["type"] == "B1":
                anchor = scene["anchors"][identifier]
                winner = scene["winners"][anchor]["method"]
                scene["group_methods"][identifier][anchor] = next(method for method in self.methods if method != winner)
        scene["generation"] = self.service._generation(scene)
        mapping.update(schema_version=3, generation=scene["generation"],
                       mappings=self.service._derive_task2_mappings(scene))
        for path, payload in zip(self.paths(), [scene, mapping]):
            atomic_write_json(path, payload)
        before = [path.read_bytes() for path in self.paths()]
        restarted = AnnotationService(self.service.app_dir, self.datasets)
        self.assertEqual(restarted.snapshot(self.dataset), (scene, mapping))
        self.assertEqual(restarted.prepare_task2(self.dataset), (scene, mapping))
        state = restarted.build_state("alice", self.dataset, "task2")
        self.assertEqual(state["generation"], scene["generation"])
        for identifier, meta in scene["group_metadata"].items():
            if meta["type"] in ["B1", "B2"]:
                for pair in state["choices"][identifier].values():
                    self.assertNotEqual(pair["method"], scene["winners"][pair["img_name"]]["method"])
        self.assertEqual([path.read_bytes() for path in self.paths()], before)

    def test_invalid_cycles_shapes_and_obsolete_group_count_config_write_no_snapshot(self):
        invalid = [False, True, None, 0, -1, "2", 2.0, [], {}]
        configurations = [[], None, False, 10, "config",
                          {"default_cycles": 1, "dataset_cycles": {}, "unknown": 1},
                          {"default_group_count": None, "dataset_group_counts": {}},
                          {"default_cycles": 1, "dataset_cycles": []},
                          {"default_cycles": 1, "dataset_cycles": None},
                          {"default_cycles": 1, "dataset_cycles": "example"},
                          {"default_cycles": 1, "dataset_cycles": {"": 2}}]
        configurations += [{"default_cycles": value, "dataset_cycles": {}} for value in invalid]
        configurations += [{"default_cycles": 1, "dataset_cycles": {self.dataset: value}} for value in invalid]
        configurations += [{"default_cycles": 1, "dataset_cycles": {"another_dataset": False}}]
        for index, configuration in enumerate(configurations):
            with self.subTest(configuration=configuration):
                service = self.new_service(f"invalid_{index}")
                atomic_write_json(service.task2_config_path, configuration)
                with self.assertRaises(ValueError):
                    service.prepare_task2(self.dataset)
                self.assert_no_snapshot(service)
        service = self.new_service("malformed_json")
        service.task2_config_path.write_text("{broken")
        with self.assertRaises(ValueError):
            service.prepare_task2(self.dataset)
        self.assert_no_snapshot(service)

    def test_corrupt_cycles_methods_metadata_anchors_and_bundle_types_are_rejected(self):
        scene, mapping = self.service.prepare_task2(self.dataset)
        first = next(iter(scene["groups"]))
        bundle_id = scene["group_metadata"][first]["bundle_id"]
        bundle = {meta["type"]: identifier for identifier, meta in scene["group_metadata"].items() if meta["bundle_id"] == bundle_id}
        a_group, b_group = bundle["A"], bundle["B2"]
        image = scene["groups"][a_group][0]
        mutations = []
        def add(description, alter):
            changed = copy.deepcopy(scene)
            alter(changed)
            mutations.append((description, changed))
        for value in [False, 0, -1, None, "1", 1.0, 2]:
            add(f"cycles={value!r}", lambda changed, value=value: changed.__setitem__("cycles", value))
        add("wrong count", lambda changed: changed.__setitem__("group_count", len(scene["groups"]) - 1))
        add("A not winner", lambda changed: changed["group_methods"][a_group].__setitem__(image, "beta"))
        add("B is winner", lambda changed: changed["group_methods"][b_group].__setitem__(image, "alpha"))
        add("unknown method", lambda changed: changed["group_methods"][b_group].__setitem__(image, "missing_method"))
        add("missing scene method", lambda changed: changed["group_methods"][a_group].pop(image))
        add("missing group methods", lambda changed: changed["group_methods"].pop(a_group))
        add("missing metadata", lambda changed: changed["group_metadata"].pop(a_group))
        add("missing type", lambda changed: changed["group_metadata"][a_group].pop("type"))
        add("unknown type", lambda changed: changed["group_metadata"][a_group].__setitem__("type", "B3"))
        add("duplicate bundle type", lambda changed: changed["group_metadata"][b_group].__setitem__("type", "A"))
        add("missing bundle partner", lambda changed: changed["group_metadata"][b_group].__setitem__("bundle_id", "bundle_999999"))
        add("cycle out of range", lambda changed: changed["group_metadata"][a_group].__setitem__("cycle", 2))
        add("boolean cycle", lambda changed: changed["group_metadata"][a_group].__setitem__("cycle", True))
        add("missing anchor", lambda changed: changed["anchors"].pop(a_group))
        add("unknown anchor", lambda changed: changed["anchors"].__setitem__(a_group, "missing_scene.png"))
        outside = next(candidate for candidate in self.images if candidate not in scene["groups"][a_group])
        add("anchor outside group", lambda changed: changed["anchors"].__setitem__(a_group, outside))
        other = next(candidate for candidate in scene["groups"][b_group] if candidate != scene["anchors"][b_group])
        add("bundle anchor mismatch", lambda changed: changed["anchors"].__setitem__(b_group, other))
        for description, changed in mutations:
            with self.subTest(mutation=description):
                try:
                    changed["generation"] = self.service._generation(changed)
                    changed_mapping = {"schema_version": scene["schema_version"], "dataset": self.dataset, "task": "task2", "generation": changed["generation"], "mappings": self.service._derive_task2_mappings(changed)}
                except (KeyError, TypeError, ValueError):
                    changed_mapping = mapping
                atomic_write_json(self.paths()[0], changed)
                atomic_write_json(self.paths()[1], changed_mapping)
                with self.assertRaises(ValueError):
                    self.service.snapshot(self.dataset)
                atomic_write_json(self.paths()[0], scene)
                atomic_write_json(self.paths()[1], mapping)
        self.assertEqual(self.service.snapshot(self.dataset), (scene, mapping))

    def test_schema_four_b1_rejects_zero_multiple_or_nonanchor_winners(self):
        scene, mapping = self.service.prepare_task2(self.dataset)
        identifier = next(identifier for identifier, meta in scene["group_metadata"].items() if meta["type"] == "B1")
        anchor = scene["anchors"][identifier]
        other = next(image for image in scene["groups"][identifier] if image != anchor)
        for mutation in ["zero winners", "two winners", "winner outside anchor"]:
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(scene)
                methods = changed["group_methods"][identifier]
                if mutation in ["zero winners", "winner outside anchor"]:
                    methods[anchor] = next(method for method in self.methods if method != changed["winners"][anchor]["method"])
                if mutation in ["two winners", "winner outside anchor"]:
                    methods[other] = changed["winners"][other]["method"]
                changed["generation"] = self.service._generation(changed)
                changed_mapping = {**mapping, "generation": changed["generation"],
                                   "mappings": self.service._derive_task2_mappings(changed)}
                for path, payload in zip(self.paths(), [changed, changed_mapping]):
                    atomic_write_json(path, payload)
                before = [path.read_bytes() for path in self.paths()]
                for operation in [lambda: self.service.snapshot(self.dataset),
                                  lambda: self.service.prepare_task2(self.dataset),
                                  lambda: self.service.build_state("alice", self.dataset, "task2")]:
                    with self.assertRaises(ValueError):
                        operation()
                self.assertEqual([path.read_bytes() for path in self.paths()], before)

    def test_obsolete_task2_schema_one_and_two_are_rejected_without_rewriting(self):
        for version in [1, 2]:
            with self.subTest(schema=version):
                service = self.new_service(f"obsolete_{version}")
                groups, anchors = {}, {}
                for offset, anchor in enumerate(self.images):
                    identifier = anchor if version == 1 else f"group_{offset + 1:06d}"
                    groups[identifier] = [self.images[(offset + index) % len(self.images)] for index in range(10)]
                    anchors[identifier] = anchor
                winners = {image: {"method": "alpha", "votes": {"alpha": 1, "beta": 0, "gamma": 0},
                                   "top_methods": ["alpha"], "winning_votes": 1} for image in self.images}
                scene = {"schema_version": version, "dataset": self.dataset, "task": "task2",
                         "winners": winners, "groups": groups,
                         "vote_audit": {"included_users": ["voter"], "excluded_users": {},
                                        "source_hashes": {}, "tie_policy": "deterministic_random", "total_complete_users": 1}}
                if version == 2:
                    scene.update(group_count=len(groups), anchors=anchors)
                # Original schema-one/two algorithm: these fixtures are valid
                # legacy snapshots, rather than snapshots rejected for missing data.
                mappings = {}
                for identifier, group in groups.items():
                    shuffled = list(group)
                    random.Random(f"task2-labels:{self.dataset}:{identifier}:{','.join(sorted(group))}").shuffle(shuffled)
                    mappings[identifier] = {f"res{index:02d}": {"img_name": image, "method": "alpha"}
                                            for index, image in enumerate(shuffled, 1)}
                payload = {**scene, "res_mappings": mappings}
                scene["generation"] = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                                  separators=(",", ":")).encode()).hexdigest()
                mapping = {"schema_version": version, "dataset": self.dataset, "task": "task2",
                           "generation": scene["generation"], "mappings": mappings}
                for path, data in zip(self.paths(service), [scene, mapping]):
                    atomic_write_json(path, data)
                before = [path.read_bytes() for path in self.paths(service)]
                for operation in [lambda: service.snapshot(self.dataset), lambda: service.prepare_task2(self.dataset), lambda: service.build_state("alice", self.dataset, "task2")]:
                    with self.assertRaises(ValueError):
                        operation()
                self.assertEqual([path.read_bytes() for path in self.paths(service)], before)
                self.assertTrue(service.validate_result("voter", self.dataset, "task1")["complete"])


if __name__ == "__main__":
    unittest.main()
