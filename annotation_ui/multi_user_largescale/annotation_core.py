"""Shared, file-backed state for the two-stage annotation workflow.

This module uses only the standard library. Importing it never initializes files;
the application calls ``initialize`` explicitly before serving requests.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_RESULTS = 10
TASKS = {"task1", "task2"}


def validate_username(username):
    """Match the account store's username rules before constructing a path."""
    if not isinstance(username, str):
        raise ValueError("请先使用个人账号登录")
    username = username.strip()
    if not username or len(username) > 64:
        raise ValueError("用户名不能为空且不能超过 64 个字符")
    if username in {".", ".."} or any(c in username for c in "/\\\0"):
        raise ValueError("用户名不能包含路径分隔符或空字符")
    if any(c.isspace() for c in username):
        raise ValueError("用户名不能包含空白字符")
    return username


@contextmanager
def file_lock(path, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    if os.fstat(fd).st_uid == os.geteuid():
        os.fchmod(fd, 0o600)
    with os.fdopen(fd, "r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.chmod(temporary, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        parent_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"JSON 文件无法读取: {path}") from error


def canonical_bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


class AnnotationService:
    def __init__(self, app_dir=None, datasets_root=None):
        self.app_dir = Path(app_dir or Path(__file__).resolve().parent).resolve()
        self.datasets_root = Path(
            datasets_root or self.app_dir.parent.parent / "uies_eval" / "datasets"
        ).resolve()
        self.gate_path = self.app_dir / "task_1_complete.json"
        self.task2_config_path = self.app_dir / "task2_config.json"
        self.map_dir = self.app_dir / "method_mappings"
        self.scene_dir = self.app_dir / "task2_scene_mappings"
        self.task2_map_dir = self.app_dir / "task2_method_mappings"
        self.results_dir = self.app_dir / "annotation_results"
        self.lock_dir = self.app_dir / "runtime" / "locks"

    def list_datasets(self):
        if not self.datasets_root.is_dir():
            return []
        return sorted(path.name for path in self.datasets_root.iterdir() if path.is_dir())

    def _dataset(self, dataset):
        if not isinstance(dataset, str) or dataset not in self.list_datasets():
            raise ValueError(f"未知数据集: {dataset}")
        if dataset in {".", ".."} or any(c in dataset for c in "/\\\0"):
            raise ValueError("数据集名称不能包含路径分隔符")
        return dataset

    @staticmethod
    def _task(task):
        if task not in TASKS:
            raise ValueError("标注任务必须为 task1 或 task2")
        return task

    def _dataset_lock(self, dataset, exclusive=False):
        return file_lock(self.lock_dir / f"{dataset}.lock", exclusive)

    @staticmethod
    def _images(directory):
        images = {}
        if directory.is_dir():
            resolved_directory = str(directory.resolve())
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
            for entry in entries:
                stem, extension = os.path.splitext(entry.name)
                if extension.lower() in IMAGE_EXTENSIONS and entry.is_file():
                    if stem in images:
                        raise ValueError(f"同一目录存在重名图片主干: {directory}/{stem}")
                    # Resolve directory symlinks once; resolve a file separately
                    # only when the file itself is a symlink. A fresh scandir on
                    # every call still observes additions and removals directly.
                    images[stem] = (str(Path(entry.path).resolve()) if entry.is_symlink()
                                    else os.path.join(resolved_directory, entry.name))
        return images

    def _assets(self, dataset):
        self._dataset(dataset)
        root = self.datasets_root / dataset
        result_root = root / "res" / "imgs"
        methods = sorted(path.name for path in result_root.iterdir() if path.is_dir()) if result_root.is_dir() else []
        if len(methods) > MAX_RESULTS:
            raise ValueError(f"{dataset} 有 {len(methods)} 个方法，超过界面上限 {MAX_RESULTS}")
        originals = self._images(root / "input")
        enhanced = {method: self._images(result_root / method) for method in methods}
        stems = sorted(set(originals).intersection(*(set(paths) for paths in enhanced.values()))) if methods else []
        images = {Path(originals[stem]).name: stem for stem in stems}
        return methods, originals, enhanced, images

    def _gates_unlocked(self):
        gates = read_json(self.gate_path) if self.gate_path.exists() else {}
        if not isinstance(gates, dict) or any(type(value) is not int or value not in {0, 1} for value in gates.values()):
            raise ValueError("task_1_complete.json 必须是数据集名称到整数 0/1 的映射")
        return gates

    def task1_complete(self, dataset):
        self._dataset(dataset)
        with file_lock(str(self.gate_path) + ".lock", exclusive=False):
            return self._gates_unlocked().get(dataset, 0) == 1

    def _require_task2(self, dataset):
        if not self.task1_complete(dataset):
            raise ValueError("任务二尚未解锁，请完成任务一后由管理员将该数据集标签设为 1")

    def _task2_cycles(self, dataset):
        """Read initialization settings; existing snapshots never consult them."""
        config = read_json(self.task2_config_path) if self.task2_config_path.exists() else {}
        fields = {"default_cycles", "dataset_cycles"}
        if not isinstance(config, dict) or set(config) - fields:
            raise ValueError("task2_config.json 仅支持 default_cycles 和 dataset_cycles；请将旧总组数配置改为循环次数")
        overrides = config.get("dataset_cycles", {})
        if (not isinstance(overrides, dict)
                or any(not isinstance(name, str) or not name.strip() for name in overrides)):
            raise ValueError("task2_config.json 的 dataset_cycles 必须是数据集名称到循环次数的映射")
        default = config.get("default_cycles", 1)
        if any(type(value) is not int or value <= 0
               for value in [default, *overrides.values()]):
            raise ValueError("任务二循环次数必须是正整数")
        return overrides.get(dataset, default)

    def _task2_group_count(self, dataset, sample_count):
        return 3 * sample_count * self._task2_cycles(dataset)

    @staticmethod
    def _check_method_mapping(dataset, image, mapping, methods):
        labels = {f"res{index:02d}" for index in range(1, len(methods) + 1)}
        if (not isinstance(mapping, dict) or set(mapping) != set(methods)
                or any(not isinstance(value, str) for value in mapping.values())
                or set(mapping.values()) != labels):
            raise ValueError(f"{dataset}/{image} 的任务一匿名映射与当前方法目录不一致")

    def _task1_mapping(self, dataset, methods, images):
        path = self.map_dir / f"{dataset}.json"
        if not path.exists():
            raise ValueError(f"{dataset} 缺少任务一初始化映射，请重新启动服务")
        mappings = read_json(path)
        if not isinstance(mappings, dict):
            raise ValueError(f"任务一映射文件格式错误: {path}")
        for image in images:
            self._check_method_mapping(dataset, image, mappings.get(image), methods)
        return mappings

    def initialize(self):
        """Initialize gates and task-one mappings, preserving every existing order."""
        datasets = self.list_datasets()
        with file_lock(str(self.gate_path) + ".lock", exclusive=True):
            gates = self._gates_unlocked()
            changed = not self.gate_path.exists()
            for dataset in datasets:
                if dataset not in gates:
                    gates[dataset] = 0
                    changed = True
            if changed:
                atomic_write_json(self.gate_path, gates)
        reports = []
        for dataset in datasets:
            with self._dataset_lock(dataset, exclusive=True):
                methods, _, _, images = self._assets(dataset)
                if not methods:
                    reports.append(f"{dataset}: 0 个方法，跳过")
                    continue
                path = self.map_dir / f"{dataset}.json"
                mappings = read_json(path) if path.exists() else {}
                if not isinstance(mappings, dict):
                    raise ValueError(f"任务一映射文件格式错误: {path}")
                added = 0
                for image in images:
                    if image in mappings:
                        self._check_method_mapping(dataset, image, mappings[image], methods)
                    else:
                        shuffled = list(methods)
                        random.Random(f"{dataset}:{image}").shuffle(shuffled)
                        mappings[image] = {method: f"res{index:02d}" for index, method in enumerate(shuffled, 1)}
                        added += 1
                if added or not path.exists():
                    atomic_write_json(path, mappings)
                reports.append(f"{dataset}: {len(methods)} 个方法，{len(images)} 张图片，新增 {added} 条映射")
        return reports

    def _result_path(self, username, dataset, task):
        username = validate_username(username)
        self._dataset(dataset)
        self._task(task)
        return self.results_dir / dataset / task / f"{username}_eval.json"

    @staticmethod
    def _new_result(username, dataset, task, generation=None):
        return {"schema_version": 1, "label_volunteer_name": username,
                "dataset": dataset, "task": task, "generation": generation, "label_info": []}

    def _read_result_unlocked(self, username, dataset, task, generation=None):
        path = self._result_path(username, dataset, task)
        if not path.exists():
            return self._new_result(username, dataset, task, generation)
        data = read_json(path)
        if not isinstance(data, dict) or data.get("label_volunteer_name") != username:
            raise ValueError(f"标注文件中的账号身份不匹配: {path}")
        if data.get("schema_version") != 1 or data.get("dataset") != dataset or data.get("task") != task:
            raise ValueError(f"标注文件的任务或数据集不匹配: {path}")
        if data.get("generation") != generation:
            raise ValueError("任务二标注属于另一份初始化映射，请联系管理员检查数据")
        self._entries(data)
        return data

    @staticmethod
    def _entries(data):
        if not isinstance(data.get("label_info"), list):
            raise ValueError("label_info 必须是列表")
        entries = {}
        for entry in data["label_info"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("img_name"), str):
                raise ValueError("标注记录缺少 img_name")
            if entry["img_name"] in entries:
                raise ValueError(f"标注中存在重复图片: {entry['img_name']}")
            entries[entry["img_name"]] = entry
        return entries

    def load_results(self, username, dataset, task):
        username = validate_username(username)
        self._dataset(dataset)
        self._task(task)
        with self._dataset_lock(dataset):
            generation = None
            if task == "task2":
                self._require_task2(dataset)
                generation = self._snapshot_unlocked(dataset)[0]["generation"]
            path = self._result_path(username, dataset, task)
            with file_lock(str(path) + ".lock", exclusive=False):
                return self._read_result_unlocked(username, dataset, task, generation)

    @staticmethod
    def _validation(data, username, dataset, task, images, mappings, generation):
        try:
            if not isinstance(data, dict) or data.get("label_volunteer_name") != username:
                raise ValueError("文件账号与文件名不一致")
            if data.get("schema_version") != 1 or data.get("dataset") != dataset or data.get("task") != task:
                raise ValueError("schema、任务或数据集字段不一致")
            if data.get("generation") != generation:
                raise ValueError("初始化映射版本不一致")
            entries = AnnotationService._entries(data)
            if set(entries) != set(images):
                raise ValueError(f"未完整覆盖数据集：需要 {len(images)} 条记录，当前 {len(entries)} 条")
            for image, entry in entries.items():
                if entry.get("method_mapping") != mappings[image]:
                    raise ValueError(f"{image} 的匿名映射与共享映射不一致")
                best = entry.get("best")
                if task == "task1":
                    if not isinstance(best, str) or best not in mappings[image]:
                        raise ValueError(f"{image} 缺少合法的最优方法选择")
                elif not isinstance(best, dict) or best not in mappings[image].values():
                    raise ValueError(f"{image} 缺少合法的原始-增强图像对选择")
            if not images:
                raise ValueError("数据集没有可标注图片")
            return {"complete": True, "reason": "", "entries": entries}
        except (ValueError, KeyError, TypeError) as error:
            return {"complete": False, "reason": str(error), "entries": {}}

    def validate_result(self, username, dataset, task, data=None):
        """Read-only complete-result validation; never initializes task two."""
        username = validate_username(username)
        self._dataset(dataset)
        self._task(task)
        with self._dataset_lock(dataset):
            methods, _, _, images = self._assets(dataset)
            generation = None
            if task == "task1":
                mappings = self._task1_mapping(dataset, methods, images)
            else:
                self._require_task2(dataset)
                scene, method_map = self._snapshot_unlocked(dataset)
                images = scene["groups"]
                mappings = method_map["mappings"]
                generation = scene["generation"]
            if data is None:
                path = self._result_path(username, dataset, task)
                with file_lock(str(path) + ".lock", exclusive=False):
                    try:
                        data = self._read_result_unlocked(username, dataset, task, generation)
                    except (ValueError, OSError) as error:
                        return {"complete": False, "reason": str(error), "entries": {}}
            return self._validation(data, username, dataset, task, images, mappings, generation)

    @staticmethod
    def _derive_task2_mappings(scene):
        mappings = {}
        for group_id, group in scene["groups"].items():
            shuffled = list(group)
            random.Random(f"task2-labels:{scene['dataset']}:{group_id}:{','.join(sorted(group))}").shuffle(shuffled)
            mappings[group_id] = {
                f"res{index:02d}": {"img_name": image, "method": scene["group_methods"][group_id][image]}
                for index, image in enumerate(shuffled, 1)
            }
        return mappings

    @staticmethod
    def _generation(scene):
        payload = {key: value for key, value in scene.items() if key != "generation"}
        payload["res_mappings"] = AnnotationService._derive_task2_mappings(scene)
        return hashlib.sha256(canonical_bytes(payload)).hexdigest()

    def _check_scene(self, dataset, scene):
        methods, _, _, images = self._assets(dataset)
        if len(images) < MAX_RESULTS:
            raise ValueError(f"任务二需要至少 {MAX_RESULTS} 个完整场景，{dataset} 仅有 {len(images)} 个")
        if len(methods) < 2:
            raise ValueError("任务二的 B 组需要非最佳候选，数据集必须至少有两个增强方法")
        if (not isinstance(scene, dict) or type(scene.get("schema_version")) is not int
                or scene["schema_version"] not in {3, 4}
                or scene.get("dataset") != dataset or scene.get("task") != "task2"):
            raise ValueError("任务二场景映射必须使用 A/B1/B2 格式（schema_version=3 或 4），请重新初始化旧任务二")
        winners, groups = scene.get("winners"), scene.get("groups")
        if not isinstance(winners, dict) or not isinstance(groups, dict) or set(winners) != set(images):
            raise ValueError("数据集场景列表已改变或任务二映射不完整，请联系管理员检查")
        cycles, count = scene.get("cycles"), scene.get("group_count")
        if type(cycles) is not int or cycles <= 0:
            raise ValueError("任务二 cycles 必须是正整数")
        if (type(count) is not int or count != 3 * len(images) * cycles
                or len(groups) != count):
            raise ValueError("任务二 group_count 必须等于 3 × 场景数 × 循环次数")
        expected_ids = {f"group_{index:06d}" for index in range(1, count + 1)}
        anchors = scene.get("anchors")
        group_methods, metadata = scene.get("group_methods"), scene.get("group_metadata")
        if (set(groups) != expected_ids or not isinstance(anchors, dict)
                or set(anchors) != set(groups)
                or any(not isinstance(anchor, str) or anchor not in images
                       for anchor in anchors.values())):
            raise ValueError("任务二分组编号或 anchors 锚点映射不完整或无效")
        if (not isinstance(group_methods, dict) or set(group_methods) != set(groups)
                or not isinstance(metadata, dict) or set(metadata) != set(groups)):
            raise ValueError("任务二 group_methods 或 group_metadata 不完整")
        for image, winner in winners.items():
            if not isinstance(winner, dict) or winner.get("method") not in methods:
                raise ValueError(f"{image} 的冻结最优方法不存在")
            votes = winner.get("votes")
            if not isinstance(votes, dict) or set(votes) != set(methods) or any(type(vote) is not int or vote < 0 for vote in votes.values()):
                raise ValueError(f"{image} 的票数记录无效")
            highest = max(votes.values())
            top = sorted(method for method, count in votes.items() if count == highest)
            if highest <= 0 or winner.get("top_methods") != top or winner.get("winning_votes") != highest or winner["method"] not in top:
                raise ValueError(f"{image} 的最优方法与票数不一致")
        bundles = {}
        for group_id, group in groups.items():
            anchor = anchors[group_id]
            if not isinstance(group, list) or len(group) != MAX_RESULTS or any(not isinstance(image, str) for image in group):
                raise ValueError(f"{group_id} 的跨场景分组必须包含 10 个场景")
            if len(set(group)) != MAX_RESULTS or anchor not in group or not set(group).issubset(images):
                raise ValueError(f"{group_id} 的跨场景分组有重复、缺少锚点场景或包含未知场景")
            info, selected = metadata[group_id], group_methods[group_id]
            if (not isinstance(info, dict) or set(info) != {"bundle_id", "cycle", "type"}
                    or not isinstance(info["bundle_id"], str)
                    or type(info["cycle"]) is not int or not 1 <= info["cycle"] <= cycles
                    or info["type"] not in ("A", "B1", "B2")):
                raise ValueError(f"{group_id} 的 group_metadata 类型或循环信息无效")
            if (not isinstance(selected, dict) or set(selected) != set(group)
                    or any(not isinstance(method, str) or method not in methods
                           for method in selected.values())):
                raise ValueError(f"{group_id} 的 group_methods 必须为组内每个场景指定合法方法")
            for image, method in selected.items():
                best = winners[image]["method"]
                # Schema 3 snapshots are immutable historical experiments whose
                # B1 groups contain no winners. Only newly generated schema 4
                # bundles put one winner at B1's anchor scene.
                use_best = info["type"] == "A" or (
                    scene["schema_version"] == 4 and info["type"] == "B1" and image == anchor
                )
                if (method == best) != use_best:
                    rule = ("A 全最佳、B1 仅锚点最佳、B2 全非最佳"
                            if scene["schema_version"] == 4 else "A 全最佳、B1/B2 全非最佳")
                    raise ValueError(f"{group_id}/{image} 的方法不符合 {rule} 的集合规则")
            siblings = bundles.setdefault(info["bundle_id"], {})
            if info["type"] in siblings:
                raise ValueError("同一个十场景组合中不能重复 A、B1 或 B2 类型")
            siblings[info["type"]] = group_id
        expected_bundles = {f"bundle_{index:06d}" for index in range(1, len(images) * cycles + 1)}
        if set(bundles) != expected_bundles:
            raise ValueError("任务二十场景组合编号不完整或不连续")
        cycle_anchors = {cycle: [] for cycle in range(1, cycles + 1)}
        for siblings in bundles.values():
            if set(siblings) != {"A", "B1", "B2"}:
                raise ValueError("每个十场景组合必须包含 A、B1、B2 三组")
            reference = siblings["A"]
            anchor, cycle = anchors[reference], metadata[reference]["cycle"]
            if any(set(groups[group_id]) != set(groups[reference])
                   or anchors[group_id] != anchor or metadata[group_id]["cycle"] != cycle
                   for group_id in siblings.values()):
                raise ValueError("同一个组合的 A、B1、B2 必须共用十个场景、锚点和循环")
            cycle_anchors[cycle].append(anchor)
        if any(len(anchors_in_cycle) != len(images) or set(anchors_in_cycle) != set(images)
               for anchors_in_cycle in cycle_anchors.values()):
            raise ValueError("任务二每次循环必须让每个场景恰好做一次锚点")
        if scene.get("generation") != self._generation(scene):
            raise ValueError("任务二场景映射摘要不一致，请勿直接修改已初始化映射")
        return scene

    def _snapshot_unlocked(self, dataset):
        scene_path = self.scene_dir / f"{dataset}.json"
        method_path = self.task2_map_dir / f"{dataset}.json"
        if not scene_path.exists() or not method_path.exists():
            raise ValueError("任务二共享映射尚未初始化，请从标注界面选择任务二")
        scene = self._check_scene(dataset, read_json(scene_path))
        method_map = read_json(method_path)
        expected = {"schema_version": scene["schema_version"], "dataset": dataset, "task": "task2",
                    "generation": scene["generation"], "mappings": self._derive_task2_mappings(scene)}
        if method_map != expected:
            raise ValueError("任务二匿名映射与冻结场景映射不一致，请联系管理员检查")
        return scene, method_map

    def snapshot(self, dataset):
        """Read and validate both existing task-two initialization files."""
        self._dataset(dataset)
        with self._dataset_lock(dataset):
            self._require_task2(dataset)
            return self._snapshot_unlocked(dataset)

    def _tally_task1(self, dataset, methods, images, mappings):
        votes = {image: {method: 0 for method in methods} for image in images}
        audit = {"included_users": [], "excluded_users": {}, "source_hashes": {},
                 "tie_policy": "deterministic_random", "total_complete_users": 0}
        result_dir = self.results_dir / dataset / "task1"
        paths = sorted(result_dir.glob("*_eval.json")) if result_dir.is_dir() else []
        for path in paths:
            username = path.name[:-len("_eval.json")]
            try:
                validate_username(username)
                with file_lock(str(path) + ".lock", exclusive=False):
                    raw = path.read_bytes()
                    data = json.loads(raw)
                validation = self._validation(data, username, dataset, "task1", images, mappings, None)
                if not validation["complete"]:
                    audit["excluded_users"][username] = validation["reason"]
                    continue
                audit["included_users"].append(username)
                audit["source_hashes"][username] = hashlib.sha256(raw).hexdigest()
                for image, entry in validation["entries"].items():
                    votes[image][entry["best"]] += 1
            except (ValueError, OSError, UnicodeDecodeError) as error:
                audit["excluded_users"][username] = str(error)
        audit["total_complete_users"] = len(audit["included_users"])
        if not audit["included_users"]:
            raise ValueError("没有完整且合法的任务一标注，不能生成任务二；请先完成任务一")
        winners = {}
        for image, counts in votes.items():
            maximum = max(counts.values())
            top = sorted(method for method, count in counts.items() if count == maximum)
            selected = random.Random(f"task2-tie:{dataset}:{image}:{','.join(top)}").choice(top)
            winners[image] = {"method": selected, "votes": counts, "top_methods": top, "winning_votes": maximum}
        return winners, audit

    def prepare_task2(self, dataset):
        """Freeze votes and shared groups once, recovering a partial write safely."""
        self._dataset(dataset)
        with self._dataset_lock(dataset, exclusive=True):
            self._require_task2(dataset)
            methods, _, _, images = self._assets(dataset)
            if len(images) < MAX_RESULTS:
                raise ValueError(f"任务二需要至少 {MAX_RESULTS} 个完整场景，{dataset} 仅有 {len(images)} 个")
            scene_path = self.scene_dir / f"{dataset}.json"
            method_path = self.task2_map_dir / f"{dataset}.json"
            if scene_path.exists():
                scene = self._check_scene(dataset, read_json(scene_path))
                if method_path.exists():
                    return self._snapshot_unlocked(dataset)
            else:
                if method_path.exists():
                    raise ValueError("任务二只有匿名映射而缺少场景映射，不能安全恢复，请联系管理员")
                if len(methods) < 2:
                    raise ValueError("任务二的 B 组需要非最佳候选，数据集必须至少有两个增强方法")
                cycles = self._task2_cycles(dataset)
                mappings = self._task1_mapping(dataset, methods, images)
                winners, audit = self._tally_task1(dataset, methods, images, mappings)
                image_names = list(images)
                inventory_hash = hashlib.sha256(canonical_bytes(image_names)).hexdigest()
                others = {image: [method for method in methods if method != winners[image]["method"]]
                          for image in image_names}
                groups, anchors, group_methods, metadata = {}, {}, {}, {}
                for round_index in range(cycles):
                    anchor_indices = random.Random(
                        f"task2-anchors:{dataset}:{inventory_hash}:{round_index}"
                    ).sample(range(len(image_names)), len(image_names))
                    for anchor_index in anchor_indices:
                        anchor = image_names[anchor_index]
                        positions = random.Random(
                            f"task2-scenes:{dataset}:{anchor}:{inventory_hash}:{round_index}"
                        ).sample(range(len(image_names) - 1), MAX_RESULTS - 1)
                        selected = [image_names[index + (index >= anchor_index)] for index in positions]
                        group = [anchor, *selected]
                        bundle_id = f"bundle_{len(groups) // 3 + 1:06d}"
                        for group_type in ("A", "B1", "B2"):
                            group_id = f"group_{len(groups) + 1:06d}"
                            groups[group_id] = list(group)
                            anchors[group_id] = anchor
                            metadata[group_id] = {"bundle_id": bundle_id,
                                                  "cycle": round_index + 1, "type": group_type}
                            group_methods[group_id] = {
                                image: (
                                    winners[image]["method"]
                                    if group_type == "A" or (group_type == "B1" and image == anchor)
                                    else random.Random(
                                        f"task2-b-method:{dataset}:{bundle_id}:{group_type}:{image}:{inventory_hash}"
                                    ).choice(others[image])
                                ) for image in group
                            }
                scene = {"schema_version": 4, "dataset": dataset, "task": "task2",
                         "cycles": cycles, "group_count": len(groups), "anchors": anchors,
                         "winners": winners, "groups": groups, "group_methods": group_methods,
                         "group_metadata": metadata, "vote_audit": audit}
                scene["generation"] = self._generation(scene)
                # The scene file contains enough information to recover the second
                # file after interruption without another vote tally or random draw.
                atomic_write_json(scene_path, scene)
            method_map = {"schema_version": scene["schema_version"], "dataset": dataset, "task": "task2",
                          "generation": scene["generation"], "mappings": self._derive_task2_mappings(scene)}
            atomic_write_json(method_path, method_map)
            return scene, method_map

    def _choices_unlocked(self, dataset, task):
        methods, originals, enhanced, images = self._assets(dataset)
        if not images:
            raise ValueError(f"{dataset} 没有原图与所有方法结果齐全的可标注场景")
        generation = None
        if task == "task1":
            mappings = self._task1_mapping(dataset, methods, images)
            pairs = {image: {label: {"img_name": image, "method": method}
                             for method, label in mappings[image].items()} for image in images}
        else:
            self._require_task2(dataset)
            scene, method_map = self._snapshot_unlocked(dataset)
            pairs = method_map["mappings"]
            mappings = pairs
            generation = scene["generation"]
        choices = {}
        for item, labels in pairs.items():
            choices[item] = {}
            for label, pair in sorted(labels.items()):
                stem = images[pair["img_name"]]
                choices[item][label] = {**pair, "raw_path": originals[stem],
                                        "enhanced_path": enhanced[pair["method"]][stem]}
        return list(pairs), choices, mappings, generation

    @staticmethod
    def _entry_complete(entry, mapping, task):
        if not entry or entry.get("method_mapping") != mapping:
            return False
        best = entry.get("best")
        return best in mapping if task == "task1" and isinstance(best, str) else task == "task2" and isinstance(best, dict) and best in mapping.values()

    def build_state(self, username, dataset, task="task1"):
        username = validate_username(username)
        self._dataset(dataset)
        self._task(task)
        if task == "task2":
            self.prepare_task2(dataset)
        with self._dataset_lock(dataset):
            items, choices, mappings, generation = self._choices_unlocked(dataset, task)
            path = self._result_path(username, dataset, task)
            with file_lock(str(path) + ".lock", exclusive=False):
                entries = self._entries(self._read_result_unlocked(username, dataset, task, generation))
            index = next((index for index, item in enumerate(items)
                          if not self._entry_complete(entries.get(item), mappings[item], task)), 0)
            return {"name": username, "dataset": dataset, "task": task, "items": items,
                    "idx": index, "entries": entries, "choices": choices, "generation": generation}

    def save_selection(self, state, res_label):
        """Persist only this item, after checking current gates and shared maps."""
        if not isinstance(state, dict):
            raise ValueError("标注会话无效，请重新加载")
        username = validate_username(state.get("name"))
        dataset = self._dataset(state.get("dataset"))
        task = self._task(state.get("task"))
        with self._dataset_lock(dataset):
            if task == "task1" and self.task1_complete(dataset):
                raise ValueError("任务一已完成并冻结，当前只允许复查；如需修改，请管理员先将标签设为 0")
            if task == "task2":
                self._require_task2(dataset)
            items, choices, mappings, generation = self._choices_unlocked(dataset, task)
            if state.get("generation") != generation or state.get("items") != items:
                raise ValueError("数据集或初始化映射已改变，请重新加载标注任务")
            index = state.get("idx")
            if type(index) is not int or not 0 <= index < len(items):
                raise ValueError("当前标注位置无效，请重新加载")
            item = items[index]
            if state.get("choices", {}).get(item) != choices[item]:
                raise ValueError("当前图片的匿名映射已改变，请重新加载")
            if res_label not in choices[item]:
                raise ValueError("请从当前图片显示的 res 候选中选择最佳结果")
            selected = choices[item][res_label]
            best = selected["method"] if task == "task1" else {"img_name": selected["img_name"], "method": selected["method"]}
            entry = {"img_name": item, "method_mapping": copy.deepcopy(mappings[item]), "best": best}
            path = self._result_path(username, dataset, task)
            with file_lock(str(path) + ".lock", exclusive=True):
                data = self._read_result_unlocked(username, dataset, task, generation)
                entries = self._entries(data)
                entries[item] = entry
                data["label_info"] = [entries[name] for name in items if name in entries]
                atomic_write_json(path, data)
            updated = copy.deepcopy(state)
            updated["entries"] = entries
            return updated
