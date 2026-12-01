#!/usr/bin/env python3
"""Prepare existing annotation tasks' display images without starting Gradio."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import sys
import time

from annotation_core import AnnotationService
from image_cache import PAIR_IMAGE_SIDE, TASK1_IMAGE_SIDE, cache_path, display_copy


def _jobs(service, dataset, task):
    """Validate existing shared files and collect each actual display variant once."""
    service._dataset(dataset)
    jobs = {}
    skipped = []

    def add(source, label=None, size=None):
        job = (str(Path(source).resolve()), label, size)
        jobs.setdefault(job, None)

    with service._dataset_lock(dataset):
        methods, originals, enhanced, images = service._assets(dataset)
        if task in {"task1", "all"}:
            mappings = service._task1_mapping(dataset, methods, images)
            for image, stem in images.items():
                add(originals[stem])
                for method, label in mappings[image].items():
                    add(enhanced[method][stem], label, TASK1_IMAGE_SIDE)
        if task in {"task2", "all"}:
            scene_exists = (service.scene_dir / f"{dataset}.json").exists()
            mapping_exists = (service.task2_map_dir / f"{dataset}.json").exists()
            if not scene_exists and not mapping_exists:
                if task == "task2":
                    raise ValueError("任务二共享映射尚未初始化，不能预处理任务二图片")
                skipped.append("task2")
            else:
                # A single existing file is an incomplete snapshot, never a cue
                # to regenerate either file. Cache preparation ignores the gate.
                if scene_exists != mapping_exists:
                    raise ValueError("任务二共享映射只有一个文件，请检查两份映射是否完整")
                _, method_map = service._snapshot_unlocked(dataset)
                for group in method_map["mappings"].values():
                    for pair in group.values():
                        stem = images[pair["img_name"]]
                        add(originals[stem], size=PAIR_IMAGE_SIDE)
                        add(enhanced[pair["method"]][stem], size=PAIR_IMAGE_SIDE)
    return list(jobs), skipped


def prepare_cache(service, dataset, task="all", workers=4, cache_dir=None,
                  progress=None):
    """Prepare a dataset's unique variants; progress receives a statistics dict.

    Existing cache files are used without decoding. Per-image failures are
    reported and do not stop other jobs; invalid shared mapping files raise.
    No task initialization, vote tally, account access, or JSON write occurs.
    """
    if task not in {"task1", "task2", "all"}:
        raise ValueError("task 必须为 task1、task2 或 all")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers 必须是 1 到 16 之间的整数")
    cache_dir = Path(cache_dir) if cache_dir is not None else (
        service.app_dir / "runtime" / "image_cache")
    jobs, skipped = _jobs(service, dataset, task)
    report = {"dataset": dataset, "task": task, "cache_dir": str(cache_dir),
              "total": len(jobs), "existing": 0, "generated": 0, "failed": 0,
              "failures": [], "skipped_tasks": skipped, "completed": 0}

    def emit_progress():
        if progress:
            progress({**report, "failures": list(report["failures"])})

    def run(job):
        source, label, size = job
        try:
            path = cache_path(source, label, size=size, cache_dir=cache_dir)
            if path.exists():
                return "existing", None
            display_copy(source, label, size=size, cache_dir=cache_dir)
            return "generated", None
        except Exception as error:
            return "failed", {"source": source, "label": label, "size": size,
                              "error": f"{type(error).__name__}: {error}"}

    emit_progress()
    iterator = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        for _ in range(min(len(jobs), workers * 2)):
            pending.add(executor.submit(run, next(iterator)))
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                kind, failure = future.result()
                report[kind] += 1
                report["completed"] += 1
                if failure:
                    report["failures"].append(failure)
                emit_progress()
                try:
                    pending.add(executor.submit(run, next(iterator)))
                except StopIteration:
                    pass
    return report


def _worker_count(value):
    try:
        workers = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("并发数必须是整数") from error
    if not 1 <= workers <= 16:
        raise argparse.ArgumentTypeError("并发数必须在 1 到 16 之间")
    return workers


def _cli_progress(dataset):
    last_time = time.monotonic()
    last_count = -1

    def output(report):
        nonlocal last_time, last_count
        count = report["completed"]
        now = time.monotonic()
        if count == 0 or count == report["total"] or count - last_count >= 100 or now - last_time >= 2:
            print(f"[{dataset}] {count}/{report['total']}，已有 {report['existing']}，"
                  f"新生成 {report['generated']}，失败 {report['failed']}", flush=True)
            last_time, last_count = now, count
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="预处理标注展示图片，不启动服务或修改映射")
    parser.add_argument("--dataset", action="append", help="数据集，可重复；默认处理已有任务一映射的数据集")
    parser.add_argument("--task", choices=("task1", "task2", "all"), default="all")
    parser.add_argument("--workers", type=_worker_count, default=4)
    parser.add_argument("--app-dir", type=Path)
    parser.add_argument("--datasets-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    service = AnnotationService(args.app_dir, args.datasets_root)
    datasets = list(dict.fromkeys(args.dataset)) if args.dataset else sorted(
        path.stem for path in service.map_dir.glob("*.json") if path.is_file())
    if not datasets:
        print("[错误] 没有现有任务一映射可处理，请先初始化对应数据集。", file=sys.stderr)
        return 1
    failed = False
    for dataset in datasets:
        try:
            report = prepare_cache(service, dataset, task=args.task,
                                   workers=args.workers, cache_dir=args.cache_dir,
                                   progress=_cli_progress(dataset))
        except (OSError, ValueError) as error:
            print(f"[错误] {dataset}: {error}", file=sys.stderr)
            failed = True
            continue
        if report["skipped_tasks"]:
            print(f"[{dataset}] 任务二尚未初始化，已跳过任务二。", flush=True)
        for failure in report["failures"]:
            print(f"[失败] {failure['source']}，label={failure['label']!r}，"
                  f"size={failure['size']!r}: {failure['error']}", file=sys.stderr)
        failed |= report["failed"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
