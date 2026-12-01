"""Validate per-metric/per-method CSV caches without loading source pixels."""
import csv
import hashlib
import json
import math
import os
import tempfile

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
CACHE_VERSION = 1


def image_key(filename):
    """Use a common image identifier for input/a.jpg and enhanced/a.png."""
    return os.path.splitext(os.path.basename(filename))[0] + ".png"


def finite_value(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def directory_stamp(directory):
    records = []
    if directory and os.path.isfile(directory):
        stat = os.stat(directory)
        records.append((os.path.basename(directory), stat.st_size, stat.st_mtime_ns))
    elif directory and os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if name.lower().endswith(IMAGE_EXTS) and os.path.isfile(path):
                stat = os.stat(path)
                records.append((name, stat.st_size, stat.st_mtime_ns))
    payload = json.dumps([os.path.realpath(directory or ""), records],
                         ensure_ascii=False, separators=(",", ":"))
    return {
        "digest": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "newest_ns": max((row[2] for row in records), default=0),
        "count": len(records),
    }


def _file_stamp(path):
    if not path or not os.path.exists(path):
        return None
    stat = os.stat(path)
    return [os.path.realpath(path), stat.st_size, stat.st_mtime_ns]


def metric_signature(cfg, source_stamp, input_stamp, gt_stamp,
                     metric_size, staged_size, original=False):
    """Only include preprocessing that actually affects this metric/source."""
    return {
        "version": CACHE_VERSION,
        "source": source_stamp["digest"],
        "input": input_stamp["digest"],
        "gt": gt_stamp["digest"] if cfg.get("requires_gt") else None,
        "metric_size": metric_size if cfg.get("supports_metric_size") else None,
        "staged_size": staged_size,
        "original": original,
        "config": {key: value for key, value in cfg.items() if key != "available"},
        "adapter": _file_stamp(cfg.get("script")),
        "common": _file_stamp(os.path.join(os.path.dirname(__file__), "common.py")),
        "dependencies": [_file_stamp(path) for path in cfg.get("required_paths", [])],
    }


def load_cache_manifest(metrics_dir):
    path = os.path.join(metrics_dir, "metric_cache.json")
    if not os.path.exists(path):
        return {"version": CACHE_VERSION, "entries": {}}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if (data.get("version") != CACHE_VERSION
                or not isinstance(data.get("entries"), dict)
                or any(not isinstance(value, dict) for value in data["entries"].values())
                or not isinstance(data.get("legacy_csv_times", {}), dict)
                or any(not isinstance(value, int) for value in data.get("legacy_csv_times", {}).values())):
            raise ValueError("unsupported cache manifest")
        return data
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"[指标缓存] 元数据不可读，将重新计算：{exc}", flush=True)
        return {"version": CACHE_VERSION, "entries": {}, "allow_legacy": False}


def save_cache_manifest(metrics_dir, manifest):
    os.makedirs(metrics_dir, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".metric_cache_", suffix=".json",
                                            dir=metrics_dir)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, os.path.join(metrics_dir, "metric_cache.json"))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_metric_matrix(path):
    """Return model -> {canonical image: finite value}; ambiguous rows are invalid."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            if not header or header[0] != "image" or len(header) != len(set(header)):
                return {}
            values = {model: {} for model in header[1:]}
            seen = set()
            for row in reader:
                if not row or row[0] == "MEAN":
                    continue
                key = image_key(row[0])
                if key in seen:
                    return {}  # e.g. both a.jpg and a.png in a historical matrix
                seen.add(key)
                for model, value in zip(header[1:], row[1:]):
                    if finite_value(value):
                        values[model][key] = value
            return values
    except (OSError, UnicodeError, csv.Error):
        return {}


def cached_metric_values(values, model, expected, entry, signature,
                         allow_legacy=False):
    column = values.get(model, {})
    if not expected or set(column) != set(expected):
        return None, "缺少完整有效的逐图分数"
    if entry is not None:
        if isinstance(entry, dict) and entry.get("signature") == signature:
            return column, "来源和参数一致"
        return None, "来源、参数已变化或上次计算未完成"
    if allow_legacy:
        return column, "旧 CSV（无来源元数据，来源未验证，按默认尺寸兼容复用）"
    return None, "旧 CSV 缺少当前参数的来源记录"
