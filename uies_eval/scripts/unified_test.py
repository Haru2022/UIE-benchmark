"""统一测试接口 v2：数据集驱动（uies_eval/datasets/<数据集>/{input,GT,res}）

数据集模式（主用法）：
  python unified_test.py --dataset Seahi_xc --methods sdarnet,ssuie \
      --metrics uiqm,uciqe --gpu 6
    - 输入自动取 uies_eval/datasets/Seahi_xc/input/，GT 自动取 GT/（若存在）
    - 增强结果只保存到 uies_eval/datasets/Seahi_xc/res/imgs/<方法>/
    - 指标结果保存到 res/metrics/<指标>.csv（图 × 方法矩阵，增量更新）
    - 汇总结果保存到 res/metrics/summary.csv；中间文件在 /data 临时目录中计算后清理
    - 默认同时评测原图（original），复用完整兼容的已有指标；只补算缺失的指标×方法
    - --no_evaluate_original 关闭原图评测；--no_reuse_metrics 强制重算所选组合

「已有结果」模式：
  python unified_test.py --dataset UIEB --methods mmle,sdarnet --use_existing \
      --external_results "mmle:/path/to/mmle_results"
    - 勾选 --use_existing：普通方法优先读取数据集 res/imgs/<方法>/；external 方法
      优先读取 uies_eval/methods/<方法>/res/imgs/<数据集>/，缺失时回退到数据集
      res/imgs/<方法>/；两个目录都没有图片时才执行注册 infer。
    - --external_results "mmle:path1;cclnet:path2" 始终优先；导入后同步归档到
      数据集 res/imgs/<方法>/。未勾选 --use_existing 且无外部结果时，MMLE 执行
      infer_mmle.py 空占位，成功结束但不产生图片和指标。

自定义输入模式（旧行为，不触碰数据集 res 库）：
  python unified_test.py --input /path/to/imgs --methods sdarnet ...

数据集结果结构：
  uies_eval/datasets/<数据集>/res/
  ├── imgs/<方法>/          # 各方法增强/引入的结果
  └── metrics/
      ├── <指标>.csv        # 图 × 方法矩阵
      └── summary.csv       # 汇总（方法 × 指标 MEAN）

自定义输入模式仍使用 --save_root 保存独立结果；Web UI 只使用数据集模式。

说明：MMLE 为本地 MATLAB 方案；可用 --external_results 引入结果，否则执行空占位。
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
UE = os.path.dirname(SCRIPTS)
BASE = os.path.dirname(UE)
sys.dont_write_bytecode = True
sys.path.insert(0, BASE)
from project_runtime import ENV_ROOT, TMP_ROOT, configure_runtime

configure_runtime()
ENV_BIN = os.path.join(ENV_ROOT, "{env}", "bin")
UE_DATASETS = os.path.join(UE, "datasets")
UE_METRICS = os.path.join(UE, "metrics")
UE_METHODS = os.path.join(UE, "methods")
METHOD_DIR = os.path.join(SCRIPTS, "method")
METRIC_DIR = os.path.join(SCRIPTS, "metric")

from metric.runner import discover_metrics as registry_metric_names
from metric.runner import load_registry as load_metric_registry
from metric.runner import run_metrics
from metric.cache import (
    cached_metric_values, directory_stamp, finite_value, image_key,
    load_cache_manifest, metric_signature, read_metric_matrix, save_cache_manifest,
)

ORIGINAL_MODEL = "original"


def method_res_imgs(method, dataset):
    """方法仓库内的结果库：uies_eval/methods/<方法>/res/imgs/<数据集>/
    外部结果映射引入的图片复制到这里；无映射时默认直接读取该目录"""
    return os.path.join(UE_METHODS, method, "res", "imgs", dataset)


def copy_to_method_res(src_dir, dst_dir):
    """把外部结果目录的图片复制（非硬链接）进方法结果库，整目录替换。返回张数"""
    image_keys(collect_images(src_dir))
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for f in os.listdir(src_dir):
        p = os.path.join(src_dir, f)
        if os.path.isfile(p) and f.lower().endswith(IMG_EXT):
            shutil.copy2(p, os.path.join(dst_dir, f))
            n += 1
    return n

DEFAULT_ENV = "p2uie"   # 自动注册的新方法默认用该 conda 环境
METHODS_JSON = os.path.join(METHOD_DIR, "methods.json")

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def discover_models():
    """增强方法注册表（可扩展）：methods.json 显式配置 + 自动扫描 infer_*.py。

    新增增强方法的两种方式：
    1. 零配置：把 infer_<名字>.py 放进 uies_eval/scripts/method/ 即自动注册
       （默认 env=p2uie、PYTHONPATH=BASE，适合依赖通用的方法）；
    2. 定制：在 methods.json 加一条 {"<名字>": {"env", "script", "workdir"}}
       覆盖默认（workdir 相对 BASE）。
    返回 (MODELS dict, 自动注册的方法名列表)。"""
    reg = {}
    if os.path.exists(METHODS_JSON):
        try:
            with open(METHODS_JSON, encoding="utf-8") as f:
                for name, cfg in json.load(f).items():
                    reg[name] = dict(
                        runner=cfg.get("runner", "conda"),
                        env=cfg.get("env", DEFAULT_ENV),
                        script=os.path.join(METHOD_DIR, cfg.get("script", f"infer_{name}.py")),
                        workdir=os.path.join(BASE, cfg.get("workdir", "")),
                        mode=cfg.get("mode", "infer"),
                        allow_empty_output=bool(cfg.get("allow_empty_output", False)),
                    )
        except Exception as e:
            print(f"[警告] methods.json 解析失败({e})，仅用自动扫描注册方法", flush=True)
    auto = []
    def _stem(path):
        s = os.path.splitext(os.path.basename(path))[0]
        return s[len("infer_"):] if s.startswith("infer_") else s
    covered = set(reg) | {_stem(v["script"]) for v in reg.values()}
    for p in sorted(glob.glob(os.path.join(METHOD_DIR, "infer_*.py"))):
        name = os.path.basename(p)[:-3]
        if name.startswith("infer_"):
            name = name[len("infer_"):]   # infer_demomethod.py → 方法名 demomethod
        if name in covered:
            continue
        reg[name] = dict(
            runner="conda", env=DEFAULT_ENV, script=p, workdir=BASE,
            mode="infer", allow_empty_output=False,
        )
        auto.append(name)
    return reg, auto


def discover_metrics():
    """从 scripts/metric/metrics.json 发现实现及依赖都可用的指标。"""
    try:
        return registry_metric_names(load_metric_registry())
    except Exception as exc:
        print(f"[警告] metrics.json 解析失败: {exc}", flush=True)
        return []


def list_dataset_names():
    """uies_eval/datasets/ 下含 input/ 的数据集"""
    if not os.path.isdir(UE_DATASETS):
        return []
    return sorted(d for d in os.listdir(UE_DATASETS)
                  if os.path.isdir(os.path.join(UE_DATASETS, d, "input")))


def collect_images(input_path):
    if os.path.isfile(input_path):
        return [input_path]
    files = sorted(
        os.path.join(input_path, f) for f in os.listdir(input_path)
        if f.lower().endswith(IMG_EXT) and os.path.isfile(os.path.join(input_path, f))
    )
    if not files:
        raise SystemExit(f"[错误] 输入目录中没有图片: {input_path}")
    return files


def image_keys(files):
    keys = [image_key(path) for path in files]
    if len(keys) != len(set(keys)):
        raise SystemExit("[错误] 存在相同文件名 stem 的图片，无法唯一匹配原图和增强结果")
    return set(keys)


def stage_originals(files, out_dir, pred_size):
    """Create lossless PNG evaluation copies; never change input/ or res/imgs/."""
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        with Image.open(path) as source:
            image = source.convert("RGB")
            if pred_size > 0:
                image = image.resize((pred_size, pred_size), Image.Resampling.BOX)
            image.save(os.path.join(out_dir, image_key(path)))


def has_images(d):
    return os.path.isdir(d) and any(
        f.lower().endswith(IMG_EXT) for f in os.listdir(d))


def count_images(directory):
    if not os.path.isdir(directory):
        return 0
    return sum(f.lower().endswith(IMG_EXT) for f in os.listdir(directory))


def run_model(name, cfg, in_dir, out_dir, gpu, input_size, log):
    env = dict(os.environ)
    env["IN_DIR"] = in_dir
    env["OUT_DIR"] = out_dir
    env["GPU_ID"] = str(gpu)
    env["IN_SIZE"] = str(input_size)
    env["PYTHONPATH"] = cfg["workdir"]
    print("    推理中...", flush=True)
    if cfg["script"].endswith(".sh"):
        command = ["bash", cfg["script"]]
    elif cfg.get("runner") == "current":
        command = [sys.executable, cfg["script"]]
    else:
        env_bin = ENV_BIN.format(env=cfg["env"])
        env["PATH"] = env_bin + os.pathsep + env["PATH"]
        command = [os.path.join(env_bin, "python"), cfg["script"]]
    result = subprocess.run(
        command, cwd=cfg["workdir"], env=env, stdout=log, stderr=subprocess.STDOUT
    )
    return result.returncode == 0


def merge_metric_csvs(models, placeholders, metrics, raw_outputs, metrics_dir):
    """把每个指标的 model,image,value 长表合并为 UI 使用的每方法 CSV。"""
    values = {model: {} for model in models}
    for metric, path in raw_outputs.items():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                model = row.get("model", "")
                image = row.get("image", "")
                value = row.get("value", "")
                if model in values and image and finite_value(value):
                    values[model].setdefault(image_key(image), {})[metric] = value

    summary_rows = []
    for model in models:
        model_csv = os.path.join(metrics_dir, f"{model}.csv")
        with open(model_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image"] + metrics)
            for image in sorted(values[model]):
                writer.writerow(
                    [image] + [values[model][image].get(metric, "") for metric in metrics]
                )
        means = []
        for metric in metrics:
            numbers = [
                float(data[metric]) for data in values[model].values()
                if data.get(metric, "") != ""
            ]
            means.append(f"{sum(numbers)/len(numbers):.4f}" if numbers else "")
        with open(model_csv, "a", newline="") as f:
            csv.writer(f).writerow(["MEAN"] + means)
        summary_rows.append([model] + means)

    summary_rows.extend([model] + [""] * len(metrics) for model in placeholders)
    return summary_rows


def stage_results(src_dir, out_dir, pred_size):
    """把已有结果引入 out_dir：png/jpg/jpeg 直接收（pred_size>0 时统一 resize，
    BOX=INTER_AREA）；bmp/tif/webp 转 png；其余跳过并警告。返回 (成功, 张数)。"""
    from PIL import Image
    image_keys(collect_images(src_dir))
    n = 0
    for f in sorted(os.listdir(src_dir)):
        p = os.path.join(src_dir, f)
        if not os.path.isfile(p):
            continue
        ext = os.path.splitext(f)[1].lower()
        dst = os.path.join(out_dir, f)
        try:
            if ext in (".png", ".jpg", ".jpeg"):
                if pred_size > 0:
                    img = Image.open(p).convert("RGB").resize(
                        (pred_size, pred_size), Image.BOX)
                    if ext in (".jpg", ".jpeg"):
                        img.save(dst, quality=95)
                    else:
                        img.save(dst)
                else:
                    try:
                        os.link(p, dst)
                    except OSError:
                        shutil.copy2(p, dst)
            elif ext in (".bmp", ".tif", ".tiff", ".webp"):
                if pred_size > 0:
                    png = os.path.join(out_dir, os.path.splitext(f)[0] + ".png")
                    Image.open(p).convert("RGB").resize(
                        (pred_size, pred_size), Image.BOX).save(png)
                    print(f"    {f} 已转 png 并统一 resize", flush=True)
                else:
                    print(f"    警告: 跳过不支持的格式 {f}（指标脚本仅支持 png/jpg/jpeg）",
                          flush=True)
                    continue
            else:
                print(f"    警告: 跳过非图片文件 {f}", flush=True)
                continue
            n += 1
        except Exception as e:
            print(f"    警告: {f} 处理失败（{e}），已跳过", flush=True)
    return n > 0, n


def sync_to_res(src_dir, res_dir):
    """把结果目录同步进数据集 res/imgs/<方法>/（整目录替换，硬链接优先）"""
    if os.path.isdir(res_dir):
        shutil.rmtree(res_dir)
    os.makedirs(res_dir, exist_ok=True)
    n = 0
    for f in os.listdir(src_dir):
        p, q = os.path.join(src_dir, f), os.path.join(res_dir, f)
        if not os.path.isfile(p):
            continue
        try:
            if os.path.exists(q):
                os.remove(q)
            try:
                os.link(p, q)
            except OSError:
                shutil.copy2(p, q)
            n += 1
        except OSError:
            pass
    return n


def update_res_metrics(metrics_dir, res_metrics_dir, metrics, models,
                       replace_models=None):
    """把本次运行的指标归档进 res/metrics/<指标>.csv（image × 方法 矩阵，
    只更新本次涉及的方法列，保留其他方法列的既有值）"""
    os.makedirs(res_metrics_dir, exist_ok=True)
    for mt in metrics:
        new_vals = {}   # {image: {model: value}}
        for m in models:
            p = os.path.join(metrics_dir, f"{m}.csv")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is None or mt not in header:
                    continue
                idx = header.index(mt)
                for row in reader:
                    if row and row[0] != "MEAN" and len(row) > idx and row[idx] != "":
                        if finite_value(row[idx]):
                            new_vals.setdefault(image_key(row[0]), {})[m] = row[idx]
        out_p = os.path.join(res_metrics_dir, f"{mt}.csv")
        old = {}        # {image: {model: value}}
        if os.path.exists(out_p):
            with open(out_p) as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    cols = header[1:]
                    for row in reader:
                        if row and row[0] != "MEAN":
                            for c, v in zip(cols, row[1:]):
                                if finite_value(v):
                                    old.setdefault(image_key(row[0]), {})[c] = v
        # A recomputed pair replaces its whole column, not only nonempty cells;
        # otherwise removed/failed images would retain stale scores and means.
        if replace_models is not None:
            for data in old.values():
                for model in replace_models.get(mt, ()):
                    data.pop(model, None)
        for img, d in new_vals.items():
            old.setdefault(img, {}).update(d)
        old = {img: data for img, data in old.items() if data}
        all_models = sorted({m for d in old.values() for m in d})
        with open(out_p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image"] + all_models)
            for img in sorted(old):
                w.writerow([img] + [old[img].get(m, "") for m in all_models])
            means = []
            for m in all_models:
                vs = [float(d[m]) for d in old.values() if m in d]
                means.append(f"{sum(vs)/len(vs):.4f}" if vs else "")
            w.writerow(["MEAN"] + means)
        print(f"[归档] {out_p}（{len(old)} 图 × {len(all_models)} 方法）", flush=True)


def write_res_summary(res_metrics_dir, metric_names, extra_models=()):
    """根据 res/metrics/<指标>.csv 的 MEAN 行重建 UI 汇总表。"""
    os.makedirs(res_metrics_dir, exist_ok=True)
    metric_values = {}
    available = []
    all_models = set(extra_models)
    for metric in metric_names:
        path = os.path.join(res_metrics_dir, f"{metric}.csv")
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        if not rows or not rows[0] or rows[0][0] != "image":
            continue
        mean_row = next((row for row in rows[1:] if row and row[0] == "MEAN"), None)
        if mean_row is None:
            continue
        available.append(metric)
        models = rows[0][1:]
        all_models.update(models)
        for index, model in enumerate(models, start=1):
            value = mean_row[index] if index < len(mean_row) else ""
            metric_values.setdefault(model, {})[metric] = value

    summary_rows = [
        [model] + [metric_values.get(model, {}).get(metric, "") for metric in available]
        for model in sorted(all_models)
    ]
    summary_path = os.path.join(res_metrics_dir, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + available)
        writer.writerows(summary_rows)
    print(f"[归档] {summary_path}（{len(summary_rows)} 方法 × {len(available)} 指标）",
          flush=True)
    return summary_path, summary_rows


def parse_external_results(s):
    """解析 "mmle:/path1;cclnet:/path2" 外部结果映射（支持中文分号）"""
    out = {}
    if not s:
        return out
    for part in s.replace("；", ";").split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def run_selected_metrics(metrics, registry, preds, contexts, input_dir, gt_dir,
                         metric_size, gpu, metrics_dir, res_metrics_dir, log,
                         reuse_metrics=True):
    """Schedule only missing metric x model pairs and merge reused/new raw rows."""
    manifest = (load_cache_manifest(res_metrics_dir) if res_metrics_dir else
                {"version": 1, "entries": {}})
    entries = manifest["entries"]
    legacy_csv_times = manifest.setdefault("legacy_csv_times", {})
    input_stamp = directory_stamp(input_dir)
    gt_stamp = directory_stamp(gt_dir)
    expected = {model: image_keys(collect_images(path)) for model, path in preds.items()}
    source_stamps = {
        model: directory_stamp(contexts[model]["source"]) for model in preds
    }
    combined_dir = os.path.join(metrics_dir, "combined_raw")
    os.makedirs(combined_dir, exist_ok=True)
    outputs, replaced, verified = {}, {}, {}
    reused_count = computed_count = 0
    for metric in metrics:
        cfg = registry[metric]
        signatures = {
            model: metric_signature(
                cfg, source_stamps[model], input_stamp, gt_stamp, metric_size,
                contexts[model]["staged_size"], model == ORIGINAL_MODEL,
            ) for model in preds
        }
        stored = entries.setdefault(metric, {})
        matrix_path = os.path.join(res_metrics_dir, f"{metric}.csv") if res_metrics_dir else ""
        matrix = read_metric_matrix(matrix_path) if res_metrics_dir else {}
        csv_time = os.stat(matrix_path).st_mtime_ns if os.path.isfile(matrix_path) else 0
        # Never let rewriting a shared CSV make an untouched legacy column look
        # newer than its source. Freeze the timestamp seen before our first write.
        legacy_time = legacy_csv_times.setdefault(metric, csv_time)
        values, pending = {}, {}
        for model, directory in preds.items():
            context = contexts[model]
            # Historical CSVs have no provenance. Only adopt them with the old
            # default staging/sizes and no newer source files; log the assumption.
            legacy_ok = (
                manifest.get("allow_legacy", True)
                and context["staged_size"] == 256
                and metric_size == 256
                and legacy_time >= max(
                    source_stamps[model]["newest_ns"], input_stamp["newest_ns"],
                    gt_stamp["newest_ns"] if cfg.get("requires_gt") else 0,
                )
            )
            cached, reason = cached_metric_values(
                matrix, model, expected[model], stored.get(model), signatures[model],
                allow_legacy=legacy_ok,
            )
            if reuse_metrics and not context.get("fresh") and cached is not None:
                values[model] = cached
                verified.setdefault(metric, {})[model] = {"signature": signatures[model]}
                reused_count += 1
                print(f"[指标复用] {metric} × {model}：{len(cached)} 张，{reason}", flush=True)
            else:
                pending[model] = directory
                stored[model] = {"signature": None}
                why = ("已关闭复用" if not reuse_metrics else
                       "本次重新生成或导入图片" if context.get("fresh") else reason)
                print(f"[指标补算] {metric} × {model}：{why}", flush=True)
        # Persist invalidation before launching a process, so interruption cannot
        # accidentally bless stale CSV cells on a subsequent run.
        if pending and res_metrics_dir:
            save_cache_manifest(res_metrics_dir, manifest)
        if pending:
            computed_count += len(pending)
            raw = run_metrics([metric], registry, pending, gt_dir, metric_size,
                              gpu, metrics_dir, log)
            if metric in raw:
                with open(raw[metric], newline="") as handle:
                    seen = set()
                    ambiguous = set()
                    for row in csv.DictReader(handle):
                        model, filename = row.get("model"), row.get("image", "")
                        if model not in pending or not filename:
                            continue
                        key = image_key(filename)
                        pair = (model, key)
                        if pair in seen:
                            ambiguous.add(model)
                        seen.add(pair)
                        if key in expected[model] and finite_value(row.get("value")):
                            values.setdefault(model, {})[key] = row["value"]
                for model in pending:
                    if model in ambiguous:
                        values.pop(model, None)
                    if set(values.get(model, {})) == expected[model]:
                        verified.setdefault(metric, {})[model] = {"signature": signatures[model]}
                    else:
                        print(f"[指标警告] {metric} × {model} 未获得全部有效分数，"
                              "下次仍需补算", flush=True)
            else:
                print(f"[指标警告] {metric} 计算失败，旧分数不会被视为有效缓存", flush=True)
        # Invalidate failed/partial pairs in the matrix too, while preserving all
        # unselected method columns and all unselected metric files.
        replaced[metric] = list(preds)
        combined_path = os.path.join(combined_dir, f"{metric}.csv")
        with open(combined_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "image", "value"])
            for model, scores in values.items():
                for image in sorted(scores):
                    writer.writerow([model, image, scores[image]])
        outputs[metric] = combined_path
    print(f"[指标计划] 已复用 {reused_count} 个组合，补算 {computed_count} 个组合", flush=True)
    return outputs, replaced, manifest, verified


def main():
    MODELS, auto_reg = discover_models()
    metric_registry = load_metric_registry()
    available_metrics = registry_metric_names(metric_registry)
    if auto_reg:
        print(f"[提示] 自动注册新方法（默认 env={DEFAULT_ENV}，可在 methods.json 覆盖）: "
              f"{auto_reg}", flush=True)
    ap = argparse.ArgumentParser(description="水下增强统一测试接口（数据集驱动）")
    ap.add_argument("--dataset", default=None,
                    help="uies_eval/datasets/ 下的数据集名（与 --input 二选一）")
    ap.add_argument("--input", default=None, help="自定义输入图片/文件夹（与 --dataset 二选一）")
    ap.add_argument("--methods", default=",".join(MODELS), help="逗号分隔的增强方法")
    ap.add_argument("--metrics", default=",".join(available_metrics), help="逗号分隔的评测指标")
    ap.add_argument("--save_root", default=os.path.join(UE, "unified_runs"),
                    help="仅自定义输入模式使用；数据集模式直接写入 datasets/<数据集>/res/")
    ap.add_argument("--gt", default=None, help="可选：GT 目录（psnr/ssim 需要；数据集模式自动取 GT/）")
    ap.add_argument("--metric_size", type=int, default=256,
                    help="psnr/ssim/uiqm/uciqe 计算前统一缩放边长；0=按原始尺寸")
    ap.add_argument("--input_size", type=int, default=512,
                    help="模型输入边长（默认 512）；0=原始尺寸；各驱动按网络约束自动对齐")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--use_existing", action="store_true",
                    help="已有结果模式：优先用 res/imgs/<方法>/ 直接评估，缺失则自动增强")
    original_group = ap.add_mutually_exclusive_group()
    original_group.add_argument("--evaluate_original", dest="evaluate_original",
                                action="store_true", help="同时评测原始图片（默认开启）")
    original_group.add_argument("--no_evaluate_original", dest="evaluate_original",
                                action="store_false", help="不评测原始图片，保留历史原图分数")
    reuse_group = ap.add_mutually_exclusive_group()
    reuse_group.add_argument("--reuse_metrics", dest="reuse_metrics", action="store_true",
                             help="复用完整有效的已有指标，只补算缺失的指标×方法（默认开启）")
    reuse_group.add_argument("--no_reuse_metrics", dest="reuse_metrics", action="store_false",
                             help="重新计算本次所选指标×方法（含勾选的原图）")
    ap.set_defaults(evaluate_original=True, reuse_metrics=True)
    ap.add_argument("--external_results", default="",
                    help='外部结果映射 "mmle:/path1;cclnet:/path2"：复制到 '
                         'methods/<方法>/res/imgs/<数据集>/ 并用于本次评估；'
                         '勾选“已有结果”时 external 方法优先读取该目录，'
                         '没有图片时回退到数据集 res/imgs/<方法>/')
    ap.add_argument("--pred_size", type=int, default=256,
                    help="原图及引入已有/外部结果时统一 resize 边长（默认 256）；0=原始尺寸")
    args = ap.parse_args()

    methods = list(dict.fromkeys(m.strip() for m in args.methods.split(",") if m.strip()))
    metrics = list(dict.fromkeys(m.strip() for m in args.metrics.split(",") if m.strip()))
    if not methods and not args.evaluate_original:
        raise SystemExit("[错误] 请选择增强方法或开启原始图片评测")
    if ORIGINAL_MODEL in MODELS:
        raise SystemExit("[错误] 方法名 original 保留用于原图评测，请重命名该增强方法")

    # ---------- 输入源校验 ----------
    ds_dir = None
    res_imgs_root = res_metrics_root = None
    if args.dataset:
        ds_dir = os.path.join(UE_DATASETS, args.dataset)
        if not os.path.isdir(os.path.join(ds_dir, "input")):
            raise SystemExit(f"[错误] 数据集不存在或缺少 input/: {ds_dir}"
                             f"（可选: {list_dataset_names()}）")
        in_dir = os.path.join(ds_dir, "input")
        res_imgs_root = os.path.join(ds_dir, "res", "imgs")
        res_metrics_root = os.path.join(ds_dir, "res", "metrics")
    elif args.input:
        in_dir = args.input.strip()
        if not (os.path.isdir(in_dir) or os.path.isfile(in_dir)):
            raise SystemExit(f"[错误] 输入路径不存在: {in_dir}")
    else:
        raise SystemExit("[错误] 必须提供 --dataset 或 --input")

    # ---------- 方法与指标校验 ----------
    bad_m = [m for m in methods if m not in MODELS]
    if bad_m:
        raise SystemExit(f"[错误] 未知方法: {bad_m}（可选: {sorted(MODELS)}）")
    bad_k = [name for name in metrics if name not in available_metrics]
    if bad_k:
        raise SystemExit(f"[错误] 未知或不可用指标: {bad_k}（可选: {available_metrics}）")

    gt_dir = None
    if args.gt and os.path.isdir(args.gt):
        gt_dir = args.gt
    elif ds_dir and os.path.isdir(os.path.join(ds_dir, "GT")):
        gt_dir = os.path.join(ds_dir, "GT")
    skipped_fr = [
        name for name in metrics
        if metric_registry[name].get("requires_gt", False) and not gt_dir
    ]
    if skipped_fr:
        print(f"[警告] 无 GT，跳过全参考指标: {skipped_fr}", flush=True)
        metrics = [name for name in metrics if name not in skipped_fr]
    if not metrics:
        raise SystemExit("[错误] 过滤后没有可用的指标")

    external = parse_external_results(args.external_results)
    for m in external:
        if m not in methods:
            print(f"[警告] 外部结果映射里的 {m} 未在已选方法中，忽略", flush=True)
    if args.use_existing and not ds_dir:
        print("[警告] --use_existing 仅在数据集模式下生效，自定义输入模式忽略", flush=True)
    if args.reuse_metrics and not ds_dir:
        print("[提示] 自定义输入模式没有数据集指标库，本次不复用历史指标", flush=True)

    files = collect_images(in_dir)
    image_keys(files)  # Fail on ambiguous stems before any image archive changes.

    # ---------- 建工作目录 ----------
    # 数据集模式只用 /data 下临时目录承载中间文件，最终结果仅进入 dataset/res/。
    work_tmp = None
    if ds_dir:
        work_parent = TMP_ROOT
        os.makedirs(work_parent, exist_ok=True)
        work_tmp = tempfile.TemporaryDirectory(
            prefix=f"{args.dataset}_", dir=work_parent
        )
        out_root = work_tmp.name
    else:
        ts = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        out_root = os.path.join(args.save_root, ts)
    inputs_dir = os.path.join(out_root, "inputs")
    enhanced_root = os.path.join(out_root, "enhanced")
    metrics_dir = os.path.join(out_root, "metrics")
    for d in (inputs_dir, enhanced_root, metrics_dir):
        os.makedirs(d, exist_ok=True)
    log = open(os.path.join(out_root, "run.log"), "w")

    mode = "数据集" if ds_dir else "自定义输入"
    if ds_dir:
        print(f"[统一测试] 数据集结果目录: {os.path.join(ds_dir, 'res')}", flush=True)
    else:
        print(f"[统一测试] 时间戳目录: {out_root}", flush=True)
    print(f"[统一测试] 模式: {mode}"
          + (f"（{args.dataset}）" if ds_dir else "")
          + f" | 方法: {methods} | 指标: {metrics}"
          + f" | use_existing: {args.use_existing}"
          + f" | evaluate_original: {args.evaluate_original} | reuse_metrics: {args.reuse_metrics}"
          + (f" | 外部结果: {external}" if external else ""), flush=True)

    # ---------- 1. 收集原始图片 ----------
    for f in files:
        shutil.copy(f, inputs_dir)
    if ds_dir:
        print(f"[统一测试] 原始图片 {len(files)} 张已载入临时工作目录", flush=True)
    else:
        print(f"[统一测试] 原始图片 {len(files)} 张已存入 inputs/", flush=True)

    os.environ["UNIFIED_GT_DIR"] = gt_dir or ""

    # ---------- 2. 逐方法：外部结果 → 已有结果 → 注册 infer ----------
    produced_models = []
    placeholder_models = []
    contexts = {}
    for method in methods:
        cfg = MODELS[method]
        out_dir = os.path.join(enhanced_root, method)
        os.makedirs(out_dir, exist_ok=True)
        ok = False
        handled = False
        needs_dataset_sync = False
        source_dir = out_dir
        staged_size = 0
        fresh = True

        if method in external:
            handled = True
            src = external[method]
            if not has_images(src):
                print(f"[引入 {method}] 失败：外部结果目录不存在或没有图片: {src}", flush=True)
            elif ds_dir:
                repository_dir = method_res_imgs(method, args.dataset)
                copied = copy_to_method_res(src, repository_dir)
                source_dir = repository_dir
                staged_size = args.pred_size
                ok, staged = stage_results(repository_dir, out_dir, args.pred_size)
                needs_dataset_sync = ok
                print(
                    f"[引入 {method}] 外部结果已复制到 {repository_dir}（{copied} 张），"
                    f"本次使用 {staged} 张",
                    flush=True,
                )
            else:
                source_dir = src
                staged_size = args.pred_size
                ok, staged = stage_results(src, out_dir, args.pred_size)
                print(f"[引入 {method}] 使用外部结果 {src}（{staged} 张）", flush=True)

        if not handled and args.use_existing and ds_dir:
            dataset_cached = os.path.join(res_imgs_root, method)
            cached = dataset_cached
            if cfg.get("mode") == "external":
                repository_cached = method_res_imgs(method, args.dataset)
                if has_images(repository_cached):
                    cached = repository_cached
            if has_images(cached):
                handled = True
                source_dir = cached
                staged_size = args.pred_size
                fresh = False
                ok, staged = stage_results(cached, out_dir, args.pred_size)
                needs_dataset_sync = ok and cached != dataset_cached
                print(f"[引入 {method}] 使用已有结果 {cached}（{staged} 张）", flush=True)
            else:
                print(f"[推理 {method}] 没有已有结果，执行注册脚本", flush=True)

        if not handled:
            script = cfg.get("script")
            if not script or not os.path.isfile(script):
                print(f"[推理 {method}] 失败：注册脚本不存在 {script}", flush=True)
            else:
                print(f"[推理 {method}] 开始", flush=True)
                ok = run_model(
                    method, cfg, inputs_dir, out_dir, args.gpu, args.input_size, log
                )
                needs_dataset_sync = ok and bool(res_imgs_root)

        image_count = count_images(out_dir)
        if ok and image_count > 0:
            image_keys(collect_images(out_dir))
            produced_models.append(method)
            if res_imgs_root and needs_dataset_sync:
                synced = sync_to_res(out_dir, os.path.join(res_imgs_root, method))
                if not handled:
                    source_dir = os.path.join(res_imgs_root, method)
                print(
                    f"[归档 {method}] 增强图片已保存到 "
                    f"{os.path.join(res_imgs_root, method)}（{synced} 张）",
                    flush=True,
                )
            contexts[method] = dict(source=source_dir, staged_size=staged_size, fresh=fresh)
            print(f"[{method}] 完成（输出 {image_count} 张）", flush=True)
        elif ok and cfg.get("allow_empty_output", False):
            placeholder_models.append(method)
            print(f"[{method}] 占位执行完成（无图片，不进入指标计算）", flush=True)
        else:
            print(f"[{method}] 失败（输出 {image_count} 张）", flush=True)

    if not produced_models and not placeholder_models and not args.evaluate_original:
        raise SystemExit("[错误] 所有方法均执行失败，详见 run.log")

    # ---------- 3. 每个指标独立执行 ----------
    raw_outputs = {}
    preds = {
        method: os.path.join(enhanced_root, method)
        for method in produced_models
    }
    if args.evaluate_original:
        original_dir = os.path.join(out_root, ORIGINAL_MODEL)
        stage_originals(files, original_dir, args.pred_size)
        preds[ORIGINAL_MODEL] = original_dir
        contexts[ORIGINAL_MODEL] = dict(source=in_dir, staged_size=args.pred_size, fresh=False)
        print(f"[原图评测] {len(files)} 张，临时 PNG，预处理尺寸 "
              f"{args.pred_size if args.pred_size > 0 else '原始尺寸'}；不修改原始图片", flush=True)
    evaluated_models = list(preds)
    replacements = {}
    manifest = verified = None
    if preds:
        raw_outputs, replacements, manifest, verified = run_selected_metrics(
            metrics, metric_registry, preds, contexts, in_dir, gt_dir,
            args.metric_size, args.gpu, metrics_dir, res_metrics_root, log,
            reuse_metrics=args.reuse_metrics,
        )
    else:
        print("[指标] 没有产生图片的方法，跳过全部指标", flush=True)

    # ---------- 4. 合并本次运行的每方法 CSV（中间数据） ----------
    summary_rows = merge_metric_csvs(
        evaluated_models, placeholder_models, metrics, raw_outputs, metrics_dir
    )

    # ---------- 5. 持久化结果 ----------
    if res_metrics_root and evaluated_models and raw_outputs:
        update_res_metrics(
            metrics_dir, res_metrics_root, list(raw_outputs), evaluated_models,
            replace_models=replacements,
        )
        for metric, methods_verified in verified.items():
            manifest["entries"].setdefault(metric, {}).update(methods_verified)
        save_cache_manifest(res_metrics_root, manifest)

    if res_metrics_root:
        summary_csv, summary_rows = write_res_summary(
            res_metrics_root, available_metrics, placeholder_models
        )
        result_root = os.path.join(ds_dir, "res")
    else:
        summary_csv = os.path.join(out_root, "summary.csv")
        with open(summary_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model"] + metrics)
            writer.writerows(summary_rows)
        result_root = out_root
    log.close()

    print(f"\n[统一测试] 完成！结果目录: {result_root}", flush=True)
    print(f"[统一测试] 汇总表: {summary_csv}", flush=True)
    for r in summary_rows:
        print("  ", r, flush=True)
    if work_tmp is not None:
        work_tmp.cleanup()


if __name__ == "__main__":
    main()
