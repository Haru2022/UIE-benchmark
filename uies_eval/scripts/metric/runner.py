"""Registry-driven launcher for decoupled metric implementations."""
import csv
import json
import os
import subprocess
import sys

METRIC_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(METRIC_DIR)
UE = os.path.dirname(SCRIPTS)
BASE = os.path.dirname(UE)
sys.dont_write_bytecode = True
sys.path.insert(0, BASE)
from project_runtime import ENV_ROOT, configure_runtime

configure_runtime()
METRICS_JSON = os.path.join(METRIC_DIR, "metrics.json")
ENV_BIN = os.path.join(ENV_ROOT, "{env}", "bin")


def _resolve(path, default):
    if not path:
        return default
    return path if os.path.isabs(path) else os.path.join(BASE, path)


def load_registry():
    with open(METRICS_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    registry = {}
    for name, source in raw.items():
        cfg = dict(source)
        cfg["script"] = os.path.join(METRIC_DIR, cfg.get("script", f"metric_{name}.py"))
        cfg["workdir"] = _resolve(cfg.get("workdir"), METRIC_DIR)
        cfg["pythonpath"] = _resolve(cfg.get("pythonpath"), "")
        cfg["required_paths"] = [
            _resolve(path, "") for path in cfg.get("required_paths", [])
        ]
        cfg["available"] = (
            os.path.isfile(cfg["script"])
            and all(os.path.exists(path) for path in cfg["required_paths"])
        )
        registry[name] = cfg
    return registry


def discover_metrics(registry=None):
    registry = registry or load_registry()
    return [name for name, cfg in registry.items() if cfg["available"]]


def _has_metric_rows(path):
    if not os.path.isfile(path):
        return False
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        return header == ["model", "image", "value"] and next(reader, None) is not None


def run_metrics(metric_names, registry, preds, gt_dir, metric_size, gpu, metrics_dir, log):
    raw_dir = os.path.join(metrics_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    job_path = os.path.join(raw_dir, "job.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base": BASE,
                "preds": preds,
                "gt_dir": gt_dir or "",
                "metric_size": metric_size,
                "gpu": gpu,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    outputs = {}
    for name in metric_names:
        cfg = registry[name]
        out_path = os.path.join(raw_dir, f"{name}.csv")
        env = dict(os.environ)
        env["GPU_ID"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if cfg["pythonpath"]:
            old_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = cfg["pythonpath"] + (
                os.pathsep + old_pythonpath if old_pythonpath else ""
            )
        python = os.path.join(ENV_BIN.format(env=cfg["env"]), "python")
        command = [python, cfg["script"], "--job", job_path, "--out", out_path]
        print(f"    指标 {name}（env={cfg['env']}）...", flush=True)
        result = subprocess.run(
            command,
            cwd=cfg["workdir"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        if result.returncode == 0 and _has_metric_rows(out_path):
            outputs[name] = out_path
            print(f"    指标 {name} 完成", flush=True)
        else:
            print(f"    指标 {name} 失败（退出码 {result.returncode}）", flush=True)
    return outputs
