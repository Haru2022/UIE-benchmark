"""Shared I/O helpers for one-metric-per-process adapters."""
import argparse
import csv
import json
import os

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="统一指标任务 JSON")
    parser.add_argument("--out", required=True, help="model,image,value 长表 CSV")
    return parser.parse_args()


def load_job(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_images(directory):
    return sorted(
        f for f in os.listdir(directory)
        if f.lower().endswith(IMAGE_EXTS)
    )


def find_gt(gt_dir, stem):
    if not gt_dir:
        return None
    for ext in IMAGE_EXTS:
        path = os.path.join(gt_dir, stem + ext)
        if os.path.exists(path):
            return path
    return None


def resize_bgr(image, size):
    if size <= 0:
        return image
    import cv2
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def write_rows(rows, out_path):
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "image", "value"])
        for model, image, value in rows:
            writer.writerow([model, image, value])
    print(f"[metric] 写入 {len(rows)} 条: {out_path}", flush=True)
