"""SSIM metric adapter."""
import os

import cv2
from common import find_gt, list_images, load_job, parse_args, resize_bgr, write_rows
from skimage.metrics import structural_similarity


def main():
    args = parse_args()
    job = load_job(args.job)
    gt_dir = job.get("gt_dir", "")
    if not gt_dir:
        raise SystemExit("[ssim] 需要 GT 目录")
    size = int(job.get("metric_size", 0))
    rows = []
    for model, pred_dir in job["preds"].items():
        for image_name in list_images(pred_dir):
            gt_path = find_gt(gt_dir, os.path.splitext(image_name)[0])
            if gt_path is None:
                continue
            pred = cv2.imread(os.path.join(pred_dir, image_name), cv2.IMREAD_COLOR)
            ref = cv2.imread(gt_path, cv2.IMREAD_COLOR)
            if pred is None or ref is None:
                continue
            pred = resize_bgr(pred, size)
            ref = resize_bgr(ref, size)
            if pred.shape != ref.shape:
                ref = cv2.resize(ref, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_AREA)
            pred_rgb = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
            ref_rgb = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
            value = structural_similarity(
                ref_rgb, pred_rgb, channel_axis=2, data_range=255
            )
            rows.append((model, image_name, value))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
