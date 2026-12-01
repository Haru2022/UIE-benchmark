"""UCIQE metric adapter."""
import os

import cv2
import numpy as np
from common import list_images, load_job, parse_args, resize_bgr, write_rows

CQ1, CQ2, CQ3 = 0.4680, 0.2745, 0.2576


def calc_uciqe(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    img_lum = img_lab[..., 0] / 255.0
    img_a = img_lab[..., 1] / 255.0
    img_b = img_lab[..., 2] / 255.0
    img_chr = np.sqrt(img_a ** 2 + img_b ** 2)
    img_sat = img_chr / np.sqrt(img_chr ** 2 + img_lum ** 2)
    aver_sat = np.mean(img_sat)
    aver_chr = np.mean(img_chr)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_chr = np.sqrt(np.mean(np.abs(1 - (aver_chr / img_chr) ** 2)))
    hist, _bins = np.histogram(img_lum, 256)
    cdf = np.cumsum(hist) / np.sum(hist)
    ilow = np.where(cdf > 0.0100)[0]
    ihigh = np.where(cdf >= 0.9900)[0]
    if len(ilow) == 0 or len(ihigh) == 0:
        con_lum = 0.0
    else:
        con_lum = ((ihigh[0] - 1) - (ilow[0] - 1)) / 255.0
    return CQ1 * var_chr + CQ2 * con_lum + CQ3 * aver_sat


def main():
    args = parse_args()
    job = load_job(args.job)
    size = int(job.get("metric_size", 0))
    rows = []
    for model, pred_dir in job["preds"].items():
        for image_name in list_images(pred_dir):
            image = cv2.imread(os.path.join(pred_dir, image_name), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = resize_bgr(image, size)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rows.append((model, image_name, calc_uciqe(rgb)))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
