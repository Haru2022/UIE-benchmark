"""UIQM metric adapter."""
import math
import os

import cv2
import numpy as np
from common import list_images, load_job, parse_args, resize_bgr, write_rows
from scipy import ndimage

C1, C2, C3 = 0.0282, 0.2953, 3.5753


def _mu_a(x, alpha_l=0.1, alpha_r=0.1):
    x = sorted(x)
    count = len(x)
    trim_l = math.ceil(alpha_l * count)
    trim_r = math.floor(alpha_r * count)
    weight = 1.0 / (count - trim_l - trim_r)
    start, end = int(trim_l + 1), int(count - trim_r)
    return weight * sum(x[start:end])


def _s_a(x, mu):
    return sum((point - mu) ** 2 for point in x) / len(x)


def _uicm(image):
    red = image[:, :, 0].flatten()
    green = image[:, :, 1].flatten()
    blue = image[:, :, 2].flatten()
    red_green = red - green
    yellow_blue = ((red + green) / 2.0) - blue
    mean_rg = _mu_a(red_green)
    mean_yb = _mu_a(yellow_blue)
    std_rg = _s_a(red_green, mean_rg)
    std_yb = _s_a(yellow_blue, mean_yb)
    color_bias = math.sqrt(mean_rg ** 2 + mean_yb ** 2)
    color_spread = math.sqrt(std_rg + std_yb)
    return (-0.0268 * color_bias) + (0.1586 * color_spread)


def _sobel(channel):
    dx = ndimage.sobel(channel, 0)
    dy = ndimage.sobel(channel, 1)
    magnitude = np.hypot(dx, dy)
    magnitude *= 255.0 / np.max(magnitude)
    return magnitude


def _eme1(channel, window_size):
    blocks_x = channel.shape[1] / window_size
    blocks_y = channel.shape[0] / window_size
    weight = 2.0 / (blocks_x * blocks_y)
    channel = channel[
        0:int(window_size * blocks_y), 0:int(window_size * blocks_x)
    ]
    blocks_x, blocks_y = int(blocks_x), int(blocks_y)
    value = 0
    for x_idx in range(blocks_x):
        for y_idx in range(blocks_y):
            block = channel[
                y_idx * window_size:(y_idx + 1) * window_size,
                x_idx * window_size:(x_idx + 1) * window_size,
            ]
            maximum, minimum = np.max(block), np.min(block)
            if minimum == 0.0 or maximum == 0.0:
                continue
            value += math.log(maximum / minimum)
    return weight * value


def _uism(image):
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    red_edge = np.multiply(_sobel(red), red)
    green_edge = np.multiply(_sobel(green), green)
    blue_edge = np.multiply(_sobel(blue), blue)
    return (
        0.299 * _eme1(red_edge, 10)
        + 0.587 * _eme1(green_edge, 10)
        + 0.144 * _eme1(blue_edge, 10)
    )


def _uiconm(image, window_size):
    blocks_x = image.shape[1] / window_size
    blocks_y = image.shape[0] / window_size
    weight = -1.0 / (blocks_x * blocks_y)
    image = image[0:int(window_size * blocks_y), 0:int(window_size * blocks_x)]
    blocks_x, blocks_y = int(blocks_x), int(blocks_y)
    value = 0
    for x_idx in range(blocks_x):
        for y_idx in range(blocks_y):
            block = image[
                y_idx * window_size:(y_idx + 1) * window_size,
                x_idx * window_size:(x_idx + 1) * window_size,
                :,
            ]
            maximum, minimum = np.max(block), np.min(block)
            top, bottom = maximum - minimum, maximum + minimum
            if math.isnan(top) or math.isnan(bottom) or bottom == 0.0 or top == 0.0:
                continue
            value += (top / bottom) * math.log(top / bottom)
    return weight * value


def calc_uiqm(img_rgb):
    image = np.asarray(img_rgb).astype(np.float32)
    return C1 * _uicm(image) + C2 * _uism(image) + C3 * _uiconm(image, 10)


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
            rows.append((model, image_name, calc_uiqm(rgb)))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
