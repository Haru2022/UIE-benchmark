"""Semi-UIR 基准推理（默认 256x256；IN_SIZE 环境变量可调，0=原始尺寸，自动对齐到 4 的倍数。
LA 光照图已融合进驱动内部现算，无需外部预处理）
LA 计算方式 = 官方 estimate_illumination.py 的 luminance_estimation（σ=15/60/90 三尺度高斯）
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import numpy as np
import torch
import cv2
from PIL import Image

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
IN_SIZE = int(os.environ.get("IN_SIZE", "256"))
if IN_SIZE > 0:
    IN_SIZE -= IN_SIZE % 4  # 2 次 ×2 下采样，对齐到 4 的倍数
os.makedirs(OUT_DIR, exist_ok=True)

from model import AIMnet

checkpoint = torch.load("pretrained/model.pth", map_location="cpu")
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in checkpoint["state_dict"].items()}
model = AIMnet().cuda().eval()
model.load_state_dict(sd)


def luminance_estimation(img_rgb):
    """官方 estimate_illumination.py 的光照估计（输入 RGB uint8）"""
    sigma_list = [15, 60, 90]
    img = np.uint8(np.array(img_rgb))
    illuminance = np.ones_like(img).astype(np.float32)
    for sigma in sigma_list:
        illuminance1 = np.log10(cv2.GaussianBlur(img, (0, 0), sigma) + 1e-8)
        illuminance1 = np.clip(illuminance1, 0, 255)
        illuminance = illuminance + illuminance1
    illuminance = illuminance / 3
    L = (illuminance - np.min(illuminance)) / (np.max(illuminance) - np.min(illuminance) + 1e-6)
    return np.uint8(L * 255)


def to_tensor(arr):
    return torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)


with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        bgr = cv2.imread(os.path.join(IN_DIR, name), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # LA 光照图：内部现算（融合预处理），再与输入一同缩放到 IN_SIZE
        la = luminance_estimation(rgb)
        if la.ndim == 3:
            la = cv2.cvtColor(la, cv2.COLOR_RGB2GRAY)
        la3 = cv2.cvtColor(la, cv2.COLOR_GRAY2RGB)
        if IN_SIZE > 0:
            rgb = cv2.resize(rgb, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_LINEAR)
            la3 = cv2.resize(la3, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_LINEAR)
        x = to_tensor(rgb) / 255.0
        la_t = to_tensor(la3) / 255.0
        out, _ = model(x.cuda(), la_t.cuda())
        res = np.transpose(out[0].cpu().numpy(), (1, 2, 0))
        res = np.clip(res, 0, 1)
        Image.fromarray((res * 255).astype(np.uint8)).save(
            os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("SEMIUIR_BENCH_OK", flush=True)
