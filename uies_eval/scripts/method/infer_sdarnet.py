"""SDAR-Net 官方权重基准推理（默认 256x256；IN_SIZE 环境变量可调，0=原始尺寸，自动对齐到 4 的倍数）"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
import torchvision
from torchvision import transforms as tf
from PIL import Image
from SDAR import SDAR_Net

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
IN_SIZE = int(os.environ.get("IN_SIZE", "256"))
if IN_SIZE > 0:
    IN_SIZE -= IN_SIZE % 4  # 2 次 ×2 下采样，对齐到 4 的倍数
os.makedirs(OUT_DIR, exist_ok=True)

generator = SDAR_Net(num_branch=3).cuda().eval()
sd = torch.load("./pre_trains/UIEB/ckpt-best.pth", map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
generator.load_state_dict(sd)

to_tensor = tf.Compose(([tf.Resize((IN_SIZE, IN_SIZE), Image.BICUBIC)] if IN_SIZE > 0 else []) + [tf.ToTensor()])
with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        x = to_tensor(Image.open(os.path.join(IN_DIR, name)).convert("RGB")).unsqueeze(0).cuda()
        out = generator(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        torchvision.utils.save_image(out.clamp(0, 1), os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("SDARNET_BENCH_OK", flush=True)
