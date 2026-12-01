"""HCLR-Net 官方权重基准推理（默认 256x256；IN_SIZE 环境变量可调，0=原始尺寸，自动对齐到 8 的倍数）"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
import torchvision
from torchvision import transforms
from PIL import Image
from argparse import Namespace
from train1 import CoolSystem

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
IN_SIZE = int(os.environ.get("IN_SIZE", "256"))
if IN_SIZE > 0:
    IN_SIZE -= IN_SIZE % 8  # 3 次 stride-2 下采样，对齐到 8 的倍数
os.makedirs(OUT_DIR, exist_ok=True)

args = {
    "epochs": 500, "train_datasets": None, "test_datasets": None, "val_datasets": None,
    "train_bs": 16, "test_bs": 1, "val_bs": 8, "initlr": 0.0001, "weight_decay": 0.001,
    "crop_size": 256, "num_workers": 4, "model_blocks": 5, "chns": 64,
}
Model = CoolSystem(Namespace(**args)).cuda().eval()
ckpt = torch.load("checkpoint12.ckpt", map_location="cpu")
Model.load_state_dict(ckpt["state_dict"])
print("Loaded official checkpoint12.ckpt, epoch =", ckpt.get("epoch"), flush=True)

tf = transforms.Compose(([transforms.Resize((IN_SIZE, IN_SIZE), Image.BICUBIC)] if IN_SIZE > 0 else []) + [transforms.ToTensor()])
with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        x = tf(Image.open(os.path.join(IN_DIR, name)).convert("RGB")).cuda().unsqueeze(0)
        out = Model(x)
        torchvision.utils.save_image(out, os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("HCLR_BENCH_OK", flush=True)
