"""P2-UIE 官方权重基准推理（默认 512x512；IN_SIZE 环境变量可调，0=原始尺寸，自动对齐到 8 的倍数。扩散模型较慢）"""
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
from PIL import Image
from diffusers import UNet2DConditionModel, DDPMScheduler
from WaterDecoupleHaruRealPipeline import WaterDecouplePipeline

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
os.makedirs(OUT_DIR, exist_ok=True)
sd21_dir = str(PROJECT_ROOT / "uies_eval/methods/P2-UIE/sd21_local")
img_size = int(os.environ.get("IN_SIZE", "512"))
if img_size > 0:
    img_size -= img_size % 8  # VAE/UNet 要求 8 的倍数

unet = UNet2DConditionModel.from_pretrained(str(PROJECT_ROOT / "uies_eval/methods/P2-UIE/p2uie_unet"), torch_dtype=torch.float16)
scheduler = DDPMScheduler.from_pretrained(sd21_dir, subfolder="scheduler", timestep_spacing="trailing")
pipeline = WaterDecouplePipeline.from_pretrained(
    sd21_dir, unet=unet, scheduler=scheduler, torch_dtype=torch.float16,
).to("cuda")
print("P2UIE pipeline ready", flush=True)

def resize_image(image, size):
    return image.resize((size, size), Image.LANCZOS)

with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        raw = Image.open(os.path.join(IN_DIR, name)).convert("RGB")
        if img_size > 0:
            img = resize_image(raw, img_size)
            h, w = img_size, img_size
        else:
            img = raw
            w, h = raw.size
            h -= h % 8
            w -= w % 8
        out = pipeline(input_image=img, height=h, width=w, denoising_steps=1)
        out.res_pil.save(os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("P2UIE_BENCH_OK", flush=True)
