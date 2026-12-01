"""RQUL-UIE 官方权重基准推理（默认 512x512；IN_SIZE 环境变量可调，0=原始尺寸，自动对齐到 8 的倍数。扩散模型较慢）"""
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
from PIL import Image
from diffusers import UNet2DConditionModel, DDPMScheduler
from WaterQuantNoisePipeline_v1 import WaterQuantNoisePipeline
from fft_refiner_0408 import FFT_Refiner
from collections import OrderedDict

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
os.makedirs(OUT_DIR, exist_ok=True)
sd21_dir = str(PROJECT_ROOT / "uies_eval/methods/P2-UIE/sd21_local")
img_size = int(os.environ.get("IN_SIZE", "512"))
if img_size > 0:
    img_size -= img_size % 8  # VAE/UNet 及 FFT_Refiner 要求 8 的倍数

unet = UNet2DConditionModel.from_pretrained(str(PROJECT_ROOT / "uies_eval/methods/RQUL-UIE/rqul_unet"), torch_dtype=torch.float32)
scheduler = DDPMScheduler.from_pretrained(sd21_dir, subfolder="scheduler", timestep_spacing="trailing")
fft_sd = torch.load("final_model.pth", map_location="cpu")
new_sd = OrderedDict()
for k, v in fft_sd.items():
    new_sd[k[7:] if k.startswith("module.") else k] = v
fft_refiner = FFT_Refiner()
fft_refiner.load_state_dict(new_sd)

pipeline = WaterQuantNoisePipeline.from_pretrained(
    sd21_dir, unet=unet, scheduler=scheduler, torch_dtype=torch.float32,
).to("cuda")
print("RQUL pipeline ready", flush=True)

def resize_image(image, size):
    return image.resize((size, size), Image.LANCZOS)

SHARD_ID = int(os.environ.get("SHARD_ID", "0"))
NUM_SHARDS = int(os.environ.get("NUM_SHARDS", "1"))

names = [n for n in sorted(os.listdir(IN_DIR)) if n.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"))]
names = [n for i, n in enumerate(names) if i % NUM_SHARDS == SHARD_ID]

with torch.no_grad():
    for name in names:
        out_path = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png")
        if os.path.exists(out_path):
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
        out = pipeline(
            input_image=img, height=h, width=w,
            fft_refiner=fft_refiner, max_noise_level=9, fixed_single_level=9,
        )
        out.refine_res_pil.save(out_path)
print("RQUL_BENCH_OK", flush=True)
