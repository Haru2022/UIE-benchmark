"""FiveAPlus 官方权重基准推理（默认 512x512；IN_SIZE 环境变量可调，0=原始尺寸，模型全卷积任意尺寸）"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
import torchvision
from torchvision import transforms
from PIL import Image
from archs.FIVE_APLUS import FIVE_APLUSNet

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
IN_SIZE = int(os.environ.get("IN_SIZE", "512"))
os.makedirs(OUT_DIR, exist_ok=True)

net = FIVE_APLUSNet().cuda().eval()
net.load_state_dict(torch.load("model/FAPlusNet-alpha-0.4.pth", map_location="cpu"))

tf = transforms.Compose(([transforms.Resize((IN_SIZE, IN_SIZE), Image.BICUBIC)] if IN_SIZE > 0 else []) + [transforms.ToTensor()])
with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        x = tf(Image.open(os.path.join(IN_DIR, name)).convert("RGB")).unsqueeze(0).cuda()
        out = net(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        torchvision.utils.save_image(out.clamp(0, 1), os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("FAPLUS_BENCH_OK", flush=True)
