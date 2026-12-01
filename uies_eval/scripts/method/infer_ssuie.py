"""SS-UIE 官方权重基准推理（固定 256x256：模型 GF_block 位置编码写死 64x64，IN_SIZE 对本模型无效）"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import numpy as np
import torch
from torch.autograd import Variable
from net.model import SS_UIE_model
from torchvision.utils import save_image
import cv2

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
os.makedirs(OUT_DIR, exist_ok=True)

SS_UIE = SS_UIE_model(in_channels=3, channels=16, num_resblock=4, num_memblock=4).cuda()
sd = torch.load("./saved_models/SS_UIE.pth", map_location="cpu")
sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
SS_UIE.load_state_dict(sd)
SS_UIE.eval()

with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        imgx = cv2.imread(os.path.join(IN_DIR, name))
        imgx = cv2.resize(imgx, (256, 256))
        imgx = cv2.cvtColor(imgx, cv2.COLOR_BGR2RGB).astype("float32")
        x = torch.from_numpy(imgx).permute(2, 0, 1).unsqueeze(0) / 255.0
        out = SS_UIE(Variable(x).cuda())
        save_image(out, os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"), normalize=True)
print("SSUIE_BENCH_OK", flush=True)
