"""PUGAN 官方权重基准推理（固定 256x256：Par 模块 DNet/TtoDNet/AENet 含 Linear 层，
权重按 256x256 输入训练，改尺寸会触发 mat1/mat2 维度不匹配；IN_SIZE 对本模型无效）"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("GPU_ID", "1"))
import torch
from torch.autograd import Variable
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from nets.fusion import PUGAN
from Par.model import DNet, TtoDNet, AENet

IN_DIR = os.environ["IN_DIR"]
OUT_DIR = os.environ["OUT_DIR"]
IN_SIZE = 256
os.makedirs(OUT_DIR, exist_ok=True)

ugan_ = PUGAN()
generator = ugan_.netG.cuda().eval()
Dnet, Ttodnet, coenet = DNet().cuda().eval(), TtoDNet().cuda().eval(), AENet().cuda().eval()
generator.load_state_dict(torch.load("./checkpoints/UIEB/ugan_generator.pth", map_location="cpu"))
Dnet.load_state_dict(torch.load("./Par/model/Dnet.pth", map_location="cpu"))
Ttodnet.load_state_dict(torch.load("./Par/model/Tnet.pth", map_location="cpu"))
coenet.load_state_dict(torch.load("./Par/model/coe.pth", map_location="cpu"))

tf = transforms.Compose([
    transforms.Resize((IN_SIZE, IN_SIZE), Image.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
with torch.no_grad():
    for name in sorted(os.listdir(IN_DIR)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
            continue
        x = tf(Image.open(os.path.join(IN_DIR, name)).convert("RGB")).unsqueeze(0).cuda()
        depth = Dnet(x)
        ae = coenet(x)
        tm = Ttodnet(ae, depth)[0]
        fake = generator(x, tm)
        save_image((fake.clamp(-1, 1) + 1) / 2, os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".png"))
print("PUGAN_BENCH_OK", flush=True)
