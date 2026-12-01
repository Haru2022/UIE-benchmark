"""EDANet metric adapter."""
import os

import torch
import torchvision
from common import list_images, load_job, parse_args, write_rows
from model_train_vgg import NRnet_nonpatch_test
from PIL import Image


def main():
    args = parse_args()
    job = load_job(args.job)
    repo = os.path.join(job["base"], "uies_eval", "metrics", "EDANet")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NRnet_nonpatch_test().to(device)
    checkpoint = torch.load(
        os.path.join(repo, "trained_model_res", "easy-model-epochs20.pth"),
        map_location="cpu",
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
    ])
    rows = []
    with torch.no_grad():
        for method, pred_dir in job["preds"].items():
            for image_name in list_images(pred_dir):
                image = Image.open(os.path.join(pred_dir, image_name)).convert("RGB")
                tensor = transform(image).unsqueeze(0).to(device)
                value = model(tensor)[0]
                rows.append((method, image_name, float(value)))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
