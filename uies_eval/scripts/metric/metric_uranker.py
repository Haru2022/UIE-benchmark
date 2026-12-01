"""UnderwaterRanker metric adapter."""
import os

import torch
import utils
from common import list_images, load_job, parse_args, write_rows
from PIL import Image
from torchvision import transforms


def main():
    args = parse_args()
    job = load_job(args.job)
    repo = os.path.join(job["base"], "uies_eval", "metrics", "UnderwaterRanker")
    options = utils.get_option(os.path.join(repo, "options", "URanker.yaml"))
    options["model"]["resume_ckpt_path"] = os.path.join(
        repo, "checkpoints", "URanker_ckpt.pth"
    )
    model = utils.build_model(options["model"])
    rows = []
    with torch.no_grad():
        for method, pred_dir in job["preds"].items():
            for image_name in list_images(pred_dir):
                image = Image.open(os.path.join(pred_dir, image_name)).convert("RGB")
                width, height = image.size
                image = transforms.Resize((height // 2, width // 2))(image)
                tensor = transforms.ToTensor()(image).cuda().unsqueeze(0)
                inputs = utils.preprocessing(tensor)
                value = model(**inputs)["final_result"][0][0][0]
                rows.append((method, image_name, float(value)))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
