"""PAQ2PIQ metric adapter."""
import os

import cv2
import pyiqa
import torch
from common import list_images, load_job, parse_args, write_rows


def main():
    args = parse_args()
    job = load_job(args.job)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = pyiqa.create_metric("paq2piq", device=device)
    rows = []
    with torch.no_grad():
        for model, pred_dir in job["preds"].items():
            for image_name in list_images(pred_dir):
                image = cv2.imread(os.path.join(pred_dir, image_name), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                tensor = torch.from_numpy(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                rows.append((model, image_name, float(metric(tensor))))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
