"""Twice-Mixing metric adapter."""
import glob
import os

import torch
from common import load_job, parse_args, write_rows
from data import get_eval_set
from torch.utils.data import DataLoader
from vgg16 import vgg16


def main():
    args = parse_args()
    job = load_job(args.job)
    repo = os.path.join(job["base"], "uies_eval", "metrics", "Twice-Mixing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = vgg16().to(device)
    checkpoint = glob.glob(os.path.join(repo, "Twice-Mixing-model.pth"))[0]
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()
    rows = []
    with torch.no_grad():
        for method, pred_dir in job["preds"].items():
            loader = DataLoader(
                dataset=get_eval_set(pred_dir), batch_size=1, shuffle=False, num_workers=2
            )
            for batch in loader:
                tensor, image_name = batch[0], batch[1]
                value = model(tensor.to(device)).squeeze().cpu().item()
                if isinstance(image_name, (list, tuple)):
                    image_name = image_name[0]
                rows.append((method, str(image_name), value))
    write_rows(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
