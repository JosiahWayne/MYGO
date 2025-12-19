# scripts/depth_precompute.py
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from src.models.da_wrapper import DepthAnythingWrapper

@torch.no_grad()
def load_image(path, size=512):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BICUBIC)
    t = T.ToTensor()(img)  # [3,H,W] in [0,1]
    return t

@torch.no_grad()
def main(args):
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    da = DepthAnythingWrapper(ckpt_path=args.da_ckpt)

    # Read captions.jsonl (image paths)
    items = []
    with open(args.captions, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            items.append((j["image"], j.get("text", "")))

    for rel_img, _ in items:
        img_path = Path(args.images_dir) / rel_img
        stem = Path(rel_img).stem
        x = load_image(img_path, size=args.size).unsqueeze(0)  # [1,3,H,W]
        out = da(x)
        depth01 = out.depth.cpu().numpy()[0,0]  # [H,W]
        np.savez_compressed(out_dir / f"{stem}.npz", depth=depth01)
        print(f"saved depth -> {stem}.npz")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", type=str, required=True)
    p.add_argument("--captions", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--da_ckpt", type=str, default=None)
    args = p.parse_args()
    main(args)