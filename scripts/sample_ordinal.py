# scripts/sample_ordinal.py

import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import yaml
from src.models.ordinal_controlnet import OrdinalControlNet

@torch.no_grad()
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.cond_dir is not None:
        cfg.setdefault("data", {})
        cfg["data"]["cond_dir"] = args.cond_dir

    model = OrdinalControlNet(cfg, device)
    model.load_controlnet(args.ckpt)
    model.eval()

    captions_path = Path(args.captions)
    with captions_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    j = json.loads(lines[args.idx])
    rel_img = j["image"]
    prompt = j.get("text", "a photo")

    cond_dir = Path(cfg["data"]["cond_dir"])
    stem = Path(rel_img).stem
    cond_path = cond_dir / f"{stem}.npz"
    cond_np = np.load(cond_path)["cond"]  # [C,H,W]
    cond = torch.from_numpy(cond_np).float().unsqueeze(0)  # [1,C,H,W]

    print(f"[ordinal-sample] Using image {rel_img}")
    print(f"[ordinal-sample] Prompt: {prompt}")
    print(f"[ordinal-sample] Cond path: {cond_path}")

    imgs01 = model.sample(
        cond=cond,
        prompts=[prompt],
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
    )  # [1,3,H,W] in [0,1]

    img = imgs01[0].permute(1, 2, 0).cpu().numpy()  # [H,W,3]
    img = (img * 255).astype("uint8")
    pil_img = Image.fromarray(img)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"ordinal_idx{args.idx}.png"
    pil_img.save(save_path)
    print(f"[ordinal-sample] Saved image to {save_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, default="outputs/ordinal_ob/ckpt_final.pt")

    ap.add_argument("--captions", type=str, default="data/captions.jsonl")
    ap.add_argument("--cond_dir", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default="outputs/ordinal_samples")

    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    args = ap.parse_args()

    main(args)
