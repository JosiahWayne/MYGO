# scripts/calc_fid.py
import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
import yaml
from tqdm import tqdm

import sys 
sys.path.append("/root/occl-depth-diffusion")

from src.utils.fid import calculate_fid_given_paths
from src.models.ordinal_controlnet import OrdinalControlNet

@torch.no_grad()
def generate_samples(
    model: OrdinalControlNet,
    captions_path: Path,
    cond_dir: Path,
    fake_dir: Path,
    num_samples: int,
    steps: int,
    guidance: float,
    sample_batch_size: int = 8,
) -> None:
    fake_dir.mkdir(parents=True, exist_ok=True)

    with captions_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    num_samples = min(num_samples, len(lines))
    print(f"[FID] Generating {num_samples} samples with batch={sample_batch_size}...")

    indices = list(range(num_samples))
    for start in tqdm(range(0, num_samples, sample_batch_size)):
        cur_ids = indices[start:start + sample_batch_size]

        cond_list = []
        prompts = []
        stems = []

        for i in cur_ids:
            j = json.loads(lines[i])
            rel_img = j["image"]
            prompt = j.get("text", "a photo")

            stem = Path(rel_img).stem
            cond_path = cond_dir / f"{stem}.npz"
            data = np.load(cond_path)
            cond_np = data["cond"]  # [C,H,W]

            cond_list.append(torch.from_numpy(cond_np).float())
            prompts.append(prompt)
            stems.append(stem)

        cond = torch.stack(cond_list, dim=0).to(model.device)  # [B,C,H,W]

        imgs01 = model.sample(
            cond=cond,
            prompts=prompts,              # len == B
            num_inference_steps=steps,
            guidance_scale=guidance,
        )  # [B,3,H,W] in [0,1]

        imgs01 = imgs01.clamp(0, 1).cpu()

        for k, stem in enumerate(stems):
            img = imgs01[k].permute(1, 2, 0).numpy()
            img = (img * 255).astype("uint8")
            pil_img = Image.fromarray(img)
            save_path = fake_dir / f"fake_{cur_ids[k]:05d}.png"
            pil_img.save(save_path)

        print(f"[FID] Generated {min(start + sample_batch_size, num_samples)}/{num_samples} images")


@torch.no_grad()
def run_fid(
    cfg: dict,
    ckpt: str,
    captions: Optional[str] = None,
    cond_dir: Optional[str] = None,
    images_root: Optional[str] = None,
    fake_dir: str = "outputs/fid_fakes",
    num_samples: int = 500,
    steps: int = 15,
    guidance: float = 7.5,
    fid_batch_size: int = 32,
    fid_device: Optional[str] = None,
    generate: bool = True,
) -> float:
    if fid_device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(fid_device)
    print("[FID] Building OrdinalControlNet...")
    model = OrdinalControlNet(cfg, device)
    model.load_controlnet(ckpt)
    model.eval()
    data_cfg = cfg.get("data", {})
    captions_path = Path(captions or data_cfg["captions_jsonl"])
    cond_dir_path = Path(cond_dir or data_cfg["cond_dir"])
    images_root_path = Path(images_root or data_cfg["images_root"])
    real_dir = images_root_path / "images"
    fake_dir_path = Path(fake_dir).expanduser()
    if generate:
        generate_samples(
            model=model,
            captions_path=captions_path,
            cond_dir=cond_dir_path,
            fake_dir=fake_dir_path,
            num_samples=num_samples,
            steps=steps,
            guidance=guidance,
        )
    print("[FID] Computing FID...")
    fid_value = calculate_fid_given_paths(
        paths=[str(real_dir), str(fake_dir_path)],
        batch_size=fid_batch_size,
        device=str(device),
        dims=2048,
        num_workers=4,
    )
    print(f"[FID] FID = {fid_value:.4f}")
    return float(fid_value)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="训练用的 config yaml")
    ap.add_argument("--ckpt", type=str, required=True, help="训练好的 controlnet ckpt")

    ap.add_argument("--captions", type=str, default=None)
    ap.add_argument("--cond_dir", type=str, default=None)
    ap.add_argument("--images_root", type=str, default=None)
    ap.add_argument("--fake_dir", type=str, default="outputs/fid_fakes")

    ap.add_argument("--num_samples", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--guidance", type=float, default=7.5)

    ap.add_argument("--fid_batch_size", type=int, default=32)
    ap.add_argument("--fid_device", type=str, default=None)
    ap.add_argument("--no_generate", action="store_true")

    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    run_fid(
        cfg=cfg,
        ckpt=args.ckpt,
        captions=args.captions,
        cond_dir=args.cond_dir,
        images_root=args.images_root,
        fake_dir=args.fake_dir,
        num_samples=args.num_samples,
        steps=args.steps,
        guidance=args.guidance,
        fid_batch_size=args.fid_batch_size,
        fid_device=args.fid_device,
        generate=not args.no_generate,
    )

if __name__ == "__main__":
    main()
