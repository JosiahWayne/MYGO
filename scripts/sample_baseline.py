# scripts/sample_baseline.py
import argparse, json
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from src.models.controlnet_patch import patch_controlnet_cond

def load_cond_npz(cond_path):
    data = np.load(cond_path)
    C = torch.from_numpy(data["cond"]).float()  # [C,H,W]
    return C

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond_dir = Path(args.cond_dir)
    sample_npz = next(cond_dir.glob("*.npz"))
    cond_arr = np.load(sample_npz)["cond"]  # [C,H,W]
    cond_channels = int(cond_arr.shape[0])
    print(f"[sample] Detected condition channels: {cond_channels}")

    baseline_mode = (cond_channels == 1)
    if baseline_mode:
        print("[sample] Baseline mode (1ch depth). Will repeat cond to 3ch before feeding pipeline.")
    else:
        print(f"[sample] Ordinal mode (multi-channel cond: {cond_channels} ch). "
              "Will patch ControlNet cond embedding accordingly.")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    controlnet_pretrained = ControlNetModel.from_pretrained(args.controlnet_name)

    if not baseline_mode:
        patch_controlnet_cond(controlnet_pretrained, cond_channels)

    controlnet_pretrained.load_state_dict(ckpt["controlnet"])
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        args.model_name,
        controlnet=controlnet_pretrained,
    ).to(device)

    pipe.safety_checker = None
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("[sample] Using xformers memory-efficient attention.")
    except Exception as e:
        print("[sample] xformers not available, running without it:", repr(e))
    captions_path = Path(args.captions)
    with captions_path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    idx = args.idx
    j = json.loads(lines[idx])
    rel_img = j["image"]
    prompt = j.get("text", "a photo")

    stem = Path(rel_img).stem
    cond_path = cond_dir / f"{stem}.npz"
    cond = load_cond_npz(cond_path)  # [C,H,W]

    if baseline_mode and cond.shape[0] == 1:
        cond_for_img = cond.repeat(3, 1, 1)  # [3,H,W]
    else:
        if cond.shape[0] >= 3:
            cond_for_img = cond[:3]
        else:
            cond_for_img = cond.repeat(3, 1, 1)

    cond_img = (cond_for_img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    cond_pil = Image.fromarray(cond_img)

    print(f"[sample] Using image {rel_img}")
    print(f"[sample] Prompt: {prompt}")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    out = pipe(
        prompt=prompt,
        image=cond_pil,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=generator,
    )

    gen_img = out.images[0]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"sample_idx{idx}.png"
    gen_img.save(save_path)
    print(f"[sample] Saved sample to {save_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="outputs/baseline/ckpt_final.pt")
    ap.add_argument("--model_name", type=str, default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--controlnet_name", type=str, default="lllyasviel/sd-controlnet-depth")
    ap.add_argument("--captions", type=str, default="data/captions.jsonl")
    ap.add_argument("--cond_dir", type=str, default="data/cond/baseline")
    ap.add_argument("--out_dir", type=str, default="outputs/baseline_samples")
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args)
