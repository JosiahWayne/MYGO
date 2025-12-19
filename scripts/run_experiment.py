# scripts/run_experiment.py
import argparse
from pathlib import Path

import yaml

from src.training.train_controlnet import main as train_main
from scripts.calc_fid import run_fid
import wandb

def main(args: argparse.Namespace) -> None:
    # 1. load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # 2. training
    if not args.skip_train:
        train_main(cfg)

    # 3. FID
    if args.with_fid:
        train_cfg = cfg.get("train", {})
        out_dir = Path(train_cfg.get("output_dir", "outputs/run"))
        ckpt_path = Path(args.ckpt) if args.ckpt is not None else (out_dir / "ckpt_final.pt")
        fake_dir = Path(args.fid_fake_dir) if args.fid_fake_dir is not None else (out_dir / "fid_samples")
        fid_value = run_fid(
            cfg=cfg,
            ckpt=str(ckpt_path),
            captions=args.captions,
            cond_dir=args.cond_dir,
            images_root=args.images_root,
            fake_dir=str(fake_dir),
            num_samples=args.num_fid_samples,
            steps=args.sampling_steps,
            guidance=args.guidance,
            fid_batch_size=args.fid_batch_size,
            fid_device=args.fid_device,
            generate=not args.no_generate_fid,
        )
        try:
            if wandb.run is not None:
                wandb.log({"metric/fid": fid_value})
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)

    # training control
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--ckpt", type=str, default=None)

    # FID control
    ap.add_argument("--with_fid", action="store_true")
    ap.add_argument("--fid_fake_dir", type=str, default=None)
    ap.add_argument("--num_fid_samples", type=int, default=500)
    ap.add_argument("--sampling_steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--fid_batch_size", type=int, default=32)
    ap.add_argument("--fid_device", type=str, default=None)
    ap.add_argument("--no_generate_fid", action="store_true")

    # optional overrides of data paths
    ap.add_argument("--captions", type=str, default=None)
    ap.add_argument("--cond_dir", type=str, default=None)
    ap.add_argument("--images_root", type=str, default=None)

    args = ap.parse_args()
    main(args)
