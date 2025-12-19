# scripts/build_condition.py
import argparse
from pathlib import Path
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.utils.geometry import build_condition


def process_one_file(fpath, out_dir, mode, K, compress: bool):
    fpath = Path(fpath)
    data = np.load(fpath)
    # [1,1,H,W]
    D = torch.from_numpy(data["depth"]).float().unsqueeze(0).unsqueeze(0)
    C = build_condition(D, mode=mode, K=K)      # [1,C,H,W]
    C_np = C.squeeze(0).cpu().numpy()          # [C,H,W]

    out_path = out_dir / fpath.name
    if compress:
        np.savez_compressed(out_path, cond=C_np)
    else:
        np.savez(out_path, cond=C_np)

    return str(out_path), C_np.shape


def main(args):
    depth_dir = Path(args.depth_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(depth_dir.glob("*.npz"))
    print(f"[build_condition] Found {len(files)} depth files.")

    if args.num_workers <= 1:
        for f in files:
            out_path, shape = process_one_file(
                f, out_dir, args.mode, args.K, compress=not args.no_compress
            )
            print(f"built cond -> {out_path} with shape {shape}")
    else:
        print(f"[build_condition] Using {args.num_workers} workers...")
        torch.set_num_threads(1)
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futures = [
                ex.submit(
                    process_one_file,
                    str(f),
                    out_dir,
                    args.mode,
                    args.K,
                    not args.no_compress,
                )
                for f in files
            ]
            for fut in as_completed(futures):
                out_path, shape = fut.result()
                print(f"built cond -> {out_path} with shape {shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--mode", type=str,
                    choices=["raw_depth", "ordinal_ob"], default="raw_depth")
    ap.add_argument("--K", type=int, default=16)

    ap.add_argument("--num_workers", type=int, default=128)
    ap.add_argument("--no_compress", default=False, action="store_true")

    args = ap.parse_args()
    main(args)
