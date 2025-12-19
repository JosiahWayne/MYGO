# scripts/vis_condition.py
# used to visualize the condition .npz files generated
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def visualize_one(cond_path: Path, out_dir: Path, max_cols: int = 6):
    data = np.load(cond_path)
    cond = data["cond"]          # [C,H,W]
    C, H, W = cond.shape
    print(f"[viz] {cond_path.name}: shape={cond.shape}")
    means = cond.reshape(C, -1).mean(axis=1)
    nonzero_ratio = (cond.reshape(C, -1) > 0).mean(axis=1)
    print("  channel | mean    | >0 ratio")
    for i in range(C):
        print(f"  {i:7d} | {means[i]:.4f} | {nonzero_ratio[i]:.4f}")
    n_cols = min(max_cols, C)
    n_rows = int(np.ceil(C / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3 * n_cols, 3 * n_rows),
        squeeze=False
    )

    for idx in range(n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        ax = axes[r][c]
        ax.axis("off")
        if idx >= C:
            continue
        ch = cond[idx]
        ch_min = ch.min()
        ch_max = ch.max()
        if ch_max > ch_min:
            ch_vis = (ch - ch_min) / (ch_max - ch_min)
        else:
            ch_vis = np.zeros_like(ch)
        ax.imshow(ch_vis, cmap="gray")
        ax.set_title(f"ch {idx}\nmean={means[idx]:.3f}, nz={nonzero_ratio[idx]:.2f}",
                     fontsize=8)
    fig.suptitle(cond_path.name, fontsize=12)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cond_path.stem}_grid.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[viz] saved to {out_path}\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="cond_viz")
    ap.add_argument("--num", type=int, default=4)
    ap.add_argument("--max_cols", type=int, default=6)
    args = ap.parse_args()

    cond_dir = Path(args.cond_dir)
    out_dir = Path(args.out_dir)

    files = sorted(cond_dir.glob("*.npz"))
    if not files:
        print(f"[error] no .npz found in {cond_dir}")
        return

    print(f"[viz] found {len(files)} files in {cond_dir}, visualizing first {args.num}")
    for f in files[:args.num]:
        visualize_one(f, out_dir, max_cols=args.max_cols)

if __name__ == "__main__":
    main()
