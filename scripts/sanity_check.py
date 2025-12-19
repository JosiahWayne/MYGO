# scripts/sanity_check.py
from pathlib import Path
import numpy as np

# Quick check: do cond files align with images? Are shapes as expected?

images_dir = Path("data/images")
cond_dir   = Path("data/cond/baseline")

img_stems = {p.stem for p in images_dir.glob("*.jpg")} | {p.stem for p in images_dir.glob("*.png")}
cond_stems = {p.stem for p in cond_dir.glob("*.npz")}

missing = img_stems - cond_stems
if missing:
    print("Missing cond for:", list(sorted(missing))[:10], "...")
else:
    print("All images have cond.")

# Inspect one cond
any_npz = next(iter(cond_dir.glob("*.npz")))
arr = np.load(any_npz)["cond"]  # [C,H,W]
print("Sample cond shape:", arr.shape)