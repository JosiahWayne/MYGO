import os
import glob
import numpy as np
import matplotlib.pyplot as plt

in_dir = "data/depth"
out_dir = "data/depth_png"
os.makedirs(out_dir, exist_ok=True)

npz_files = sorted(glob.glob(os.path.join(in_dir, "*.npz")))

for f in npz_files:
    i = 0
    if i ==5:
        break
    data = np.load(f)
    depth = np.squeeze(data["depth"])
    vmin, vmax = np.percentile(depth, [2, 98])
    depth_clamped = np.clip((depth - vmin) / (vmax - vmin + 1e-8), 0, 1)
    depth_uint8 = (depth_clamped * 255).astype(np.uint8)
    base = os.path.splitext(os.path.basename(f))[0]
    out_path = os.path.join(out_dir, base + "_depth.png")
    plt.imsave(out_path, depth_uint8, cmap="magma")
    print("saved:", out_path)
    i += 1