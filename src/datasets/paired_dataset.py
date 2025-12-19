# src/datasets/paired_dataset.py
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torch.nn.functional as F


class PairedCOCODataset(Dataset):
    def __init__(self, captions_jsonl, images_root, cond_root, resolution=512, mode="raw_depth", req_flip=True):
        self.req_flip = req_flip
        self.items = []
        with open(captions_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                self.items.append((j["image"], j.get("text", "")))
        self.images_root = Path(images_root)
        self.cond_root = Path(cond_root)
        self.res = resolution
        self.mode = mode

    def __len__(self):
        return len(self.items)

    def _load_image(self, path):
        img = Image.open(path).convert("RGB").resize((self.res, self.res), Image.BICUBIC)
        return TF.to_tensor(img)  # [3,H,W] in [0,1]

    def _load_cond(self, stem):
        npz = np.load(self.cond_root / f"{stem}.npz")
        C = torch.from_numpy(npz["cond"]).float()  # [C,H,W]
        if C.shape[-1] != self.res or C.shape[-2] != self.res:
            C = F.interpolate(
                C.unsqueeze(0),           # [1,C,H,W]
                size=(self.res, self.res),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0)                  # [C,H,W]

        return C

    def __getitem__(self, idx):
        rel_img, text = self.items[idx]
        img_path = self.images_root / rel_img
        stem = Path(rel_img).stem
        image = self._load_image(img_path)
        cond = self._load_cond(stem)

        # random hflip (sync both)
        if torch.rand(1).item() < 0.5 and self.req_flip:
            image = torch.flip(image, dims=[2])
            cond = torch.flip(cond, dims=[2])
        return {
            "pixel_values": image * 2.0 - 1.0,  # to [-1,1]
            "cond": cond,                        # [C,H,W] in [0,1]
            "prompt": text,
        }