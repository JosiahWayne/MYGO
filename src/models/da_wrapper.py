# src/models/da_wrapper.py

from dataclasses import dataclass
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

# Depth Anything 3 dependencies
#        git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
#        cd Depth-Anything-3
#        pip install -e .
try:
    from depth_anything_3.api import DepthAnything3
except ImportError as e:
    raise ImportError(
        "Cannot import depth_anything_3. "
        "Please install Depth Anything 3:\n"
        "  git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git\n"
        "  cd Depth-Anything-3\n"
        "  pip install -e ."
    ) from e


@dataclass
class DAOutput:
    depth: torch.Tensor
    feats: Optional[List[torch.Tensor]] = None


class DepthAnythingWrapper(nn.Module):
    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        default_repo: str = "depth-anything/da3-large",
    ):
        super().__init__()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model_id = ckpt_path or default_repo
        self.model = DepthAnything3.from_pretrained(self.model_id, local_files_only=True)
        self.model = self.model.to(device=self.device).eval()
        self.to_pil = ToPILImage()

    @torch.no_grad()
    def forward(self, img01: torch.Tensor, return_feats: bool = False) -> DAOutput:
        assert img01.dim() == 4 and img01.size(1) == 3, "img01 should be [B,3,H,W]"
        B, _, H, W = img01.shape
        pil_list = [self.to_pil(t.cpu()) for t in img01]
        prediction = self.model.inference(pil_list)
        depth = torch.from_numpy(prediction.depth).unsqueeze(1)  # [B,1,h,w]
        depth = depth.to(self.device)
        if depth.shape[-2:] != (H, W):
            depth = F.interpolate(
                depth,
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
        d_min = depth.amin(dim=[2, 3], keepdim=True)
        d = depth - d_min
        d_max = d.amax(dim=[2, 3], keepdim=True)
        d = d / (d_max + 1e-6)

        return DAOutput(depth=d, feats=None)
