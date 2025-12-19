# src/utils/geometry.py
import torch
import torch.nn.functional as F
import math

@torch.no_grad() # log original version
def sid_ordinal(D, K=16, eps=1e-6):
    """D: [B,1,H,W] in [0,1] -> [B,K,H,W] ordinal encoding."""
    edges = torch.logspace(start=-3, end=0, steps=K, device=D.device)
    edges = (edges - edges.min())/(edges.max()-edges.min()+eps)
    # D: [B,1,H,W], edges: [1,K,1,1] -> broadcast to [B,K,H,W]
    C = (D >= edges.view(1, K, 1, 1)).float()
    return C

@torch.no_grad()
def occlusion_boundary(D, thr=0.1):
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=D.dtype, device=D.device).view(1,1,3,3)
    sobel_y = sobel_x.transpose(-1,-2)
    gx = F.conv2d(D, sobel_x, padding=1)
    gy = F.conv2d(D, sobel_y, padding=1)
    mag = (gx**2 + gy**2).sqrt()
    m = mag / (mag.amax(dim=[2,3], keepdim=True) + 1e-6)
    B = (m > thr).float()
    return B

@torch.no_grad()
def build_condition(depth01, mode: str = "raw_depth", K: int = 16):
    if mode == "raw_depth":
        return depth01 # [B,1,H,W]
    elif mode == "ordinal_ob":
        C_ord = sid_ordinal(depth01, K)
        C_ob  = occlusion_boundary(depth01)
        return torch.cat([depth01, C_ord, C_ob], dim=1)
    else:
        raise ValueError(f"Unknown mode: {mode}")