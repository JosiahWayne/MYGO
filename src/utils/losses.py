# src/utils/losses.py
import torch

@torch.no_grad()
def solve_scale_shift(Dp, Dg, mask=None, eps=1e-6):
    if mask is None: mask = torch.ones_like(Dg)
    x1 = Dp * mask; x2 = mask
    A11 = (x1 * Dp).sum(dim=[2,3]) + eps
    A12 = (x1).sum(dim=[2,3])
    A22 = (x2).sum(dim=[2,3]) + eps
    b1 = (Dp * Dg * mask).sum(dim=[2,3])
    b2 = (Dg * mask).sum(dim=[2,3])
    det = A11*A22 - A12*A12 + eps
    s = (A22*b1 - A12*b2) / det
    t = (-A12*b1 + A11*b2) / det
    Dp_aligned = s.unsqueeze(-1).unsqueeze(-1)*Dp + t.unsqueeze(-1).unsqueeze(-1)
    return Dp_aligned

def silog_loss(Dp, Dg, mask=None, lam=0.15):
    if mask is None: mask = torch.ones_like(Dg)
    Dp = torch.clamp(Dp, 1e-6, 1)
    Dg = torch.clamp(Dg, 1e-6, 1)
    d = (torch.log(Dp) - torch.log(Dg)) * mask
    n = mask.sum() + 1e-6
    mu = d.sum() / n
    var = (d**2).sum()/n - mu**2
    return var + lam * mu**2

def boundary_f1_loss(B_pred, B_gt, beta=1.0):
    tp = (B_pred*B_gt).sum(); fp = (B_pred*(1-B_gt)).sum(); fn = ((1-B_pred)*B_gt).sum()
    f1 = (1+beta*beta)*tp / ( (1+beta*beta)*tp + beta*beta*fn + fp + 1e-6 )
    return 1 - f1