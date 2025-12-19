# src/models/controlnet_patch.py
import torch
import torch.nn as nn

def patch_controlnet_cond(controlnet: nn.Module, new_in_channels: int):
    if not hasattr(controlnet, "controlnet_cond_embedding"):
        raise RuntimeError("ControlNet has no attribute 'controlnet_cond_embedding'.")
    emb = controlnet.controlnet_cond_embedding
    target_conv = getattr(emb, "conv_in", None)
    if target_conv is None:
        for m in emb.modules():
            if isinstance(m, nn.Conv2d):
                target_conv = m
                break

    if target_conv is None:
        raise RuntimeError("Could not locate a Conv2d inside controlnet_cond_embedding to patch.")

    old = target_conv
    if old.in_channels == new_in_channels:
        print(f"[patch_controlnet_cond] in_channels already {new_in_channels}, skip patch.")
        return

    print(f"[patch_controlnet_cond] Patching cond Conv2d: {old.in_channels} -> {new_in_channels}")
    new = nn.Conv2d(
        in_channels=new_in_channels,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=(old.bias is not None),
    ).to(old.weight.device)

    with torch.no_grad():
        new.weight.zero_()
        num_common = min(old.in_channels, new_in_channels)
        new.weight[:, :num_common] = old.weight[:, :num_common]
        if new_in_channels > old.in_channels:
            mean_k = old.weight.mean(dim=1, keepdim=True)  # [out_ch,1,k,k]
            new.weight[:, num_common:] = mean_k.repeat(1, new_in_channels - num_common, 1, 1)

        if old.bias is not None:
            new.bias.copy_(old.bias)

    replaced = False
    for name, module in emb.named_modules():
        for child_name, child in module.named_children():
            if child is old:
                setattr(module, child_name, new)
                replaced = True
                print(f"[patch_controlnet_cond] Replaced {name}.{child_name}")
                break
        if replaced:
            break

    if not replaced:
        if hasattr(emb, "conv_in"):
            emb.conv_in = new
            print("[patch_controlnet_cond] Replaced emb.conv_in directly")
        else:
            raise RuntimeError("Failed to replace the cond conv in controlnet_cond_embedding.")
