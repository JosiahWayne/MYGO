# src/training/train_controlnet_ddp.py
import argparse, yaml
from pathlib import Path
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import wandb

from src.datasets.paired_dataset import PairedCOCODataset
from src.models.ordinal_controlnet import OrdinalControlNet
from scripts.calc_fid import run_fid as run_fid_once

from src.models.da_wrapper import DepthAnythingWrapper
from src.utils.losses import solve_scale_shift, silog_loss, boundary_f1_loss
from src.utils.geometry import occlusion_boundary
import torchvision.utils as vutils

from contextlib import redirect_stdout
import io

from tqdm import tqdm


def normalize_depth(d):
    # d: [B,1,H,W]
    B = d.shape[0]
    d = d.clone()
    d_flat = d.view(B, -1)
    d_min = d_flat.min(dim=1)[0].view(B, 1, 1, 1)
    d_max = d_flat.max(dim=1)[0].view(B, 1, 1, 1)
    d_norm = (d - d_min) / (d_max - d_min + 1e-8)
    return d_norm

def setup_distributed():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
        is_distributed = True
        is_main = (dist.get_rank() == 0)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_distributed = False
        local_rank = 0
        world_size = 1
        is_main = True
    return device, is_distributed, local_rank, world_size, is_main

def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

@torch.no_grad()
def depth_rel_metrics(D_est, D_gt, eps=1e-6):
    # D_est, D_gt: [B,1,H,W]
    D_est = D_est.clamp(min=eps)
    D_gt = D_gt.clamp(min=eps)

    rel = (D_est - D_gt).abs() / D_gt
    abs_rel = rel.mean()

    ratio = torch.max(D_est / D_gt, D_gt / D_est)
    delta1 = (ratio < 1.25).float().mean()

    return abs_rel, delta1

@torch.no_grad()
def eval_geometry_once(
    net,
    cfg,
    device,
    num_samples=256,
    steps=10,
    guidance=7.5,
    batch_size=4,
):
    da_geo = net.da_geo.to(device)
    da_geo.eval()
    for p in da_geo.parameters():
        p.requires_grad = False
    ds = PairedCOCODataset(
        captions_jsonl=cfg["data"]["captions_jsonl"],
        images_root=cfg["data"]["images_root"],
        cond_root=cfg["data"]["cond_dir"],
        resolution=cfg["resolution"],
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    net.eval()
    all_silog, all_absrel, all_delta1, all_ob_f1 = [], [], [], []
    seen = 0
    for batch in dl:
        if seen >= num_samples:
            break

        cond = batch["cond"].to(device)      # [B,C,H,W]
        prompts = batch["prompt"]
        B = cond.size(0)

        if seen + B > num_samples:
            B = num_samples - seen
            cond = cond[:B]
            prompts = prompts[:B]
        seen += B

        imgs01 = net.sample(
            cond=cond,
            prompts=prompts,
            num_inference_steps=steps,
            guidance_scale=guidance,
        )  # [B,3,H,W]

        f = io.StringIO()
        with redirect_stdout(f):
            da_out = da_geo(imgs01)
        D_pred = da_out.depth  # [B,1,H,W]
        D_cond = cond[:, :1]
        D_est = solve_scale_shift(D_pred, D_cond)
        sil = silog_loss(D_est, D_cond)
        absrel, delta1 = depth_rel_metrics(D_est, D_cond)
        OB_gt = occlusion_boundary(D_cond)
        OB_pr = occlusion_boundary(D_est)
        ob_loss = boundary_f1_loss(OB_pr, OB_gt)
        ob_f1 = 1.0 - ob_loss
        all_silog.append(sil.item())
        all_absrel.append(absrel.item())
        all_delta1.append(delta1.item())
        all_ob_f1.append(ob_f1.item())

    metrics = {
        "eval/SILog": float(sum(all_silog) / len(all_silog)),
        "eval/AbsRel": float(sum(all_absrel) / len(all_absrel)),
        "eval/delta1": float(sum(all_delta1) / len(all_delta1)),
        "eval/occ_f1": float(sum(all_ob_f1) / len(all_ob_f1)),
    }
    return metrics

def main(cfg):
    device, is_distributed, local_rank, world_size, is_main = setup_distributed()
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    wandb_cfg = cfg.get("wandb", {})
    use_wandb = wandb_cfg.get("enable", True) and (wandb is not None) and is_main

    if use_wandb:
        wandb.init(
            project=wandb_cfg.get("project", "occl-depth-diffusion"),
            name=wandb_cfg.get("name", None),
            config=cfg,
            mode=wandb_cfg.get("mode", "online"),
        )
        print("[train] wandb logging is enabled on rank 0.")

    model = OrdinalControlNet(cfg, device)
    model.train()

    if is_distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    ds = PairedCOCODataset(
        captions_jsonl=cfg["data"]["captions_jsonl"],
        images_root=cfg["data"]["images_root"],
        cond_root=cfg["data"]["cond_dir"],
        resolution=cfg["resolution"],
    )
    eval_cfg = cfg.get("eval", {})
    vis_indices = eval_cfg.get("vis_indices", [10, 20, 30, 100, 200, 123, 456, 789])

    vis_samples = []
    for idx in vis_indices:
        sample = ds[idx]  # {'cond': ..., 'pixel_values': ..., 'prompt': ...}
        vis_samples.append(sample)

    def get_fixed_vis_batch(device):
        cond_list, prompt_list = [], []
        for s in vis_samples:
            cond_list.append(s["cond"])      # [1,H,W]
            prompt_list.append(s["prompt"])
        cond = torch.stack(cond_list, dim=0).to(device)  # [B,1,H,W] or [B,C,H,W]
        return cond, prompt_list

    if is_distributed:
        sampler = DistributedSampler(
            ds,
            num_replicas=world_size,
            rank=dist.get_rank(),
            shuffle=True,
        )
    else:
        sampler = None

    dl = DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    lr = float(cfg["train"]["lr"])
    if is_distributed:
        controlnet_params = model.module.controlnet.parameters()
    else:
        controlnet_params = model.controlnet.parameters()
    opt = torch.optim.AdamW(controlnet_params, lr=lr)

    total_steps = int(cfg["train"]["steps"])
    log_every = int(cfg["train"].get("log_every", 50))
    save_every = int(cfg["train"].get("save_every", 1000))
    out_dir = Path(cfg["train"].get("output_dir", "outputs/run"))
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ===== FID config =====
    fid_cfg = cfg.get("fid", {})
    fid_every = int(fid_cfg.get("every", 0))
    fid_num_samples = int(fid_cfg.get("num_samples", 0))
    fid_steps = int(fid_cfg.get("steps", 10))
    fid_guidance = float(fid_cfg.get("guidance", 7.5))
    fid_batch_size = int(fid_cfg.get("batch_size", 32))
    fid_device = fid_cfg.get("device", None)
    best_fid = None
    best_fid_step = None

    eval_cfg = cfg.get("eval", {})
    eval_every = int(eval_cfg.get("every", 0))
    eval_num_samples = int(eval_cfg.get("num_samples", 0))
    eval_steps = int(eval_cfg.get("steps", 10))
    eval_guidance = float(eval_cfg.get("guidance", 7.5))
    eval_batch_size = int(eval_cfg.get("batch_size", 4))

    vis_every = int(cfg.get("eval", {}).get("vis_every", 1000))
    vis_num = int(cfg.get("eval", {}).get("vis_num", 8))

    step = 0
    epoch = 0

    while step < total_steps:
        if is_distributed:
            sampler.set_epoch(epoch)
        epoch += 1

        for batch in tqdm(dl, disable=not is_main, desc=f"Step {step}"):
            step += 1
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    if is_distributed:
                        loss, log = model.module.forward_training_step(batch)
                    else:
                        loss, log = model.forward_training_step(batch)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(controlnet_params, max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                if is_distributed:
                    loss, log = model.module.forward_training_step(batch)
                else:
                    loss, log = model.forward_training_step(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(controlnet_params, max_norm=1.0)
                opt.step()

            if (
                is_main and use_wandb
                and vis_every > 0
                and (step % vis_every == 0)
            ):
                with torch.no_grad():
                    model_for_sample = model.module if is_distributed else model
                    model_for_sample.eval()
                    cond_vis, prompts_vis = get_fixed_vis_batch(device)   # cond_vis: [B,C,H,W]
                    vis_steps = int(cfg.get("eval", {}).get("vis_steps", 10))
                    vis_guidance = float(cfg.get("eval", {}).get("vis_guidance", 7.5))
                    gen = torch.Generator(device=device).manual_seed(12345)
                    imgs01 = model_for_sample.sample(
                        cond=cond_vis,
                        prompts=list(prompts_vis),
                        num_inference_steps=vis_steps,
                        guidance_scale=vis_guidance,
                        generator=gen,
                    )  # [B,3,H,W] in [0,1]
                    D_gt = cond_vis[:, :1, :, :]   # [B,1,H,W]
                    f = io.StringIO()
                    with redirect_stdout(f):
                        da_out = model_for_sample.da_geo(imgs01)
                    D_pred = da_out.depth          # [B,1,H,W] in [0,1]
                    model_for_sample.train()

                D_gt_norm   = normalize_depth(D_gt)
                D_pred_norm = normalize_depth(D_pred)

                D_gt_rgb   = D_gt_norm.repeat(1, 3, 1, 1)    # [B,3,H,W]
                D_pred_rgb = D_pred_norm.repeat(1, 3, 1, 1)

                imgs_vis   = imgs01.detach().cpu().clamp(0, 1)
                D_gt_vis   = D_gt_rgb.detach().cpu().clamp(0, 1)
                D_pred_vis = D_pred_rgb.detach().cpu().clamp(0, 1)

                B = imgs_vis.shape[0]

                grid_input = torch.cat(
                    [imgs_vis, D_gt_vis, D_pred_vis],
                    dim=0,
                )
                grid = vutils.make_grid(
                    grid_input,
                    nrow=B,
                    padding=2,
                )

                caption = (
                    "Row1: generated RGB\n"
                    "Row2: GT depth (normalized)\n"
                    "Row3: predicted depth (DepthAnything)"
                )
                wandb.log(
                    {
                        "image/rgb_gt_pred_grid": wandb.Image(
                            grid,
                            caption=caption,
                        )
                    },
                    step=step,
                )

            if is_main and (step % log_every == 0):
                print(
                    f"step {step}/{total_steps} | "
                    f"diff {log['diff']:.4f} | "
                    f"geo {log['geo']:.4f} | "
                    f"ob {log['ob']:.4f} | "
                    f"total {log['total']:.4f}"
                )

            if use_wandb and (step % log_every == 0):
                wandb_log_dict = {
                    "loss/diff": log["diff"],
                    "loss/geo": log["geo"],
                    "loss/ob": log["ob"],
                    "loss/total": log["total"],
                    "optim/lr": opt.param_groups[0]["lr"],
                    "step": step,
                }
                wandb.log(wandb_log_dict, step=step)

            if is_main and (step % save_every == 0):
                state = {
                    "controlnet": (model.module.controlnet.state_dict()
                                   if is_distributed else model.controlnet.state_dict()),
                    "step": step,
                    "cfg": cfg,
                }
                latest_ckpt_path = out_dir / "ckpt_latest.pt"
                torch.save(state, latest_ckpt_path)
                if use_wandb:
                    wandb.log({"ckpt_latest": str(latest_ckpt_path)}, step=step)

            if (
                is_main
                and eval_every > 0
                and eval_num_samples > 0
                and (step % eval_every == 0)
            ):
                net = model.module if is_distributed else model
                print(f"[train] Running geometry eval at step {step}...")

                geom_metrics = eval_geometry_once(
                    net=net,
                    cfg=cfg,
                    device=device,
                    num_samples=eval_num_samples,
                    steps=eval_steps,
                    guidance=eval_guidance,
                    batch_size=eval_batch_size,
                )

                print(
                    "[train][eval] "
                    f"SILog={geom_metrics['eval/SILog']:.4f} | "
                    f"AbsRel={geom_metrics['eval/AbsRel']:.4f} | "
                    f"δ1={geom_metrics['eval/delta1']:.4f} | "
                    f"OccF1={geom_metrics['eval/occ_f1']:.4f}"
                )

                if use_wandb:
                    wandb.log(geom_metrics | {"eval/step": step}, step=step)

            if (
                is_main
                and fid_every > 0
                and fid_num_samples > 0
                and (step % fid_every == 0)
            ):
                fid_ckpt_path = out_dir / "ckpt_fid_tmp.pt"
                torch.save(
                    {
                        "controlnet": (model.module.controlnet.state_dict()
                                       if is_distributed else model.controlnet.state_dict()),
                        "step": step,
                        "cfg": cfg,
                    },
                    fid_ckpt_path,
                )
                print(f"[train] Saved FID checkpoint to {fid_ckpt_path}")

                fid_fake_dir = out_dir / f"fid_step_{step}"

                print(f"[train] Computing FID at step {step}...")
                fid_value = run_fid_once(
                    cfg=cfg,
                    ckpt=str(fid_ckpt_path),
                    fake_dir=str(fid_fake_dir),
                    num_samples=fid_num_samples,
                    steps=fid_steps,
                    guidance=fid_guidance,
                    fid_batch_size=fid_batch_size,
                    fid_device=fid_device,
                    generate=True,
                )
                print(f"[train] FID at step {step}: {fid_value:.4f}")

                if use_wandb:
                    wandb.log(
                        {
                            "metric/fid": fid_value,
                            "metric/fid_step": step,
                        },
                        step=step,
                    )

                if best_fid is None or fid_value < best_fid:
                    best_fid = fid_value
                    best_fid_step = step
                    best_ckpt_path = out_dir / "ckpt_best_fid.pt"
                    torch.save(
                        {
                            "controlnet": (model.module.controlnet.state_dict()
                                            if is_distributed else model.controlnet.state_dict()),
                            "step": step,
                            "cfg": cfg,
                        },
                        best_ckpt_path,
                    )
                    print(f"[train] New best FID {best_fid:.4f} at step {step}, saved to {best_ckpt_path}")
                    if use_wandb:
                        wandb.run.summary["best_fid"] = best_fid
                        wandb.run.summary["best_fid_step"] = best_fid_step

            if step >= total_steps:
                break

    if is_main:
        final_ckpt_path = out_dir / f"ckpt_final.pt"
        torch.save(
            {
                "controlnet": (model.module.controlnet.state_dict()
                               if is_distributed else model.controlnet.state_dict()),
                "step": step,
                "cfg": cfg,
            },
            final_ckpt_path,
        )
        if use_wandb:
            wandb.log({"ckpt_final": str(final_ckpt_path), "final_step": step}, step=step)
            wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    main(cfg)
