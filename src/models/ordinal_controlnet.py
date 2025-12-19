# src/models/ordinal_controlnet.py

import torch
import torch.nn as nn
from pathlib import Path
import numpy as np

from diffusers import AutoencoderKL, UNet2DConditionModel, ControlNetModel, DDPMScheduler, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from src.models.controlnet_patch import patch_controlnet_cond
from src.models.da_wrapper import DepthAnythingWrapper
from src.utils.geometry import occlusion_boundary
from src.utils.losses import solve_scale_shift, silog_loss, boundary_f1_loss

from contextlib import redirect_stdout
import io
loc = True

class OrdinalControlNet(nn.Module):
    def __init__(self, cfg, device, load_da=True):
        super().__init__()
        self.cfg = cfg
        self.device = device
        model_name = cfg["model_name"]
        controlnet_name = cfg["controlnet_name"]
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model_name,
            subfolder="tokenizer",
            local_files_only=loc,
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            model_name,
            subfolder="text_encoder",
            local_files_only=loc,
        )
        self.unet = UNet2DConditionModel.from_pretrained(
            model_name,
            subfolder="unet",
            local_files_only=loc,
        )
        self.controlnet = ControlNetModel.from_pretrained(
            controlnet_name,
            local_files_only=loc,
        )
        vae_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.vae = AutoencoderKL.from_pretrained(
            model_name,
            subfolder="vae",
            torch_dtype=vae_dtype,
            local_files_only=loc,
        )
        self.sample_scheduler = DDIMScheduler.from_pretrained(model_name, subfolder="scheduler", local_files_only=loc)
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
        self.to(device)
        self.freeze_backbone()
        cond_dir = Path(cfg["data"]["cond_dir"])
        sample_npz = next(cond_dir.glob("*.npz"))
        cond_arr = np.load(sample_npz)["cond"]  # [C,H,W]
        cond_channels = int(cond_arr.shape[0])
        print(f"[model] Detected condition channels: {cond_channels}")
        self.baseline_mode = (cond_channels == 1)
        self.cond_channels = cond_channels
        if self.baseline_mode:
            print("[model] Baseline mode: 1ch depth -> repeat to 3ch.")
        else:
            print(f"[model] Ordinal mode: patch controlnet cond to {cond_channels}ch.")
            patch_controlnet_cond(self.controlnet, cond_channels)
        lam_geo = float(cfg.get("loss", {}).get("lam_geo", 0.0))
        lam_ob  = float(cfg.get("loss", {}).get("lam_ob", 0.0))
        self.lam_geo = lam_geo
        self.lam_ob  = lam_ob
        print(f"[model] lam_geo={lam_geo}, lam_ob={lam_ob}")
        if load_da:
            self.da_geo = DepthAnythingWrapper().to(device)
            self.da_geo.eval()
            for p in self.da_geo.parameters():
                p.requires_grad = False
        else:
            print("[model] running without DA")
            self.da_geo = None

    def freeze_backbone(self):
        for m in [self.vae, self.unet, self.text_encoder]:
            for p in m.parameters():
                p.requires_grad = False
        for p in self.controlnet.parameters():
            p.requires_grad = True

    @torch.no_grad()
    def encode_text(self, prompts, max_length=77):
        """
        prompts: list[str] or tuple[str], len = B
        return: [B,77,hidden]
        """
        tok = self.tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = tok.input_ids.to(self.device)
        enc = self.text_encoder(input_ids)[0]
        return enc

    @torch.no_grad()
    def vae_encode(self, imgs):
        imgs = imgs.to(self.device, dtype=self.vae.dtype)
        latents = self.vae.encode(imgs).latent_dist.sample() * 0.18215
        return latents

    @torch.no_grad()
    def latents_to_images01(self, latents_x0):
        latents_vae = latents_x0.to(self.device, dtype=self.vae.dtype)
        imgs = self.vae.decode(latents_vae / 0.18215).sample
        imgs01 = (imgs / 2 + 0.5).clamp(0, 1)
        return imgs01


    def load_controlnet(self, ckpt_path, strict=True, map_location=None):
        if map_location is None:
            map_location = self.device
        ckpt = torch.load(ckpt_path, map_location=map_location)
        state_dict = ckpt["controlnet"]
        self.controlnet.load_state_dict(state_dict, strict=strict)
        print(f"[OrdinalControlNet] Loaded controlnet from {ckpt_path}")

    # ====== For training ======
    def forward_training_step(self, batch):
        imgs = batch["pixel_values"].to(self.device).float()
        cond = batch["cond"].to(self.device).float()
        prompts = batch["prompt"]
        if self.baseline_mode and cond.shape[1] == 1:
            cond = cond.repeat(1, 3, 1, 1)
        latents = self.vae_encode(imgs)          # dtype = self.vae.dtype
        latents = latents.float()

        bsz = latents.size(0)
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=self.device,
            dtype=torch.long,
        )
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        enc = self.encode_text(prompts).to(self.device).float()
        down_res, mid_res = self.controlnet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=enc,
            controlnet_cond=cond,
            return_dict=False,
        )
        model_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=enc,
            down_block_additional_residuals=down_res,
            mid_block_additional_residual=mid_res,
        ).sample

        # 1) diffusion loss
        diff_loss = torch.mean((model_pred - noise) ** 2)

        geo_loss = torch.tensor(0.0, device=self.device)
        ob_loss  = torch.tensor(0.0, device=self.device)

        if (self.lam_geo > 0.0 or self.lam_ob > 0.0) and self.da_geo is not None:
            with torch.no_grad():
                alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps]
                sqrt_alpha = alphas_cumprod.sqrt().view(-1,1,1,1)
                sqrt_one_minus_alpha = (1.0 - alphas_cumprod).sqrt().view(-1,1,1,1)
                latents_x0 = (noisy_latents - sqrt_one_minus_alpha * model_pred) / sqrt_alpha
                latents_x0 = latents_x0.detach()

                imgs_pred01 = self.latents_to_images01(latents_x0)

                f = io.StringIO()
                with redirect_stdout(f):
                    da_out = self.da_geo(imgs_pred01)

                D_pred = da_out.depth  # [B,1,H,W] in [0,1]

            D_cond = cond[:, :1, :, :]

            if self.lam_geo > 0.0:
                D_pred_aligned = solve_scale_shift(D_pred, D_cond)
                geo_loss = silog_loss(D_pred_aligned, D_cond)

            if self.lam_ob > 0.0:
                OB_cond = occlusion_boundary(D_cond)
                OB_pred = occlusion_boundary(D_pred)
                ob_loss = boundary_f1_loss(OB_pred, OB_cond)

        total_loss = diff_loss + self.lam_geo * geo_loss + self.lam_ob * ob_loss

        log = dict(
            diff=float(diff_loss.item()),
            geo=float(geo_loss.item()),
            ob=float(ob_loss.item()),
            total=float(total_loss.item()),
        )
        return total_loss, log

    # ====== For sampling ======
    @torch.no_grad()
    def sample(self, cond, prompts, num_inference_steps=50, guidance_scale=7.5, generator=None):
        """
        cond: [B,C,H,W] tensor, 值域 [0,1]（你的 depth/ordinal）
        prompts: list[str] 长度 B
        return: imgs01: [B,3,H,W] in [0,1]
        """
        self.eval()

        dtype = self.controlnet.dtype
        cond = cond.to(self.device, dtype=dtype)
        B, C, H, W = cond.shape

        if self.baseline_mode and C == 1:
            cond = cond.repeat(1, 3, 1, 1)

        text_emb = self.encode_text(prompts).to(self.device, dtype=dtype)

        if guidance_scale > 1.0:
            uncond_emb = self.encode_text([""] * B).to(self.device, dtype=dtype)
            # cat in batch dim: [2B,77,hidden]
            text_emb = torch.cat([uncond_emb, text_emb], dim=0)

        assert H % 8 == 0 and W % 8 == 0, "H,W should be divisible by 8."
        if generator is None:
            latents = torch.randn(
                (B, 4, H // 8, W // 8),
                device=self.device,
                dtype=dtype,
            )
        else:
            latents = torch.randn(
                (B, 4, H // 8, W // 8),
                device=self.device,
                dtype=dtype,
                generator=generator,
            )

        model_name = self.cfg["model_name"]

        scheduler = self.sample_scheduler

        scheduler.set_timesteps(num_inference_steps, device=self.device)
        latents = latents * scheduler.init_noise_sigma

        for t in scheduler.timesteps:
            if guidance_scale > 1.0:
                latent_model_input = torch.cat([latents] * 2, dim=0)
                cond_batch = cond.repeat(2, 1, 1, 1)       # [2B,C,H,W]
            else:
                latent_model_input = latents
                cond_batch = cond

            down_res, mid_res = self.controlnet(
                latent_model_input,
                t,
                encoder_hidden_states=text_emb,
                controlnet_cond=cond_batch,
                return_dict=False,
            )
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_emb,
                down_block_additional_residuals=down_res,
                mid_block_additional_residual=mid_res,
            ).sample  # [B or 2B,4,h,w]

            if guidance_scale > 1.0:
                noise_uncond, noise_text = noise_pred.chunk(2, dim=0)  # [B,...] each
                noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

            latents = scheduler.step(noise_pred, t, latents).prev_sample

        # decode
        latents_vae = latents.to(self.device, dtype=self.vae.dtype)
        imgs = self.vae.decode(latents_vae / 0.18215).sample
        imgs01 = (imgs / 2 + 0.5).clamp(0, 1)
        return imgs01