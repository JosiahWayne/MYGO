# MYGO: Multi-laYer Geometry Occlusion ControlNet


<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
<!-- [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) -->
<!-- [![Arxiv](https://img.shields.io/badge/arXiv-2501.XXXXX-b31b1b.svg)](https://arxiv.org/) -->
[**Yanhao Li**](https://josiahwayne.github.io/)<sup></sup> · [**Zhuoyan Yu**](https://zhuoyan-yu.github.io/)<sup></sup>
</div>

This repository contains the official implementation code for **MYGO** (*Multi-laYer Geometry Occlusion ControlNet*), a depth-conditioned ControlNet variant designed for geometry-aware image generation.



## 📖 Introduction

We start from a standard depth ControlNet for Stable Diffusion and address the following questions:

> 1. Does the choice of **depth encoding** change how a depth ControlNet behaves?
> 2. If we provide more **explicit depth + occlusion guidance**, can the model generate images with superior geometry?

**MYGO** replaces the conventional 1-channel depth map with an explicit multi-layer representation consisting of:
- **$1 \times$** Raw normalized depth map
- **$K \times$** Ordinal depth layers (log-spaced thresholds)
- **$1 \times$** Occlusion boundary map (Sobel-based)

We investigate the impact of this representation on:
- **Geometry-aware metrics**: SILog, AbsRel, $\delta_1$, and Occlusion F1.
- **Image quality**: FID (Fréchet Inception Distance).
- **Training dynamics**: Stability versus collapse during extended training.

---

## 🛠️ Environment & Setup

We recommend using Python 3.10+ and PyTorch with CUDA support.


### 1. Installation

#### 1. Create environment
```
conda env create -f environment.yaml
conda activate mygo
```
#### 2. Install PyTorch (Essential step!)
For CUDA 12.x:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
For CUDA 11.8:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
### 2. Optional Configuration

If you are in a region with slow network access to Hugging Face:

```bash
export HF_ENDPOINT=[https://hf-mirror.com](https://hf-mirror.com)
```

For CUDA memory tuning (helps with VRAM fragmentation):

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb=256
```

---

## 📂 Repository Structure

```text
.
├── configs/
│   ├── baseline.yaml        # 1-ch depth ControlNet
|   ├── mygo_0ob.yaml        # MYGO without occlusion loss
│   ├── mygo_ob.yaml      # MYGO (multi-layer depth + occlusion)
│   └── mygo_ob_geo.yaml  # MYGO + geometry-aware loss
├── scripts/
│   ├── make_coco_subset.py  # Build COCO subset & captions.jsonl
│   ├── depth_precompute.py  # Run DepthAnything -> depth npz
│   ├── build_condition.py   # Build cond npz (baseline / MYGO)
│   ├── sanity_check.py      # Check image/cond alignment
│   ├── run_experiment.py    # Train + FID pipeline
│   ├── calc_fid.py          # Standalone FID computation
│   ├── sample_baseline.py   # Visualize baseline ControlNet
│   ├── vis_depth.py          # Visualize precomputed depth maps
│   ├── vis_condition.py     # Visualize condition maps
│   └── sample_ordinal.py    # Visualize MYGO ControlNet
├── src/
│   ├── datasets/            # PairedCOCODataset logic
│   ├── models/              # ControlNet and DepthAnything wrapper
│   ├── training/            # Training loops
│   └── utils/               # Geometry, losses, and FID utils
└── data/                    # Dataset directory (created by pipeline)
```

---

## 🚀 End-to-End Pipeline

All commands assume you are at the repository root.

### 1. Data Preparation

We require a data layout containing raw images, captions, precomputed depth, and condition maps.

**Step 1.1: Build COCO Subset**
Creates `data/images` and `data/captions.jsonl`.

```bash
python -m scripts.make_coco_subset
```

**Step 1.2: Precompute Depth**
Runs **DepthAnything** to generate normalized depth maps ().

```bash
python -m scripts.depth_precompute \
  --images_dir data \
  --captions data/captions.jsonl \
  --out_dir data/depth \
  --size 512
```

**Step 1.3: Build Condition Maps**
Convert raw depth into model-specific conditioning tensors.

* **For Baseline (1-Channel):**
```bash
python -m scripts.build_condition \
  --depth_dir data/depth \
  --out_dir data/cond/baseline \
  --mode raw_depth
```


*Output shape:* 
* **For MYGO (Multi-Layer + Occlusion):**
```bash
python -m scripts.build_condition \
  --depth_dir data/depth \
  --out_dir data/cond/ordinal_ob \
  --mode ordinal_ob \
  --K 16
```


*Output shape:*  (Raw + Ordinal + Boundary)

*(Optional) Sanity Check:*

```bash
python -m scripts.sanity_check
```

---

### 2. Training

You can train the baseline or the MYGO variants using the provided configs.

**Train Baseline:**

```bash
torchrun --nproc_per_node=8 -m src.training.train_controlnet_ddp \
  --config configs/baseline.yaml \
```

**Train MYGO:**

```bash
# Standard MYGO (ob loss)
torchrun --nproc_per_node=8 -m src.training.train_controlnet_ddp \
  --config configs/mygo_ob.yaml

# MYGO with Geometry Loss
torchrun --nproc_per_node=8 -m src.training.train_controlnet_ddp \
  --config configs/mygo_ob_geo.yaml
```

*Checkpoints will be saved to `outputs/` as defined in the yaml files.*

---

### 3. Evaluation & Sampling

**Quick Visual Check:**
Visualize specific samples to verify generation quality.

```bash
# Baseline
python -m scripts.sample_baseline \
  --ckpt outputs/baseline/ckpt_final.pt \
  --cond_dir data/cond/baseline \
  --captions data/captions.jsonl \
  --out_dir outputs/baseline_samples --idx 0

# MYGO
python -m scripts.sample_ordinal \
  --config configs/ordinal_ob.yaml \
  --ckpt outputs/ordinal_ob/ckpt_final.pt \
  --cond_dir data/cond/ordinal_ob \
  --captions data/captions.jsonl \
  --out_dir outputs/ordinal_samples --idx 0
```



<!-- ## 📝 Citation

If you use MYGO or this codebase in your work, please cite:

```bibtex
@misc{li2025mygo,
  title  = {MYGO: Multi-laYer Geometry Occlusion ControlNet},
  author = {Yanhao Li and Zhuoyan Yu},
  year   = {2025},
  note   = {Course project report},
}
``` -->

## 🙏 Acknowledgements

* **Stable Diffusion** and **ControlNet** implementations are based on `diffusers`.
* Depth estimation utilizes [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3).
* This project was completed as part of a course final project.
* Thanks to the course instructors(Saining Xie) and TAs for their support and guidance.
