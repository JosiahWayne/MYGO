cd /root/occl-depth-diffusion
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 -m --master_port=29503 src.training.train_controlnet_ddp \
  --config configs/baseline.yaml
