cd /root/occl-depth-diffusion
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 -m --master_port=29501 src.training.train_controlnet_ddp \
  --config configs/ordinal_ob_geo.yaml
