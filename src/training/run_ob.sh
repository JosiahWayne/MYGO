cd /root/occl-depth-diffusion
torchrun --nproc_per_node=8 -m --master_port=29502 src.training.train_controlnet_ddp \
  --config configs/mygo_0ob.yaml \
