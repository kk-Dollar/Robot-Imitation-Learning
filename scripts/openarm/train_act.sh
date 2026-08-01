#!/usr/bin/env bash
# Train a fresh ACT policy on the OpenArm pick-up-cube dataset with lerobot 0.6.1.
#
# Key choices for this project:
#   - image augmentation ENABLED (--dataset.image_transforms.enable=true): the
#     pretrained model had it OFF; we turn it on to make the policy robust to the
#     render/appearance gap between the dataset's images and our current sim.
#   - AMP + batch size 2: fits the 8 GB (RTX 3070 Ti) budget (~5 GB used).
#   - --tolerance_s=0.05: works around a torchcodec frame-timestamp quirk in this
#     dataset (parquet timestamps are clean; the decoder returns a frame 1 step
#     off, which the ultra-tight 1e-4 default rejects).
#
# Run in the openarm_pickplace env, with the ROS2 PYTHONPATH stripped:
#   env -u PYTHONPATH conda run -n openarm_pickplace bash scripts/train_act.sh
#
# Monitor:   tail -f outputs/act_openarm_cube/train.log   (if you tee it)
# Resume:    add --resume=true (keeps same --output_dir)
# Checkpoints land in outputs/act_openarm_cube/checkpoints/<step>/ ; `last` is newest.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# 8 GB VRAM is tight (batch 2 + 3 camera encoders ≈ 5.9 GB; ~270 MB headroom with
# the default allocator). expandable_segments reduces reserved/fragmented memory
# so an unattended overnight run has comfortable headroom and won't OOM on a spike.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Unbuffered so the tee'd log is tailable live (Python block-buffers when piped).
export PYTHONUNBUFFERED=1

lerobot-train \
  --dataset.repo_id=enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot \
  --dataset.root="${REPO_ROOT}/datasets/openarm-2-cell-pick_up_cube_mujoco-lerobot" \
  --dataset.image_transforms.enable=true \
  --tolerance_s=0.05 \
  --policy.type=act \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --batch_size=2 \
  --steps=100000 \
  --num_workers=4 \
  --log_freq=250 \
  --save_freq=10000 \
  --wandb.enable=false \
  --job_name=act_openarm_cube \
  --output_dir="${REPO_ROOT}/outputs/act_openarm_cube"
