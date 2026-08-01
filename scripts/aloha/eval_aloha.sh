#!/usr/bin/env bash
# Run ALOHA ACT inference/eval from the terminal (the gym-aloha equivalent of the
# OpenArm run_inference.sh — but ONE command, no policy-server/dora needed).
#
# Usage:
#   bash scripts/eval_aloha.sh                 # 10 episodes, transfer-cube, pretrained
#   bash scripts/eval_aloha.sh 20              # 20 episodes
#   bash scripts/eval_aloha.sh 20 AlohaInsertion-v0   # different task
#   POLICY=path/to/your/model bash scripts/eval_aloha.sh   # eval YOUR model
#
# Saves: outputs/eval_aloha_run/eval_info.json + videos/eval_episode_*.mp4
#        (video-saving is capped at the first ~10 episodes by lerobot).
set -euo pipefail

N_EPISODES="${1:-10}"
TASK="${2:-AlohaTransferCube-v0}"
POLICY="${POLICY:-lerobot/act_aloha_sim_transfer_cube_human}"
OUTDIR="${OUTDIR:-outputs/eval_aloha_run}"
# batch = min(n_episodes, 6) parallel envs
BATCH=$(( N_EPISODES < 6 ? N_EPISODES : 6 ))

echo "policy   : $POLICY"
echo "task     : $TASK   episodes: $N_EPISODES   batch: $BATCH"
echo "output   : $OUTDIR   (videos/ + eval_info.json)"
echo "---------------------------------------------------------------"

rm -rf "$OUTDIR"
# openarm_policyserver has lerobot 0.3.3, which loads the OLD-format official model
# natively (0.6.x drops its normalization). MUJOCO_GL=egl = headless offscreen render.
env -u PYTHONPATH MUJOCO_GL=egl conda run --no-capture-output -n openarm_policyserver \
  lerobot-eval \
    --policy.path="$POLICY" \
    --env.type=aloha --env.task="$TASK" \
    --eval.n_episodes="$N_EPISODES" --eval.batch_size="$BATCH" \
    --output_dir="$OUTDIR"

echo "---------------------------------------------------------------"
echo "Done. Watch the picks:  $OUTDIR/videos/"
ls "$OUTDIR/videos/" 2>/dev/null || true
