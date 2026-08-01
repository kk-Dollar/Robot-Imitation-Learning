#!/usr/bin/env bash
# Download the latest ACT checkpoint that Kaggle trained and pushed to the Hub,
# into the local outputs/ tree, so it can be evaluated in our own sim.
#
# The Kaggle notebook (kaggle/train_act_openarm.ipynb) trains with
# --save_checkpoint_to_hub=true, so every checkpoint lands under
#   https://huggingface.co/<user>/act-openarm-cube-ckpt  ->  checkpoints/<step>/
# each git-tagged with its step. This grabs the highest-numbered one.
#
# Usage (from repo root, ROS2 PYTHONPATH stripped, in the training env):
#   env -u PYTHONPATH conda run -n openarm_pickplace \
#       bash scripts/pull_checkpoint_from_hub.sh <hf-username>/act-openarm-cube-ckpt
#
# You must be logged in to HF first (huggingface-cli login) if the repo is private.
#
# Result: outputs/act_openarm_cube_kaggle/checkpoints/<step>/{pretrained_model,training_state}
# Point the 0.6.x policy server at .../pretrained_model for closed-loop eval.
# (Closed-loop eval must run in THIS sim — the render-gap finding still applies.)

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

CKPT_REPO="${1:-}"
if [ -z "${CKPT_REPO}" ]; then
  echo "ERROR: pass the Hub checkpoint repo id, e.g." >&2
  echo "  bash scripts/pull_checkpoint_from_hub.sh your-username/act-openarm-cube-ckpt" >&2
  exit 1
fi

DEST="${REPO_ROOT}/outputs/act_openarm_cube_kaggle"
mkdir -p "${DEST}"

# Resolve the latest checkpoint path (checkpoints/<max-step>) via lerobot's own
# helper, then snapshot just that subtree.
python3 - "${CKPT_REPO}" "${DEST}" <<'PY'
import sys
from lerobot.utils.hub import find_latest_hub_checkpoint
from huggingface_hub import snapshot_download

repo_id, dest = sys.argv[1], sys.argv[2]
latest = find_latest_hub_checkpoint(repo_id)
if latest is None:
    raise SystemExit(f"No checkpoints found in {repo_id}. Has Kaggle pushed any yet?")
print(f"Latest checkpoint on Hub: {latest}")
snapshot_download(
    repo_id=repo_id,
    repo_type="model",
    allow_patterns=f"{latest}/*",
    local_dir=dest,
)
print(f"Downloaded {latest} -> {dest}/{latest}")
print(f"pretrained_model dir: {dest}/{latest}/pretrained_model")
PY

echo "Done. Latest checkpoint is under ${DEST}/checkpoints/"
