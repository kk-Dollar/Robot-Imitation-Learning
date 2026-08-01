# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Level-1 offline evaluation of our trained ACT checkpoint.

Loads the 0.6.x checkpoint via the canonical processor pipeline
(preprocessor -> predict_action_chunk -> postprocessor), runs it over a random
sample of dataset frames, and reports how far the predicted first action is from
the demonstrated ground-truth action (mean absolute error, in radians).

NOTE: this feeds the model the DATASET's own images, so it measures *did training
converge / reproduce the demos* -- it does NOT test the sim render gap (that's the
closed-loop Level-2 test). A low error here is necessary but not sufficient.

Run:
  env -u PYTHONPATH conda run -n openarm_pickplace python scripts/eval_offline.py
"""

import argparse
from pathlib import Path

import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO_ROOT / "outputs/act_openarm_cube_kaggle/checkpoints/050000/pretrained_model"
DATASET_REPO = "enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot"
DATASET_ROOT = REPO_ROOT / "datasets/openarm-2-cell-pick_up_cube_mujoco-lerobot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--n", type=int, default=500, help="number of random frames to eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt}")

    # --- load policy + processors (the 0.6.x inference contract) ---------------
    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    cfg.pretrained_path = args.ckpt
    policy = get_policy_class(cfg.type).from_pretrained(
        pretrained_name_or_path=args.ckpt, config=cfg
    )
    policy.eval()
    policy.to(device)
    policy.reset()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    print("Policy + processors loaded.")

    # --- dataset (no augmentation; pyav + tolerance to dodge the decode quirks) -
    ds = LeRobotDataset(
        DATASET_REPO,
        root=str(DATASET_ROOT),
        video_backend="pyav",
        tolerance_s=0.05,
    )
    img_keys = [k for k in ds.features if k.startswith("observation.images.")]
    print(f"Dataset frames: {ds.num_frames} | image keys: {img_keys}")

    g = torch.Generator().manual_seed(args.seed)
    idxs = torch.randperm(ds.num_frames, generator=g)[: args.n].tolist()

    abs_errs = []
    with torch.no_grad():
        for j, i in enumerate(idxs):
            item = ds[i]
            batch = {"observation.state": item["observation.state"].unsqueeze(0)}
            for k in img_keys:
                batch[k] = item[k].unsqueeze(0)
            gt_action = item["action"]  # (16,) demonstrated action at this frame

            obs = preprocessor(batch)
            chunk = policy.predict_action_chunk(obs)  # (1, chunk, 16)
            action = postprocessor(chunk)[:, 0, :].squeeze(0).cpu()  # first action

            abs_errs.append((action - gt_action).abs())
            if j < 3:
                print(f"  sample {i}: |pred-gt| mean={((action-gt_action).abs()).mean():.4f}")

    E = torch.stack(abs_errs)  # (n, 16)
    mae = E.mean().item()
    per_dim = E.mean(0)
    # 16-dim = [R_j1..7, R_grip, L_j1..7, L_grip]
    arm_mae = torch.cat([per_dim[0:7], per_dim[8:15]]).mean().item()
    grip_mae = torch.stack([per_dim[7], per_dim[15]]).mean().item()

    print("\n===== OFFLINE RESULTS (mean absolute error, radians) =====")
    print(f"  frames evaluated : {len(abs_errs)}")
    print(f"  overall MAE      : {mae:.4f}")
    print(f"  arm joints MAE   : {arm_mae:.4f}")
    print(f"  gripper MAE      : {grip_mae:.4f}")
    print(f"  per-dim MAE      : {[round(x, 3) for x in per_dim.tolist()]}")
    print("\nReference: pretrained model scored ~0.08-0.10 on dataset images during")
    print("debugging. Similar-or-lower here => training converged and reproduces the")
    print("demos. (This does NOT test the sim render gap; that's the closed-loop test.)")


if __name__ == "__main__":
    main()
