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

"""Standalone, headless closed-loop probe for OUR trained ACT.

Reproduces the dora deploy path faithfully but with NO dora/socket/viewer, so we
get total visibility.  For each control tick it:

  1. renders the 3 cameras the policy uses (head_left, wrist_left, wrist_right),
     RGB uint8 -> float/255 CHW  -- exactly like the sim node + observer produce;
  2. reads observation.state from qpos (right 8 + left 8), matching the observer's
     right-then-left concatenation;
  3. runs the 0.6.x processor pipeline: preprocessor -> predict_action_chunk ->
     postprocessor;
  4. applies action[0] (16-dim absolute joint targets) to data.ctrl and steps
     physics one control period (receding horizon, re-render+re-query each tick),
     matching --ctrl mode in the sim node.

It logs, per tick: predicted first action, right end-effector site position, the
cube position, and the EE->cube distance.  It also saves a head_left video and
the first/last frames so we can SEE what the policy sees and does.

Run:
  env -u PYTHONPATH MUJOCO_GL=egl conda run --no-capture-output -n openarm_pickplace \
      python scripts/closed_loop_probe.py
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

import openarm_mujoco.v2 as openarm_mujoco  # noqa: E402,F401  (ensure package import path)
from openarm_mujoco.v2 import JointResolver  # noqa: E402

from lerobot.policies.pretrained import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = REPO_ROOT / "outputs/act_openarm_cube_kaggle/checkpoints/050000/pretrained_model"
DEFAULT_XML = REPO_ROOT / "scenes/demo_cube_in_dist.xml"

# CAMERA_KEY_MAP as used at deploy (sim cam name -> model input key).
CAM_MAP = {
    "camera_head_left": "observation.images.head_left",
    "camera_wrist_left": "observation.images.wrist_left",
    "camera_wrist_right": "observation.images.wrist_right",
}


def _dataset_mean_start_state(n_eps=20):
    """Mean 16-dim observation.state at episode start across the dataset."""
    import numpy as _np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(
        "enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot",
        root=str(REPO_ROOT / "datasets/openarm-2-cell-pick_up_cube_mujoco-lerobot"),
        video_backend="pyav", tolerance_s=0.05,
    )
    ep_idx = _np.array(ds.hf_dataset["episode_index"])
    starts = [int(_np.where(ep_idx == e)[0][0]) for e in range(min(n_eps, ds.num_episodes))]
    return _np.stack([ds[s]["observation.state"].numpy() for s in starts]).mean(0)


def arm_qpos(model, data, side):
    """Right/left 8-vector: joints 1..7 then finger_joint1 (matches observer)."""
    q = np.zeros(8, dtype=np.float32)
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_joint{i}")
        if jid >= 0:
            q[i - 1] = data.qpos[model.jnt_qposadr[jid]]
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_finger_joint1")
    if gid >= 0:
        q[7] = data.qpos[model.jnt_qposadr[gid]]
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--xml", default=str(DEFAULT_XML))
    ap.add_argument("--ticks", type=int, default=150, help="control ticks (30Hz) to run")
    ap.add_argument("--outdir", default=str(REPO_ROOT / "outputs/closed_loop_probe"))
    ap.add_argument("--open-loop", action="store_true",
                    help="predict ONE chunk at t=0 and play all 100 actions without re-querying")
    ap.add_argument("--exec-k", type=int, default=1,
                    help="receding horizon: execute this many chunk steps per re-query "
                         "(1=re-plan every tick [ACT-unfriendly], ~25-50=faithful to deploy)")
    ap.add_argument("--cube-pos", default=None,
                    help="override cube start pos 'x,y,z' (default: scene XML value)")
    ap.add_argument("--cell-alpha", type=float, default=None,
                    help="cell_vis enclosure opacity: 1.0=opaque(hides floor), "
                         "0.2=deploy default, 0.0=hidden(blue checker floor shows)")
    ap.add_argument("--init-state", default="home", choices=["home", "dataset"],
                    help="'home' keyframe (deploy default) or 'dataset' episode-start pose")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  ckpt={args.ckpt}\n xml={args.xml}")

    # --- scene -----------------------------------------------------------------
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    mapper = JointResolver(model)
    # optional: match deploy/dataset appearance by adjusting the cell_vis enclosure
    if args.cell_alpha is not None:
        cvid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cell_vis")
        if cvid >= 0:
            model.geom_rgba[cvid, 3] = args.cell_alpha
    # enable collision (deploy uses --enable-collision); default MJCF has contact on
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    cube_bid_init = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "orange_cube")
    if args.cube_pos is not None:
        adr = model.jnt_qposadr[model.body_jntadr[cube_bid_init]]
        xyz = [float(v) for v in args.cube_pos.split(",")]
        data.qpos[adr:adr + 3] = xyz
        data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    if args.init_state == "dataset":
        # Initialize the arms to the dataset's mean episode-start pose instead of
        # the home keyframe. This is the OOD-init hypothesis test: home is ~0.25
        # rad/joint (and a full 0.785 on the right gripper) outside the training
        # start distribution, so the policy starts in a state it never saw.
        start = _dataset_mean_start_state()
        mapper.set_qpos(data.qpos, start[0:8].astype(np.float32), "right")
        mapper.set_qpos(data.qpos, start[8:16].astype(np.float32), "left")
        mujoco.mj_forward(model, data)
        print(f"init-state=dataset  right={np.round(start[0:8],3)}")

    # ctrl mode: seed ctrl with current pose so the arm holds, not collapses
    mapper.set_ctrl(data.ctrl, arm_qpos(model, data, "right"), "right")
    mapper.set_ctrl(data.ctrl, arm_qpos(model, data, "left"), "left")

    dt = model.opt.timestep
    substeps = max(1, round((1.0 / 30.0) / dt))  # sim steps per 30Hz control tick
    print(f"timestep={dt}  substeps/tick={substeps}")

    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "orange_cube")
    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_ee_control_point")
    inn_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "openarm_right_ee_inner_finger")
    out_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "openarm_right_ee_outer_finger")
    cube_z0 = float(data.xpos[cube_bid][2])  # rest height, to detect a lift

    # --- renderers -------------------------------------------------------------
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1280)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 720)
    renderers, cam_ids = {}, {}
    for cam in CAM_MAP:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        w, h = int(model.cam_resolution[cid][0]), int(model.cam_resolution[cid][1])
        renderers[cam] = mujoco.Renderer(model, height=h, width=w)
        cam_ids[cam] = cid

    def observe():
        batch = {}
        state = np.concatenate([arm_qpos(model, data, "right"), arm_qpos(model, data, "left")])
        batch["observation.state"] = torch.from_numpy(state).unsqueeze(0).to(device)
        frames = {}
        for cam, mkey in CAM_MAP.items():
            renderers[cam].update_scene(data, camera=cam_ids[cam])
            rgb = renderers[cam].render()  # HWC uint8 RGB
            frames[cam] = rgb
            t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            batch[mkey] = t.unsqueeze(0).to(device)
        return batch, frames, state

    # --- policy ----------------------------------------------------------------
    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    cfg.pretrained_path = args.ckpt
    policy = get_policy_class(cfg.type).from_pretrained(pretrained_name_or_path=args.ckpt, config=cfg)
    policy.eval(); policy.to(device); policy.reset()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=args.ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    print("policy + processors loaded")

    def predict_chunk(batch):
        with torch.no_grad():
            chunk = policy.predict_action_chunk(pre(batch))  # (1, 100, 16)
            chunk = post(chunk)
        return chunk.squeeze(0).cpu().numpy()  # (100, 16)

    # --- run -------------------------------------------------------------------
    video = []
    log = []
    cube0 = data.xpos[cube_bid].copy()
    print(f"cube@start={cube0}  ee@start={data.site_xpos[ee_sid].copy()}")

    open_loop_chunk = None
    cur_chunk, cur_j = None, 0  # receding-horizon state
    for tick in range(args.ticks):
        batch, frames, state = observe()
        if args.open_loop:
            if open_loop_chunk is None:
                open_loop_chunk = predict_chunk(batch)
            act = open_loop_chunk[min(tick, len(open_loop_chunk) - 1)]
        else:
            # receding horizon: re-query every exec_k executed steps, else advance
            # through the current chunk (so the reach in steps 25-99 actually runs).
            if cur_chunk is None or cur_j >= args.exec_k:
                cur_chunk = predict_chunk(batch)
                cur_j = 0
            act = cur_chunk[cur_j]
            cur_j += 1

        # apply 16-dim absolute joint targets (right 8 + left 8) and step
        mapper.set_ctrl(data.ctrl, act[0:8].astype(np.float32), "right")
        mapper.set_ctrl(data.ctrl, act[8:16].astype(np.float32), "left")
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        ee = data.site_xpos[ee_sid].copy()
        cube = data.xpos[cube_bid].copy()
        tip = (data.xpos[inn_bid] + data.xpos[out_bid]) / 2.0  # fingertip midpoint
        dist = float(np.linalg.norm(ee - cube))
        tipdist = float(np.linalg.norm(tip - cube))
        lift = float(cube[2] - cube_z0)
        log.append((tick, tipdist, tip.copy(), cube.copy(), act[7], act.copy(), state.copy(), dist, lift))
        if tick % 10 == 0 or tick == args.ticks - 1:
            print(f" t{tick:3d} tip->cube={tipdist:.3f} (EE->cube={dist:.3f}) "
                  f"cube_lift={lift:+.3f} Rgrip_cmd={act[7]:+.3f} Rgrip_now={state[7]:+.3f}")
        video.append(frames["camera_head_left"])

    # --- outputs ---------------------------------------------------------------
    from PIL import Image
    Image.fromarray(video[0]).save(outdir / "head_left_first.png")
    Image.fromarray(video[-1]).save(outdir / "head_left_last.png")
    # also save the two wrist views at t0
    _, frames0, _ = observe()
    Image.fromarray(frames0["camera_wrist_right"]).save(outdir / "wrist_right_first.png")
    Image.fromarray(frames0["camera_wrist_left"]).save(outdir / "wrist_left_first.png")

    # mp4 via cv2 (BGR); downscale for a lighter file
    try:
        import cv2
        h, w = video[0].shape[:2]
        sc = 0.5
        vw = cv2.VideoWriter(str(outdir / "head_left.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 30, (int(w * sc), int(h * sc)))
        for fr in video:
            small = cv2.resize(fr, (int(w * sc), int(h * sc)))
            vw.write(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        vw.release()
        print(f"saved video -> {outdir/'head_left.mp4'}")
    except Exception as e:
        print(f"(no mp4: {e})")

    tipdists = np.array([r[1] for r in log])
    lifts = np.array([r[8] for r in log])
    print("\n===== SUMMARY =====")
    print(f" ticks={len(log)}  mode={'OPEN-LOOP' if args.open_loop else 'closed-loop'}")
    print(f" FINGERTIP->cube dist: start={tipdists[0]:.3f}  min={tipdists.min():.3f}"
          f"  (at t={int(tipdists.argmin())})  end={tipdists[-1]:.3f}")
    print(f" CUBE LIFT (z above rest): max={lifts.max():+.3f}  end={lifts[-1]:+.3f}"
          f"   {'<-- GRASPED & LIFTED!' if lifts.max() > 0.03 else '(no lift)'}")
    # did the arm actually move? compare first vs last commanded action
    a0 = log[0][5]; aN = log[-1][5]
    print(f" |action[t0]-action[tN]| mean={np.abs(a0-aN).mean():.4f}  (0 => policy static)")
    print(f" outputs in {outdir}")


if __name__ == "__main__":
    main()
