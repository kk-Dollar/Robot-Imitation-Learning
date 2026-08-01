# third_party/ — vendored upstream repositories

These are cloned as-is and **not committed** to this repo (they are git-ignored).
Clone them here before running anything.

```bash
cd third_party

# 1. LeRobot — dataset format + policies (ACT/Diffusion/VLA) + train/eval CLIs
git clone https://github.com/huggingface/lerobot.git

# 2. OpenArm MuJoCo — MJCF robot/cell/task scenes + JointResolver + viewer
git clone https://github.com/enactic/openarm_mujoco.git

# 3. Enactic's dora-rs evaluation dataflow (OpenArm sim ↔ policy server)
#    (has git submodules under nodes/)
git clone --recurse-submodules https://github.com/enactic/dora-openarm-evaluation.git
```

| Repo | Purpose |
|---|---|
| `lerobot/` | `LeRobotDataset` format, ACT/Diffusion/VLA policies, `lerobot-train` / `lerobot-eval`. |
| `openarm_mujoco/` | MuJoCo scene assets for the OpenArm bimanual arm (robot, `cell.xml`, task scenes), `JointResolver`, viewer CLI. |
| `dora-openarm-evaluation/` | dora-rs dataflow that wires the MuJoCo sim to a LeRobot policy server (used for the OpenArm closed-loop track). |

See the repo's top-level [`README.md`](../README.md) for how these fit together and
which conda env installs what.
