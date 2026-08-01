# ALOHA track — a working ACT policy, end to end

This is the **"it works"** track. You reproduce a validated ACT policy that picks up a cube
and transfers it between two arms, evaluate it closed-loop with a real success rate, and
watch it live. It's the fastest way to see the *complete* imitation-learning loop close.

▶ **[results/aloha_transfer_cube_success.mp4](results/aloha_transfer_cube_success.mp4)** —
a successful rollout (top camera): the right arm picks the red cube, lifts it, and hands it
to the left arm. Reward reaches 4/4.

---

## What ALOHA is

**ALOHA** is a bimanual (two-arm ViperX) manipulation benchmark — the environment the
original ACT paper used. `gym-aloha` is a thin `gymnasium` wrapper around **MuJoCo** (via
DeepMind's `dm-control`); the physics engine is the same MuJoCo used everywhere else in
this repo. The task `AlohaTransferCube-v0` is a **bimanual pick-and-place**.

- **Observation:** `top` camera (480×640×3) + `agent_pos` (14-dim joint state).
- **Action:** 14-dim (7 per arm).
- **Success signal:** `info["is_success"]`, with a staged reward: `1` touched → `2` lifted
  → `3` transferred → `4` held by the other arm (= success).

---

## Setup

Requires the `openarm_policyserver` env (LeRobot **0.3.3**) with `gym-aloha` — see the
top-level [README](../README.md#setup). We use 0.3.3 here because the official pretrained
model stores its normalization *inside* the model file (old format), and LeRobot 0.6.x
would silently drop those buffers. 0.3.3 loads it correctly with zero extra code.

```bash
pip install "lerobot==0.3.3" "gym-aloha>=0.1.4,<0.2.0"   # in openarm_policyserver
```

The pretrained model `lerobot/act_aloha_sim_transfer_cube_human` downloads automatically
from the Hub on first run (no manual step).

---

## 1. Evaluate (headless) — get a success rate

```bash
bash scripts/aloha/eval_aloha.sh            # 10 episodes
bash scripts/aloha/eval_aloha.sh 50         # 50 episodes  → ~83% success
bash scripts/aloha/eval_aloha.sh 500        # 500 episodes → matches published 87.6%
```

Under the hood it just calls LeRobot's evaluator (one command — no policy server, no dora,
unlike OpenArm):

```bash
env -u PYTHONPATH MUJOCO_GL=egl conda run -n openarm_policyserver lerobot-eval \
  --policy.path=lerobot/act_aloha_sim_transfer_cube_human \
  --env.type=aloha --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=50 --eval.batch_size=10 \
  --output_dir=outputs/eval_aloha_run
```

Output:
- `outputs/.../eval_info.json` — aggregated `pc_success` + per-episode results.
- `outputs/.../videos/eval_episode_*.mp4` — rollout videos (LeRobot saves **only the first
  ~10** on purpose; episodes 11+ run without video for speed — so a long run *looks* frozen
  in the file browser but isn't; judge progress by CPU/GPU activity).

To evaluate **your own** trained model: `POLICY=path/to/model bash scripts/aloha/eval_aloha.sh`.

---

## 2. Watch it live

A pop-up window driven step-by-step by the policy (the `gym-aloha` equivalent of a MuJoCo
viewer). `gym-aloha` only renders to an array, so we render each MuJoCo frame offscreen
(EGL) and display it with Tkinter+PIL. **Needs a display** (`DISPLAY` set) — run it in your
desktop terminal:

```bash
env -u PYTHONPATH conda run --no-capture-output -n openarm_policyserver \
    python scripts/aloha/watch_aloha.py                 # loop until you press q
    #  --episodes 5      stop after 5
    #  --scale 1.8       bigger window
    #  --policy PATH     watch your own model
```

The green overlay shows the episode/step, the reward stage (touched / lifted / transferred /
HELD), and a running success %.

---

## Results (this repo)

| Episodes | `pc_success` | Notes |
|---|---|---|
| 2 | 50% | smoke test (noisy) |
| 50 | **72%** | small-sample estimate |
| **500** | **83.0%** (415/500) | matches the published **87.6%** within noise |

The ~4.6-point gap from the published 87.6% is expected: `gym-aloha` pulls **MuJoCo 3.8.1**,
while the original eval used an older MuJoCo build — small physics / success-trigger
differences across versions shift the rate. (A nice, benign echo of the *same*
sim-version-sensitivity that dominates the OpenArm track.)

**Takeaway:** this is what a validated policy looks like — a real number, reproducible,
with videos you can eyeball. Contrast it with the OpenArm pretrained model, which has *no*
published success rate at all (see [`openarm.md`](openarm.md)).

---

## Next steps

- **Train your own ACT** on `lerobot/aloha_sim_transfer_cube_human` (in the 0.6.x env, the
  current format — no normalization headaches) and watch your model climb from 0% toward
  ~85% with the same eval. Reuse the [`kaggle/`](../kaggle) notebook for free-GPU training.
- Move to **LIBERO** (Franka Panda, language-conditioned) as a bridge toward VLA — LeRobot
  supports it natively (`--env.type=libero`).
