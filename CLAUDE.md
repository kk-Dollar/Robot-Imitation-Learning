# CLAUDE.md

Guidance for AI agents (and humans) working in this repository. Start with the
[`README.md`](README.md); the deep dives are in [`docs/`](docs/).

## What this repo is

A learning lab for imitation learning (ACT) on robot manipulation in MuJoCo, via LeRobot.
Two tracks:
- **ALOHA** (`docs/aloha.md`) — a working, validated ACT policy (~83% success). Start here.
- **OpenArm** (`docs/openarm.md`) — a research case study of why a vision policy fails to
  transfer across renderers (reaches the cube but doesn't grasp). The findings are the value.

## Layout

- `scripts/aloha/`, `scripts/openarm/` — track-specific scripts (portable relative paths).
- `docs/` — the writeups (`aloha.md`, `openarm.md`, `PIPELINE.md`) + `results/` media.
- `scenes/`, `dataflows/` — our MJCF scene + dora dataflow for the OpenArm closed-loop.
- `kaggle/` — free-GPU ACT training notebook with checkpoint resume.
- `third_party/`, `datasets/`, `models/` — **git-ignored**, external; each has a README with
  fetch instructions.

## Environments & gotchas (important)

- **Always** run env-scoped commands as `env -u PYTHONPATH conda run -n <env> ...` (a
  ROS2-sourcing machine leaks Python paths otherwise).
- `openarm_policyserver` = LeRobot **0.3.3** (loads old-format pretrained models natively:
  ALOHA + OpenArm pretrained). `openarm_pickplace` = LeRobot **0.6.x** (our own models,
  the dora dataflow).
- **Normalization format:** 0.3.x stores it *in* the model; 0.6.x uses separate processor
  files and silently drops old in-model norm buffers → eval old models in 0.3.3.
- **MuJoCo version:** `gym-aloha` pins **3.8.1**; heavy OpenArm headless rendering was done
  on **3.11**. Switch with `pip install "mujoco==3.11.*"` when needed.
- **Headless render:** `MUJOCO_GL=egl`. **Live window:** the env's `cv2` is headless — use
  Tkinter+PIL (see `scripts/aloha/watch_aloha.py`).

## Conventions

- Keep paths **relative / portable** (no hardcoded absolute paths) so the repo can be cloned
  or renamed anywhere. Scripts resolve repo root via `Path(__file__).resolve().parents[2]`.
- Apache-2.0 header on source files where practical; match surrounding style.
- Don't commit `outputs/`, large data/models, or upstream repos (see `.gitignore`).
