# Robot Imitation Learning Lab

A hands-on lab for **learning imitation learning on robot manipulation in simulation** —
training and evaluating **ACT** (Action Chunking Transformer) policies with
[Hugging Face LeRobot](https://github.com/huggingface/lerobot) and **MuJoCo**.

<p align="center">
  <a href="https://github.com/kk-Dollar/Projects_demo/blob/main/aloha_act/media/aloha_act_eval.mp4">
    <img src="https://raw.githubusercontent.com/kk-Dollar/Projects_demo/main/aloha_act/media/aloha_act_preview.gif" width="520" alt="ACT policy transferring a cube between two ALOHA arms" />
  </a>
  <br/>
  <sub>▶ <b>Demo:</b> ACT running closed-loop on ALOHA cube transfer, with a live success counter (click for the full video)</sub>
</p>

It is built around **two tracks, on purpose** — one that works, and one that teaches you
*why things break*:

| Track | Robot / Sim | Status | What it teaches |
|---|---|---|---|
| ✅ **[ALOHA](docs/aloha.md)** | bimanual ViperX, `gym-aloha` (MuJoCo) | **works — 83% success** | the full loop: dataset → train → **closed-loop eval with a real success rate** → watch it live |
| 🔬 **[OpenArm](docs/openarm.md)** | bimanual OpenArm, `openarm_mujoco` (MuJoCo) + dora-rs | **research — reaches but doesn't grasp** | why a vision BC policy fails to transfer across renderers, and how to diagnose it rigorously |

> **Why keep a track that "doesn't work"?** Because the OpenArm investigation is the most
> valuable part of this repo for learning: it's a complete, honest case study of
> *sim-to-sim domain gap*, *behavior-cloning covariate shift*, and *how to debug a policy
> that looks fine offline but fails closed-loop*. See [`docs/openarm.md`](docs/openarm.md).

---

## What you'll learn

- How ACT works and how it's trained/evaluated in LeRobot (chunking, normalization,
  processors, closed-loop rollout).
- **Why closed-loop evaluation with a success metric is non-negotiable** — and how to run it.
- The single most important rule for vision policies: **train and deploy must match**
  (same renderer, same dynamics) — demonstrated the hard way on OpenArm.
- Practical MuJoCo: headless (EGL) rendering, MJCF scene composition, a live viewer.
- The realistic hardware picture for ACT (laptop/Kaggle-friendly) vs VLA (cloud-only).

---

## Repository structure

```
.
├── README.md                 # you are here
├── docs/
│   ├── aloha.md              # ALOHA track: setup, eval, live viewer, results
│   ├── openarm.md            # OpenArm track: the full investigation & findings
│   ├── PIPELINE.md           # OpenArm dora-rs pipeline architecture (reference)
│   └── results/              # curated result videos/images referenced by the docs
├── scripts/
│   ├── aloha/                # eval + live viewer for the ALOHA track
│   │   ├── eval_aloha.sh
│   │   └── watch_aloha.py
│   └── openarm/              # OpenArm eval, diagnostics, dora inference, training
│       ├── eval_offline.py           # offline (open-loop) policy accuracy
│       ├── closed_loop_probe.py      # headless closed-loop diagnostic harness
│       ├── run_policy_server.py      # dora policy server (pretrained, lerobot 0.3.3)
│       ├── run_policy_server_v2.py   # dora policy server (our model, lerobot 0.6.x)
│       ├── run_inference.sh          # launch the dora dataflow (Terminal 2)
│       ├── train_act.sh              # local ACT training
│       └── pull_checkpoint_from_hub.sh
├── kaggle/                   # free-GPU ACT training notebook (+ checkpoint resume) & README
├── scenes/                   # our MJCF scene(s) for the OpenArm track
├── dataflows/                # our dora-rs dataflow(s) for OpenArm closed-loop
├── third_party/  (git-ignored)  # upstream repos — see third_party/README.md
├── datasets/     (git-ignored)  # LeRobotDatasets — see datasets/README.md
└── models/       (git-ignored)  # pretrained checkpoints — see models/README.md
```

`third_party/`, `datasets/`, and `models/` are **not committed** (they're large / external);
each has a small `README.md` explaining how to fetch it.

---

## Setup

**1. Clone the upstream repos** (see [`third_party/README.md`](third_party/README.md)):
```bash
cd third_party
git clone https://github.com/huggingface/lerobot.git
git clone https://github.com/enactic/openarm_mujoco.git
git clone --recurse-submodules https://github.com/enactic/dora-openarm-evaluation.git
cd ..
```

**2. Conda environments.** Two are used (kept separate because the ALOHA pretrained model
and our own models need different LeRobot versions):

| Env | LeRobot | MuJoCo | Used for |
|---|---|---|---|
| `openarm_policyserver` | **0.3.3** | 3.8.1 | ALOHA eval/viewer (old-format model) + OpenArm pretrained policy server |
| `openarm_pickplace` | **0.6.x** | 3.8.1* | our own ACT training/eval, the dora dataflow |

```bash
conda create -n openarm_policyserver python=3.10 && conda activate openarm_policyserver
pip install "lerobot==0.3.3" "gym-aloha>=0.1.4,<0.2.0"

conda create -n openarm_pickplace python=3.12 && conda activate openarm_pickplace
pip install -e third_party/lerobot "lerobot[aloha]" -e third_party/openarm_mujoco
```
> \* `gym-aloha` pins MuJoCo 3.8.1. The OpenArm **headless** scripts were developed on
> MuJoCo 3.11; if you switch back to heavy OpenArm rendering work, `pip install "mujoco==3.11.*"`.

> ⚠️ **Always invoke these envs with `env -u PYTHONPATH conda run -n <env> ...`** — a machine
> that sources ROS2 workspaces leaks Python paths into every process otherwise.

---

## Quickstart — ALOHA (start here, it works)

Reproduce a **validated** ACT policy picking & transferring a cube:

```bash
# headless eval → prints a success rate, saves rollout videos
bash scripts/aloha/eval_aloha.sh 50           # ~83% success over 50 episodes

# live pop-up window, watch it pick in real time (needs a display)
env -u PYTHONPATH conda run --no-capture-output -n openarm_policyserver \
    python scripts/aloha/watch_aloha.py
```

Full walkthrough + results: **[`docs/aloha.md`](docs/aloha.md)**.

---

## The OpenArm track (research / case study)

The OpenArm pick-up-cube task **does not reliably grasp** in closed loop — and the repo
documents *exactly why*, step by step. Short version: the pretrained model is an
unvalidated tutorial checkpoint, and even our own well-trained model reaches ~6 cm short
of the cube because of a **residual render domain gap** between the dataset's renderer and
our sim, compounded by behavior-cloning covariate shift. Every hypothesis (render, control
rate, gains, kinematics, MuJoCo version, code bugs) was tested and ruled out.

Read the full investigation: **[`docs/openarm.md`](docs/openarm.md)**.

---

## Key takeaways

1. **Closed-loop eval with a success metric is the center of everything.** Offline
   prediction error (MAE) can look perfect while the policy fails in the loop.
2. **Vision policies are brittle to render drift.** Train == deploy (same renderer &
   dynamics) or expect failure. This is *the* lesson from the OpenArm track.
3. **ACT is small and laptop/Kaggle-friendly** (~51 M params, trains in hours on one GPU).
   **VLA is not** (24 GB+ GPUs) — that's a cloud/future step.
4. When reproducing a published number, **match the exact tooling** — a different MuJoCo
   version alone shifted ALOHA success by a few points.

## Credits

Built on [LeRobot](https://github.com/huggingface/lerobot) (Hugging Face), the
[OpenArm](https://github.com/enactic) ecosystem (Enactic), and `gym-aloha`. The OpenArm
dataset originates from `k1000dai/openarm_mujoco_pick_cube_3_cam`.
