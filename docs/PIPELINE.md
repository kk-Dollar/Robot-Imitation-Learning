# How the OpenArm imitation-learning pipeline works

A deep walkthrough of the three pillars — **LeRobotDataset**, the **ACT policy**,
and the **dora dataflow** — grounded in the actual files in this repo. Written
for someone comfortable with ROS2 but new to this stack.

---

## 0. The big picture

Imitation learning here is "record a human doing the task, then train a network
to imitate them." Three pieces:

```
   DATA                        MODEL                       RUNTIME
LeRobotDataset  ──train──▶   ACT policy   ──deploy──▶   dora dataflow
(demonstrations)           (neural net)              (sim ⇄ policy loop)
```

- **LeRobotDataset** is the on-disk format holding the demonstrations
  (joint angles + camera videos + the action taken at each timestep).
- **ACT** (Action Chunking Transformer) is the neural net that maps an
  observation (joints + camera images) to a short *chunk* of future actions.
- The **dora dataflow** is the plumbing that, at run time, pulls observations
  out of the MuJoCo sim, ships them to the policy, and pushes the returned
  actions back to the arms — the closed control loop.

The whole task is one tight loop: **observe → predict actions → apply → repeat**.
Everything below is detail on those three boxes.

---

## 1. LeRobotDataset — the demonstrations on disk

Location: `datasets/openarm-2-cell-pick_up_cube_mujoco-lerobot/`

```
meta/
  info.json        # schema: features, shapes, dtypes, fps, splits, chunking
  stats.json       # per-feature min/max/mean/std  ← used for normalization
  tasks.parquet    # the task strings ("pick up the cube")
  episodes/        # per-episode index (lengths, offsets)
data/
  chunk-000/file-000.parquet   # the numeric time-series (state, action, indices)
videos/
  observation.images.head_left/chunk-000/file-000.mp4    # camera streams as video
  observation.images.wrist_left/  ...
  observation.images.wrist_right/ ...
```

**Key design idea: numbers in Parquet, pixels in MP4.** Joint states and actions
are tiny numeric arrays → stored column-wise in Parquet (fast to load, filter,
compute stats over). Camera frames are huge → stored as H.264-encoded MP4 and
decoded on demand. A row in the Parquet and a frame in the MP4 line up by frame
index. This is why installing the dataset pulled in `torchcodec` (a video
decoder) — the dataset *streams frames out of video files* at training time.

**One row of the time series** (`data/.../file-000.parquet`) has:
`observation.state` (16 floats), `action` (16 floats), plus bookkeeping columns
`timestamp, frame_index, episode_index, index, task_index, success,
last_frame_index`. 103 episodes, 16 992 rows total, 30 fps.

**The 16-dim convention** (this repo's backbone — see
`third_party/openarm_mujoco/.../joint_resolver.py`):
`[R_joint1..7, R_gripper, L_joint1..7, L_gripper]`. `observation.state` is where
the arm *is*; `action` is where the policy commanded it to go next. In these
demos they're nearly equal shifted by one step (the arm tracks its own commands).

**`meta/info.json`** is the schema — every feature's dtype and shape. The
`"codebase_version": "v3.0"` field is what let our modern lerobot read it without
conversion. **`meta/stats.json`** holds the per-dimension mean/std — remember
these: the model bakes them in to normalize inputs (see §2).

**How it's read in code:** `LeRobotDataset(repo_id)` gives a PyTorch-style
`Dataset`. Indexing it returns a dict `{observation.state, observation.images.*,
action, ...}` with the video frame already decoded to a tensor. `lerobot-train`
just wraps a `DataLoader` around this.

> We used this format directly during debugging: reading the Parquet with pandas,
> decoding head_left frames with `torchcodec`, and reading `stats.json`.

---

## 2. ACT — the Action Chunking Transformer

Config lives in `models/act-openarm-2-cell-pick_up_cube_mujoco/config.json`.
ACT comes from the ALOHA paper ("Learning Fine-Grained Bimanual Manipulation
with Low-Cost Hardware"). Three ideas make it work:

### 2a. Action *chunking* (the "AC")
Instead of predicting one action per step, ACT predicts a **chunk of the next
100 actions** at once (`chunk_size: 100`). Our output is a `(100, 16)` tensor —
100 timesteps × 16 joints. Why:
- Robot teleop data is noisy and has pauses; predicting one step at a time lets
  errors compound and causes jerky "idle-then-jerk" behavior.
- Committing to a short plan (100 steps ≈ 3.3 s at 30 fps) smooths this out and
  handles non-Markovian pauses.

At run time you can either replay a whole chunk before re-planning, or re-predict
every step and only use the first action (**receding horizon**). We saw this
matters a lot during debugging — how often you re-plan changes closed-loop
behavior. `temporal_ensemble_coeff` (null here) is an optional third mode that
blends overlapping chunks.

### 2b. It's a Transformer encoder–decoder
- **Inputs** (`config.json` → `input_features`): `observation.state` (16) and 3
  camera images. Each image goes through a **ResNet-18** backbone
  (`vision_backbone: resnet18`, ImageNet-pretrained) → a grid of visual feature
  tokens. The joint-state vector is projected to another token.
- **Encoder** (`n_encoder_layers: 4`, `dim_model: 512`, `n_heads: 8`) attends
  over all those tokens → a scene representation.
- **Decoder** (`n_decoder_layers: 1`) cross-attends to the encoder and emits the
  `(100, 16)` action chunk.
- Camera images are *the* reason the policy can find the cube — it's visual
  servoing. **This is exactly why the render mismatch broke it:** the ResNet sees
  pixels, and pixels from the current sim differ from the pixels it trained on.

### 2c. It's a CVAE (the VAE part)
`use_vae: true`, `latent_dim: 32`, `kl_weight: 10.0`. Human demos are
*multi-modal* — there are many valid ways to reach a cube, and naive regression
averages them into a mushy middle. ACT wraps the policy in a Conditional
Variational Autoencoder: during training an extra encoder compresses the
demonstrated action chunk into a 32-dim latent `z`; the decoder reconstructs the
chunk from `z` + observations. At inference `z = 0` (the prior mean). The
`kl_weight` balances reconstruction vs. keeping the latent well-behaved. Net
effect: the policy can represent distinct "styles" instead of averaging them.

### 2d. Normalization is *inside* the model (the thing that bit us)
`normalization_mapping` says STATE/VISUAL/ACTION use `MEAN_STD`. The dataset
mean/std from `meta/stats.json` are stored **as buffers in the checkpoint** and
applied inside `forward`: normalize inputs on the way in, un-normalize the action
on the way out. This is why:
- the policy server must load the checkpoint with the lerobot version that keeps
  those buffers in-model (0.3.3), not the one that moved them to a separate
  processor (0.6.1) — that version dropped them silently (12 buffers, 114 params).

**Size:** ~51.7 M params, ~200 MB `model.safetensors`. Small enough to run on
your 3070 Ti; training is the memory-hungry part (3 image encoders × batch).

---

## 3. The dora dataflow — the runtime loop

This is the part most different from ROS2, so here's the mapping first.

| ROS2 | dora | note |
|---|---|---|
| node (process) | node (process) | same idea: isolated processes |
| topic (named, discovered at runtime, many-to-many) | edge declared in a YAML graph | dora wiring is **static** — the whole graph is written out up front |
| `.msg` + DDS/CDR serialization | **Apache Arrow** buffers | columnar, zero-copy-friendly; numeric arrays map straight to numpy |
| `rclpy.Timer` in node code | `dora/timer/millis/N` as a graph input | timers are virtual nodes you *wire*, not code you write |
| `colcon build` + `ros2 launch` | `dora build` + `dora run` | build installs each node, run launches the graph |
| lifecycle transitions / enable flags | "quitter" gate nodes | pass or block a stream on a command |

The graph we ran: `dataflows/local-inference-cube-in-dist.yaml` (a copy of
Enactic's `third_party/dora-openarm-evaluation/dataflow-local-inference.yaml`).
Trace one loop iteration:

```
mujoco-collect      steps the MuJoCo sim; outputs joint state + 5 camera images
     │  arm_*_observation, camera_*            (as Arrow, camera bytes via /dev/shm)
     ▼
observer            bundles state+images into ONE Arrow observation, gated to 30 Hz
     ▼
quittable-observer  pass-through gate (a quitter) — can halt the stream on command
     ▼
policy-server       thin CLIENT: hands the Arrow bundle to the model process over a
     │              Unix socket, gets back a 100×16 action chunk as JSON
     ▼
actions-executor    unpacks the chunk, --upsample --filter to 250 Hz, splits L/R
     │  move_position_right / move_position_left
     ▼
mujoco-collect      applies the targets (--ctrl → position actuators), steps physics
     └──────────────── loop closes; next observation ─────────────────┘
```

Two things worth internalizing:

1. **Split process design.** The heavy ML (torch + lerobot + the checkpoint)
   runs as a *separate* process — `scripts/run_policy_server.py`, our Terminal 1
   — and the dataflow talks to it over a Unix socket. The `policy-server` node
   inside the graph is just a thin client. That's why there are two conda envs:
   the model process (lerobot 0.3.3) and the dataflow (dora + mujoco + 0.6.1) are
   fully decoupled. You could swap the local server for a Docker or remote one
   without touching the graph.

2. **The socket carries a *path*, not pixels.** The bundle is written to
   `/dev/shm` (shared memory) as an Arrow file; only the filename goes over the
   socket. Camera images never get copied through a socket — the same
   zero-copy-via-shared-memory idea DDS shared-memory transports use.

`dora build` reads each node's `build:` line (`pip install -e nodes/...`) and
installs it into the active env; `dora run` launches the `path:` executables
(they're on `PATH` after build) and wires their inputs/outputs per the YAML. We
run without `--uv` so it uses our conda env directly instead of a uv venv.

---

## 4. How the pieces explain what we saw

The bug hunt is the best way to see the boundaries between the pillars:

- **Policy is correct** (pillar 2): feeding the *dataset's own* images +
  states reproduced the demonstrated actions to ~0.08–0.10. Pure open-loop
  inference, no sim, no dora.
- **Dataset feeding is correct** (pillar 1): the 16-dim convention, video
  decode, and in-model normalization all lined up — otherwise open-loop wouldn't
  have matched.
- **Runtime loop is correct** (pillar 3): the dora graph runs, the arm moves
  purposefully, the socket round-trips.
- **But the images at deploy ≠ images at train:** identical state, cube in the
  same place, yet the policy's action was 3–4× further from ground truth on
  *sim-rendered* images than on *dataset* images (0.27–0.41 vs 0.08–0.10). ACT
  is a vision policy; different pixels → different actions → closed-loop drift →
  missed grasp.

The lesson that drives the next step: **for a vision policy, the training image
distribution and the deployment image distribution must match.** Using someone
else's checkpoint means inheriting their renderer. Training our own on this
dataset would still target *their* pixels. The fully-robust route is to collect
demos in the exact sim we deploy in — then train == deploy by construction.

---

## 5. Where to read the real code

- Dataset format & loader: `third_party/lerobot/src/lerobot/datasets/lerobot_dataset.py`
- ACT model: `third_party/lerobot/src/lerobot/policies/act/modeling_act.py`
- ACT config fields: `third_party/lerobot/src/lerobot/policies/act/configuration_act.py`
- Training entrypoint: `third_party/lerobot/src/lerobot/scripts/` (`lerobot-train`)
- The sim node: `third_party/dora-openarm-evaluation/nodes/dora-openarm-mujoco/`
- The policy server: `third_party/dora-openarm-evaluation/src/local_policy_server.py`
- The graph: `dataflows/local-inference-cube-in-dist.yaml`
