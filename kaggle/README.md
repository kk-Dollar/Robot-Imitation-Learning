# Training ACT on Kaggle's free GPU (with cross-session / cross-account resume)

This offloads the 9-hour ACT training run from the 8 GB laptop (which hit
89–90 °C on a weak fan) to Kaggle's **free 16 GB GPU** (P100 or 2×T4), and makes
training **resumable** so a session that times out — or a whole account whose
weekly quota runs out — can pick up exactly where it left off.

## The one idea that makes it work

A Kaggle session is *disposable*: when it ends (12 h cap, quota exhausted, or you
close it) the **entire filesystem is wiped**, checkpoints included. So the design
problem isn't "train on Kaggle", it's *"how do trained steps survive a machine
that deletes itself?"*

Answer: **separate the storage identity from the compute identity.**

```
  DURABLE STORAGE  (ONE Hugging Face account, never changes)
  ┌───────────────────────────────────────────┐
  │  https://huggingface.co/<user>/            │
  │        act-openarm-cube-ckpt               │   holds checkpoints/<step>/
  └───────────────────────────────────────────┘
       ▲ push every 2000 steps        │ pull latest at startup
       │                              ▼
  ┌──────────┐   ┌──────────┐   ┌──────────┐
  │ Kaggle A │ → │ Kaggle B │ → │ Kaggle C │     DISPOSABLE COMPUTE
  │  (~30h)  │   │  (~30h)  │   │  (~30h)  │      (any account, quota resets)
  └──────────┘   └──────────┘   └──────────┘
```

The Hub is your single, permanent identity that holds the checkpoints. Kaggle is
throwaway GPU time under any account. Whatever Kaggle account is running only
needs your **one HF token** (as a Kaggle Secret) to pull the last checkpoint and
push new ones. Account B needs nothing *from* account A — it just talks to the
same HF repo.

## Both halves are native to lerobot 0.6.0 — no custom glue

> The notebook installs `lerobot==0.6.0` (newest on PyPI). Your local checkout is
> an editable `0.6.1`, which was never published — but `0.6.0` already contains
> both Hub features (verified: the feature commits are in the `v0.6.0` tag), and
> `0.6.0 → 0.6.1` is a format-compatible patch bump, so a `0.6.0`-trained
> checkpoint loads fine in your local `0.6.1` for eval.

| Need | The flag that does it |
|---|---|
| Push each checkpoint to the Hub as it's written | `--save_checkpoint_to_hub=true --policy.repo_id=<user>/act-openarm-cube-ckpt --policy.private=true` |
| Resume from the Hub on a fresh machine/account | `--resume=true --config_path=<user>/act-openarm-cube-ckpt` |

`push_checkpoint_to_hub`'s own docstring: *"Called once per save step … so a
timed-out or crashed run still leaves recoverable checkpoints on the Hub."* Its
symmetric counterpart `resolve_resume_checkpoint` downloads the highest-numbered
`checkpoints/<step>/` into a fresh run dir and continues. Each checkpoint carries
`pretrained_model/` **and** `training_state/` (optimizer + LR schedule + step
counter + RNG), so resume is *exact continuation*, not a warm restart.

## What "resume" restores (why it's not just warm weights)

A lerobot checkpoint is two folders:
- `pretrained_model/` — ACT weights + `train_config.json` (all your CLI choices).
- `training_state/` — optimizer momentum, LR-scheduler position, the **step
  counter**, and RNG state.

With `--resume=true`, lerobot reads `training_state`, sees "we're at step 44,000,"
restores the optimizer/schedule/RNG, and continues at 44,001. Because
`save_checkpoint_to_hub=true` is saved *into* `train_config.json` on the first
run, every resumed session keeps pushing without you re-passing the flag.

## Step-by-step

### One-time setup
1. **HF token:** https://huggingface.co/settings/tokens → New token, **Write**
   role. Copy it.
2. **Kaggle Secret:** in the notebook, Add-ons ▸ Secrets ▸ add `HF_TOKEN` = that
   token. (For a second Kaggle account later, add the *same* token there.)
3. Open `train_act_openarm.ipynb` in Kaggle. Sidebar: **Accelerator = GPU**,
   **Internet = On**. Edit `HF_USERNAME` in cell 2.

> **Install note:** the notebook installs `lerobot[dataset]==0.6.0` — the
> `[dataset]` extra is **required**, not optional. lerobot's dataset module
> imports PyAV (`av`) as a video backend; plain `pip install lerobot` omits it and
> `lerobot-train` dies at import with `ImportError: 'av' is required`. The install
> cell also prints `CUDA available: True` and a `lerobot-train import: OK` check so
> you catch any environment problem *before* the long run, not during it. The
> pip "dependency resolver" warnings about `google-colab`/`google-adk` are Kaggle
> base-image noise — unrelated to training, safe to ignore.

### Each session
Just **Run All**. Cell 3 asks the Hub whether a checkpoint already exists:
- none → first run, starts at step 0, creates the private repo;
- exists → resumes from the latest step automatically.

When the session dies, do nothing special — checkpoints are already on the Hub.
Open the notebook again (same or different account, same `HF_TOKEN`) and Run All.

### Finishing / evaluating (back on the laptop)
Kaggle has no display and can't run the dora viewer, and closed-loop eval must
use *our* renderer (the render-gap finding). So download the trained checkpoint
and evaluate locally:

```bash
env -u PYTHONPATH conda run -n openarm_pickplace \
    bash scripts/pull_checkpoint_from_hub.sh <hf-username>/act-openarm-cube-ckpt
```

That lands the latest checkpoint under
`outputs/act_openarm_cube_kaggle/checkpoints/<step>/`. Point a **0.6.x** policy
server at its `pretrained_model/` (our model stores normalization the new way —
**not** the 0.3.3 `openarm_policyserver` env used for the pretrained checkpoint).

## Differences from the local `scripts/train_act.sh`

| | Local (`train_act.sh`) | Kaggle notebook |
|---|---|---|
| GPU / VRAM | RTX 3070 Ti, 8 GB | P100 or 2×T4, 16 GB |
| `--batch_size` | 2 (VRAM-starved) | **4 per GPU** (fits a T4 ~14.6 GB; batch 8 OOMs on one T4) |
| GPUs | 1 | **auto: 2× T4 → `accelerate launch --multi_gpu`, effective batch 8, steps halved to 50k for ~2× speed; 1× P100 → plain single-GPU** |
| allocator | `expandable_segments:True` | same (passed to the subprocess) |
| `--dataset.root` | local copy | omitted — auto-downloaded from HF |
| `--save_freq` | 10000 | **2000** (lose less on a killed session) |
| Checkpoint push | local disk only | `--save_checkpoint_to_hub=true` |
| Everything else | identical (augmentation on, `--tolerance_s=0.05`, AMP, ACT) | identical |

Enactic published their checkpoint at 40k steps (batch 8); at batch 4 you may
want a few more steps, but 100k is already generous. The multi-account resume is
a safety net, not the plan — a single account's weekly quota should suffice.

## Two honest caveats

- **Multi-accounting to farm free quota violates Kaggle's Terms of Service.** The
  resume machinery is correct engineering regardless (it also saves you when one
  account's session simply times out at 12 h). At batch 8 a single account's
  weekly quota will likely be enough — treat "spin up account B" as a last resort.
- **Eval stays local.** Kaggle replaces the hot training grind, not the whole
  pipeline. Train on Kaggle → pull checkpoint → evaluate in our sim.
