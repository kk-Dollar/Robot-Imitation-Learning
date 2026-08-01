# models/ — pretrained policy checkpoints

Large checkpoints are **not committed** (git-ignored). Download them here.

## OpenArm ACT (pick-up-cube) — the "research" track
```bash
# from Hugging Face (Enactic's tutorial model)
git clone https://huggingface.co/enactic/act-openarm-2-cell-pick_up_cube_mujoco \
    models/act-openarm-2-cell-pick_up_cube_mujoco
```
⚠️ This is an **unvalidated tutorial model** — it reaches the cube's vicinity but does
not reliably grasp in closed loop. See [`docs/openarm.md`](../docs/openarm.md) for the
full story.

## ALOHA ACT (transfer-cube) — the "working" track
No manual download needed — `lerobot-eval` / our scripts fetch it automatically from
the Hub the first time you run them:
```
lerobot/act_aloha_sim_transfer_cube_human   # 83% success in our eval (published 87.6%)
```
It caches under `~/.cache/huggingface/hub/`, not in this folder.

See [`docs/aloha.md`](../docs/aloha.md) to run it.
