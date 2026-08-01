# datasets/ — LeRobotDataset-format demonstration data

Large datasets are **not committed** (git-ignored). Download here when needed.

## OpenArm pick-up-cube (103 success-only episodes, 3 cameras)
```bash
git clone https://huggingface.co/datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot \
    datasets/openarm-2-cell-pick_up_cube_mujoco-lerobot
```
Used to train the OpenArm ACT model. Human-teleoperated (VR/KER) in MuJoCo; originally
`k1000dai/openarm_mujoco_pick_cube_3_cam`. 16-dim state/action, cameras `head_left`
(1280×720), `wrist_left` / `wrist_right` (960×600), 30 fps.

## ALOHA transfer-cube
No manual download — `lerobot-eval` and training pull it from the Hub automatically:
```
lerobot/aloha_sim_transfer_cube_human
```

See [`docs/`](../docs/) for how each is used.
