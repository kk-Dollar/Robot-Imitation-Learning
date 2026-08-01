# OpenArm track — a case study in why a vision policy fails to transfer

This is the **research** track. The goal was simple: get the OpenArm bimanual arm to
**pick up a cube** in MuJoCo using an ACT policy. It doesn't reliably grasp — and this
document is the *complete, honest account of why*, because that investigation is the most
valuable thing in this repo to learn from.

**One-line conclusion:** the policy reaches the cube's vicinity (~6 cm short) but grasps
empty air, caused by a **residual render domain gap** between the dataset's renderer and
our sim, plus normal **behavior-cloning covariate shift** — not by any bug, version, or
config we could find and fix. And the reference model was never actually validated to grasp
by anyone.

---

## 1. The setup

| Piece | What |
|---|---|
| **Robot / sim** | OpenArm bimanual, `openarm_mujoco` MJCF (`cell.xml` work-cell + robot), MuJoCo |
| **Task** | pick up an orange cube on a table with the right arm |
| **Dataset** | `enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot` — 103 **success-only** episodes, 3 cameras (head_left 1280×720, wrist_left/right 960×960), 16-dim state/action, human-teleoperated (VR/KER). Originally `k1000dai/openarm_mujoco_pick_cube_3_cam`. |
| **Pretrained model** | `enactic/act-openarm-2-cell-pick_up_cube_mujoco` — ACT, 51.7 M params |
| **Deploy** | Enactic's [dora-rs](https://github.com/dora-rs/dora) dataflow: MuJoCo sim node ↔ policy server ↔ actions-executor. See [`PIPELINE.md`](PIPELINE.md). |

We also trained **our own** ACT (50 k steps, image augmentation on) on the same dataset via
[Kaggle](../kaggle) with checkpoint resume, to rule out the pretrained model being the problem.

---

## 2. What works: offline (open-loop) evaluation

Feeding the policy the **dataset's own images**, it reproduces the demonstrated actions
almost perfectly:

| Model | Offline MAE (rad) |
|---|---|
| Pretrained | ~0.08–0.10 |
| **Ours (50 k, augmented)** | **0.0196** (~4× better) |

Run it yourself: `python scripts/openarm/eval_offline.py`.

**So the model and the data pipeline are fine.** The failure is entirely in *closed loop*.

---

## 3. The problem: closed-loop grasping fails

In closed loop (the policy drives the sim from its *own* rendered observations), the
fingertips get to **~6 cm from the cube**, the gripper opens to approach, then closes on
empty space and retracts. **The cube is never lifted.** This is true for:

- the **pretrained** model *and* **our** model (both ~6 cm short),
- the OpenArm dora pipeline *and* our headless reproduction,
- every cube position, control mode, and initialization we tried.

▶ **[results/openarm_closedloop_reach.mp4](results/openarm_closedloop_reach.mp4)** —
faithful closed-loop rollout: the right arm reaches the cube to ~6 cm and cycles the
gripper, but doesn't secure it.

To debug this without the GUI/dora overhead we built
[`scripts/openarm/closed_loop_probe.py`](../scripts/openarm/closed_loop_probe.py) — a
headless MuJoCo harness that renders the 3 cameras, runs the policy, applies the action
chunk, and measures fingertip→cube distance + cube lift.

---

## 4. The investigation — every hypothesis, tested

The whole point of this track is *how* we narrowed it down. Each row is a hypothesis we
tested and its verdict.

| # | Hypothesis | How we tested | Verdict |
|---|---|---|---|
| 1 | We're executing ACT wrong | Chunk-execution modes: `action[0]`-only vs open-loop vs receding-horizon | **Real bug in our probe, not deploy** — ACT's *first* action ≈ "hold pose"; the reach lives in chunk steps 25–99. Executing only `action[0]` = standing still. Fixed → reaches ~6 cm. |
| 2 | Deploy plumbing (image channels, state order) | Read the dora nodes; rebuilt closed loop from **100% upstream code** | **Correct.** RGB round-trips cleanly; state is right-then-left. Same 6 cm failure with real code → not a plumbing/reimplementation bug. |
| 3 | Camera geometry differs | Render sim at a dataset frame's exact joint pose, overlay | **Matches exactly** — same framing, same extrinsics. The cube lands at the right pixel. |
| 4 | Scene too dark (render gap) | Found `<attach>` drops `cell.xml`'s headlight → sim rendered ~10% too dark | **Real bug, fixed** (restated the headlight in our scene). Brightness now matches the dataset… but the reach stayed 6 cm. |
| 5 | Floor / background (blue checker vs dark enclosure) | Toggled `cell_vis` alpha | **0 cm effect.** |
| 6 | Cube position | Swept cube across the workspace | (0.48, −0.12) toward the right arm is *best*; center is worse. Not the fix. |
| 7 | Initialization (home vs dataset start pose) | Init from both | Minor (5.9 vs 6.2 cm). |
| 8 | Temporal ensembling | Enabled ACT's temporal ensembler | **Made it worse** (averaging → conservative). |
| 9 | Control fidelity | Replicated the real 250 Hz Hermite-upsample + biquad filter | Still ~6 cm, no grasp. Not the fix. |
| 10 | Higher PD gains | Scaled MJCF actuator kp/kv | No improvement (worse for replay). |
| 11 | Kinematic / MuJoCo-version mismatch | Researched `k1000dai` (dataset author) | **No mismatch** — they use *behavior-compatible* ports of the same `openarm_mujoco`; replaying the dataset's own actions in our sim nearly grasps → our sim is faithful. |
| 12 | We broke something with our edits | `git status` of all upstream repos | **No** — pipeline code untouched (only harmless comments + build artifacts). |

**Everything matchable was matched, and both models still reach ~6 cm short.**

---

## 5. The two decisive findings

### (a) The residual render gap
Even **open-loop** (no error compounding), the policy's *first* prediction is ~6 cm off on
*our* render, while it's perfect on the *dataset's* images. After the headlight fix the
overall brightness matches (median pixel diff 7/255), but a tail of differences remains at
the robot's anti-aliased **mesh edges** — and a ResNet vision backbone is sensitive enough
to that fine domain shift to misjudge the reach by ~6 cm.

![render gap](results/openarm_render_gap_dataset_vs_sim.png)
*Dataset (left) vs our sim (right) at the identical joint pose after the headlight fix —
geometry matches; the residual is subtle edge/shading, not gross appearance.*

![three cameras](results/openarm_three_cameras.png)
*The 3 cameras the policy uses. The right **wrist** camera carries the cube during the final
approach — head-camera occlusion isn't the problem.*

### (b) The pretrained model was never validated to grasp
Its model card literally calls it *"ACT model for inference tutorial"* — **no success rate,
no demo video, no eval metrics, no published loss.** Its training config has **`env: null`**:
Enactic **never ran closed-loop grasp evaluation**. It was pure behavior cloning on
success-only demos, then published untested.

**So we were chasing a capability nobody ever established.** A BC policy trained only on
successful demos does *not* automatically grasp closed-loop (covariate shift), and this one
was never checked.

---

## 6. Root cause & why it's not fixable from our side

The ~6 cm shortfall = **residual render domain gap** (fine mesh-edge/shading differences our
sim can't erase to match the dataset's renderer) **+ behavior-cloning covariate shift** (the
policy drifts off the demonstrated manifold as it acts). We matched assets, kinematics,
brightness, control stack, and initialization — and it persists. The only thing that
eliminates a render domain gap is **training on data from the same renderer you deploy in**
(train == deploy), which requires collecting demos *in this exact sim*. That, in turn, needs
either a working scripted-grasp expert (hard: the gripper is force-limited to 7 N with an
angled grasp; our attempts reached ~2 cm but couldn't clamp) or teleoperation (the original
data was human VR/KER — we have no such device).

---

## 7. Lessons (the transferable part)

1. **Closed-loop eval with a success metric is mandatory.** Offline MAE 0.0196 looked
   perfect; the policy still failed. If Enactic had an eval env, they'd have known.
2. **Vision policies are brittle to render drift** — even *subtle* drift the eye barely
   notices. Train == deploy renderer, or expect failure.
3. **Know your policy's inference contract.** Executing only ACT's first action = frozen
   arm. Chunking policies need the whole chunk (or temporal ensembling / receding horizon).
4. **A published checkpoint is not a validated one.** Check for an eval env + success rate.
5. **Reproductions are version-sensitive.** A MuJoCo version bump alone moved results.
6. **Rule out your own tools first.** We verified our edits (git) and reimplementation
   (rebuilt from upstream code) before blaming the environment.

---

## 8. Run the OpenArm track yourself

Requires `datasets/`, `models/`, and `third_party/` fetched (see their READMEs), the
`openarm_pickplace` env, and — for heavy headless rendering — MuJoCo 3.11
(`pip install "mujoco==3.11.*"`; `gym-aloha` downgrades it to 3.8.1).

```bash
# Offline accuracy (open-loop) — this PASSES
env -u PYTHONPATH conda run -n openarm_pickplace python scripts/openarm/eval_offline.py

# Headless closed-loop diagnostic — reaches ~6 cm, no grasp
env -u PYTHONPATH MUJOCO_GL=egl conda run -n openarm_pickplace \
    python scripts/openarm/closed_loop_probe.py --ticks 150 --exec-k 25

# Full dora pipeline (GUI) — the "real" deploy, two terminals:
#  T1: policy server   (pretrained → run_policy_server.py in 0.3.3;
#                        our model → run_policy_server_v2.py in 0.6.x)
#  T2: bash scripts/openarm/run_inference.sh dataflows/local-inference-cube-in-dist.yaml
```

Our training + checkpoint-resume pipeline (Kaggle free GPU) is in [`kaggle/`](../kaggle).

---

## 9. What would actually make it grasp

Collect fresh demos **in this exact sim** (train == deploy → zero render gap) and retrain.
That needs a working data source — a scripted-grasp expert (needs careful grasp-orientation
IK; the gripper is fiddly) or an in-sim teleop recorder. This is left as future work; the
diagnosis above is the deliverable. In the meantime the **ALOHA track** ([`aloha.md`](aloha.md))
gives you the same ACT learning on a system where the loop actually closes.
