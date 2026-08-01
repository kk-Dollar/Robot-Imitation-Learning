# Copyright 2026
# Licensed under the Apache License, Version 2.0; see http://www.apache.org/licenses/LICENSE-2.0
"""LIVE viewer for ALOHA ACT inference — watch the policy pick & transfer the cube
in real time, in a pop-up window (the gym-aloha equivalent of the OpenArm MuJoCo
viewer). gym-aloha IS MuJoCo (via dm-control); it only exposes 'rgb_array', so we
render each frame offscreen (EGL) and show it live in a Tkinter window (the env's
opencv is a headless build with no GUI, so we use tkinter+PIL which are present).

Runs in the 0.3.3 env (handles the pretrained model's old norm format natively).
NEEDS A DISPLAY (run in your desktop terminal; DISPLAY must be set).

Run:
  env -u PYTHONPATH conda run --no-capture-output -n openarm_policyserver \
      python scripts/watch_aloha.py                 # loop forever, press q to quit
  ... python scripts/watch_aloha.py --episodes 5 --scale 1.6
Eval YOUR model:  --policy path/to/model
"""
import argparse, os
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen render; Tk uses the X display
import tkinter as tk  # noqa: E402
import gymnasium as gym, gym_aloha, torch  # noqa: E402
from PIL import Image, ImageTk, ImageDraw, ImageFont  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402

REW_STAGE = {0: "-", 1: "touched", 2: "lifted", 3: "transferred", 4: "HELD (success)"}


def _font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="lerobot/act_aloha_sim_transfer_cube_human")
    ap.add_argument("--task", default="AlohaTransferCube-v0")
    ap.add_argument("--episodes", type=int, default=0, help="0 = loop until you press q")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--scale", type=float, default=1.4, help="window upscale factor")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"loading policy {args.policy} on {dev} ...")
    policy = ACTPolicy.from_pretrained(args.policy)
    policy.eval(); policy.to(dev)
    env = gym.make(f"gym_aloha/{args.task}", obs_type="pixels_agent_pos", render_mode="rgb_array")

    # ---- Tk live window ----
    root = tk.Tk()
    root.title("ALOHA ACT — live inference (press q to quit)")
    label = tk.Label(root); label.pack()
    state = {"quit": False}
    root.bind("<q>", lambda e: state.update(quit=True))
    root.bind("<Escape>", lambda e: state.update(quit=True))
    root.protocol("WM_DELETE_WINDOW", lambda: state.update(quit=True))
    font = _font(max(14, int(18 * args.scale)))

    def show(frame_rgb, lines):
        img = Image.fromarray(frame_rgb)
        if args.scale != 1.0:
            img = img.resize((int(img.width * args.scale), int(img.height * args.scale)))
        d = ImageDraw.Draw(img)
        for i, t in enumerate(lines):
            xy = (10, 8 + i * (font.size + 6))
            d.text((xy[0] + 1, xy[1] + 1), t, fill=(0, 0, 0), font=font)   # shadow
            d.text(xy, t, fill=(0, 255, 0), font=font)
        photo = ImageTk.PhotoImage(img)
        label.config(image=photo); label.image = photo
        root.update_idletasks(); root.update()

    ep = 0; succ = 0
    try:
        while (args.episodes == 0 or ep < args.episodes) and not state["quit"]:
            obs, info = env.reset(seed=ep); policy.reset(); best = 0.0
            for step in range(args.max_steps):
                if state["quit"]:
                    break
                batch = {
                    "observation.images.top": torch.from_numpy(obs["pixels"]["top"]).permute(2, 0, 1)[None].float().to(dev) / 255.0,
                    "observation.state": torch.from_numpy(np.asarray(obs["agent_pos"], np.float32))[None].to(dev),
                }
                with torch.no_grad():
                    action = policy.select_action(batch).squeeze(0).cpu().numpy()
                obs, reward, term, trunc, info = env.step(action)
                best = max(best, float(reward))
                show(env.render(), [
                    f"episode {ep}   step {step}",
                    f"reward {best:.0f}/4   ({REW_STAGE.get(int(best), '?')})",
                    f"running success {succ}/{ep}" + (f" = {100*succ/ep:.0f}%" if ep else ""),
                ])
                if term or trunc:
                    break
            is_success = bool(info.get("is_success", best >= 4))
            succ += is_success; ep += 1
            print(f"episode {ep-1}: {'SUCCESS' if is_success else 'fail'}  (max reward {best:.0f}/4)  "
                  f"| running {succ}/{ep} = {100*succ/ep:.0f}%")
    except (KeyboardInterrupt, tk.TclError):
        pass
    finally:
        env.close()
        try:
            root.destroy()
        except Exception:
            pass
        if ep:
            print(f"\nfinal: {succ}/{ep} = {100*succ/ep:.0f}% success")


if __name__ == "__main__":
    main()
