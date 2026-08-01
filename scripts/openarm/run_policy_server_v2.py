# Copyright 2026
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Closed-loop policy server for OUR trained ACT (lerobot 0.6.x).

Terminal 1 of the closed-loop eval. Unlike Enactic's src/local_policy_server.py
(which calls predict_action_chunk with NO normalization -- correct only for the
0.3.3 pretrained model whose normalization is baked in-model), this server runs
the 0.6.x processor pipeline:  preprocess(normalize) -> predict -> postprocess
(unnormalize).  That is required because 0.6.x stores normalization in separate
processor files, not inside the model.

It reuses Enactic's Arrow/image/socket plumbing (observation_to_batch etc.) so
the wire protocol with the dora dataflow is identical -- only the model call
differs.

MUST run in the `openarm_pickplace` env (lerobot 0.6.1), NOT openarm_policyserver
(0.3.3).  Start this BEFORE the dataflow (Terminal 2).

Run:
  env -u PYTHONPATH conda run -n openarm_pickplace python scripts/run_policy_server_v2.py
Optional arg: socket path (default /dev/shm/policy-server.socket).
Optional env:  CKPT=/path/to/checkpoint/pretrained_model  to eval a different one.
"""

import json
import os
import socket
import sys
from pathlib import Path

import pyarrow as pa
import torch

# Reuse Enactic's Arrow-decoding + image helpers so the dataflow protocol matches.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "third_party/dora-openarm-evaluation/src"))
import local_policy_server as enactic  # noqa: E402  (observation_to_batch, CAMERA_KEY_MAP, ...)

from lerobot.policies.pretrained import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

DEFAULT_CKPT = REPO_ROOT / "outputs/act_openarm_cube_kaggle/checkpoints/050000/pretrained_model"
DEFAULT_SOCKET = "/dev/shm/policy-server.socket"


def main():
    socket_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOCKET
    ckpt = os.environ.get("CKPT", str(DEFAULT_CKPT))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("OUR ACT policy server (lerobot 0.6.x, processor pipeline)")
    print(f"  checkpoint: {ckpt}")
    print(f"  device    : {device}")
    print("=" * 70)

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.pretrained_path = ckpt
    policy = get_policy_class(cfg.type).from_pretrained(pretrained_name_or_path=ckpt, config=cfg)
    policy.eval()
    policy.to(device)
    policy.reset()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )

    # Tell Enactic's image helper what sizes the model expects.
    for model_key in enactic.CAMERA_KEY_MAP.values():
        _, h, w = policy.config.input_features[model_key].shape
        enactic.IMAGE_SIZES[model_key] = (h, w)
    print(f"Policy + processors loaded. Expected image sizes: {enactic.IMAGE_SIZES}")

    if os.path.exists(socket_path):
        os.remove(socket_path)

    _dumped = {"done": False}  # DEBUG_DUMP: only dump the first observation
    print(f"Listening on {socket_path}  (start the dataflow now; this is one-shot)")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(socket_path)
        sock.listen()
        try:
            with sock.accept()[0] as conn:
                print("Connected")
                with conn.makefile("rw") as io:
                    for line in io:
                        request = json.loads(line)
                        with pa.OSFile(request["data_path"], "rb") as f:
                            with pa.ipc.open_file(f) as reader:
                                obs = reader.get_batch(0).to_struct_array()[0]
                        batch = enactic.observation_to_batch(obs, device)
                        # DEBUG: dump the FIRST observation's camera images exactly
                        # as the policy sees them, to compare against dataset frames.
                        if os.environ.get("DEBUG_DUMP") and not _dumped["done"]:
                            from PIL import Image as _Im
                            ddir = os.environ["DEBUG_DUMP"]
                            os.makedirs(ddir, exist_ok=True)
                            for mk in enactic.CAMERA_KEY_MAP.values():
                                arr = (batch[mk][0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                                _Im.fromarray(arr).save(f"{ddir}/deploy_{mk.split('.')[-1]}.png")
                            _dumped["done"] = True
                            print(f"[DEBUG] dumped deploy camera images to {ddir}")
                        with torch.no_grad():
                            pbatch = preprocessor(batch)
                            chunk = policy.predict_action_chunk(pbatch)  # (1, chunk, 16)
                            chunk = postprocessor(chunk)                  # unnormalize
                        positions = chunk.squeeze(0).cpu().numpy().tolist()
                        io.write(json.dumps({
                            "interval": enactic.INTERVAL_NS,
                            "cutoff_hz": enactic.CUTOFF_HZ,
                            "positions": positions,
                        }) + "\n")
                        io.flush()
        finally:
            if os.path.exists(socket_path):
                os.remove(socket_path)


if __name__ == "__main__":
    main()
