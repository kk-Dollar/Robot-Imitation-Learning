#!/usr/bin/env python3
# Terminal 1 of the inference smoke test: the POLICY SERVER.
#
# This is a thin wrapper around Enactic's tested policy server at
#   third_party/dora-openarm-evaluation/src/local_policy_server.py
# We reuse their code verbatim and override only ONE thing: the model path,
# pointing it at our LOCAL checkpoint clone (models/act-...) instead of
# re-downloading "enactic/act-openarm-2-cell-pick_up_cube_mujoco" from the Hub.
#
# The server:
#   - loads the ACT policy (with its baked-in normalization buffers),
#   - listens on a Unix socket (/dev/shm/policy-server.socket),
#   - for each request: reads an Arrow observation bundle (joint state + 3
#     camera images) from /dev/shm, runs predict_action_chunk(), and writes
#     back a 100x16 action chunk as JSON.
#
# MUST run in the `openarm_policyserver` conda env (lerobot==0.3.3), because
# this checkpoint stores normalization stats as in-model buffers that only the
# older lerobot architecture loads correctly. lerobot 0.6.1 silently drops them.
#
# Usage (from repo root):
#   env -u PYTHONPATH conda run -n openarm_policyserver \
#       python scripts/run_policy_server.py [socket_path]

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_SRC = REPO_ROOT / "third_party" / "dora-openarm-evaluation" / "src"
LOCAL_MODEL = REPO_ROOT / "models" / "act-openarm-2-cell-pick_up_cube_mujoco"
DEFAULT_SOCKET = "/dev/shm/policy-server.socket"

sys.path.insert(0, str(SERVER_SRC))
import local_policy_server as lps  # noqa: E402  (path set above)

# Override the hardcoded Hub id with our local checkout.
lps.PRETRAINED_PATH = str(LOCAL_MODEL)

if __name__ == "__main__":
    socket_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOCKET
    # local_policy_server.main() reads the socket from sys.argv[1].
    sys.argv = [sys.argv[0], socket_path]
    print(f"[wrapper] serving local model: {lps.PRETRAINED_PATH}", flush=True)
    print(f"[wrapper] socket: {socket_path}", flush=True)
    print(
        "[wrapper] NOTE: after 'Listening on ...' appears, this process will\n"
        "[wrapper]       BLOCK and look idle. That is NORMAL — it is waiting for\n"
        "[wrapper]       Terminal 2 (the dora dataflow) to connect. Do NOT Ctrl-C.\n"
        "[wrapper]       Now start Terminal 2: bash scripts/run_inference.sh\n"
        "[wrapper]       The server handles ONE session and exits when the\n"
        "[wrapper]       dataflow stops; restart this before re-running Terminal 2.",
        flush=True,
    )
    lps.main()
