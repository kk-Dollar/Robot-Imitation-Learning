#!/usr/bin/env bash
# Terminal 2 of the inference smoke test: the DORA DATAFLOW (sim + plumbing).
#
# This builds and runs Enactic's local-inference dataflow graph, which:
#   - runs the MuJoCo sim of OpenArm in the `demo` scene (cell + orange cube),
#   - renders the 3 cameras + reads joint state each tick,
#   - bundles them (observer) and ships them to the policy server over the
#     Unix socket (policy-server node = thin client to Terminal 1),
#   - unpacks the returned action chunk (actions-executor) and drives the arms,
#   - opens the interactive MuJoCo VIEWER window on your screen.
#
# MUST run in the `openarm_pickplace` conda env (dora-rs-cli + mujoco node +
# openarm_mujoco). The policy server (Terminal 1) must already be listening on
# the same socket BEFORE you start this.
#
# `dora build` runs each node's `build:` line (pip install -e nodes/...) into
# the active env; `dora run` launches the graph. We do NOT pass --uv, so it
# uses this conda env directly instead of creating a uv-managed venv.
#
# Usage (from repo root, with openarm_pickplace active or via conda run):
#   env -u PYTHONPATH conda run -n openarm_pickplace bash scripts/run_inference.sh
#
# Optional arg: a dataflow YAML to run instead of the upstream default. Use our
# cube-in-distribution variant (fixes the pretrained model's reach mismatch):
#   ... bash scripts/run_inference.sh dataflows/local-inference-cube-in-dist.yaml
#
# `dora build`/`run` are executed from the upstream dataflow dir so each node's
# relative `build:` path (nodes/...) resolves, regardless of where the YAML lives.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATAFLOW_DIR="${REPO_ROOT}/third_party/dora-openarm-evaluation"
SOCKET="${SOCKET:-/dev/shm/policy-server.socket}"

# Dataflow YAML: default to the upstream one; accept an override (abs, or
# relative to the repo root) as $1.
DATAFLOW_ARG="${1:-${DATAFLOW_DIR}/dataflow-local-inference.yaml}"
case "${DATAFLOW_ARG}" in
  /*) DATAFLOW="${DATAFLOW_ARG}" ;;
  *)  DATAFLOW="${REPO_ROOT}/${DATAFLOW_ARG}" ;;
esac
if [ ! -f "${DATAFLOW}" ]; then
  echo "ERROR: dataflow file not found: ${DATAFLOW}" >&2
  exit 1
fi

cd "${DATAFLOW_DIR}"

if [ ! -S "${SOCKET}" ]; then
  echo "WARNING: policy server socket not found at ${SOCKET}"
  echo "Start Terminal 1 first: scripts/run_policy_server.py"
  echo "Continuing anyway (the policy-server node will wait/retry)..."
fi

# `dora build` resolves each node's relative `build:` path (nodes/...) relative
# to the DATAFLOW FILE's directory. Our custom dataflows live outside that dir,
# so always BUILD against the upstream YAML (whose nodes/ paths resolve) — nodes
# are shared/installed into this env — then RUN the requested dataflow.
UPSTREAM="${DATAFLOW_DIR}/dataflow-local-inference.yaml"
echo "[1/2] dora build ${UPSTREAM} (ensures all nodes are installed in this env)"
dora build "${UPSTREAM}"

echo "[2/2] dora run ${DATAFLOW} (SOCKET=${SOCKET})"
SOCKET="${SOCKET}" dora run "${DATAFLOW}"
