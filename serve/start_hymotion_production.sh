#!/usr/bin/env bash
set -euo pipefail
MOTION_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$MOTION_REPO_ROOT"
export MOTION_BACKEND=hymotion_lite
export HYMOTION_DEFAULT_STEPS=16
export MOTION_CACHE="${MOTION_CACHE:-1}"
export HYMOTION_DEVICE="${HYMOTION_DEVICE:-cuda:1}"
export HYMOTION_MESH_BATCH_FRAMES="${HYMOTION_MESH_BATCH_FRAMES:-120}"
MOTION_SERVER_PYTHON="${MOTION_SERVER_PYTHON:-$MOTION_REPO_ROOT/.dart-env/bin/python}"
exec "$MOTION_SERVER_PYTHON" -m uvicorn serve.generate_server:app \
  --host "${MOTION_HOST:-127.0.0.1}" --port "${MOTION_PORT:-8018}"
