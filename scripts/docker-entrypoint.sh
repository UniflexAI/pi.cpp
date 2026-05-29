#!/usr/bin/env bash
set -euo pipefail

cd "${PI_CPP_HOME:-/workspaces/pi.cpp}"

echo "[pi.cpp] ensuring FastWAM LIBERO TensorRT engines via Makefile"
make engines_fastwam

exec "$@"
