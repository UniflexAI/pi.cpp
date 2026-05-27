#!/usr/bin/env bash
set -euo pipefail

cd "${PI_CPP_HOME:-/workspaces/pi.cpp}"

echo "[pi.cpp] ensuring PI0.5 TensorRT engines via Makefile"
make engines_pi05

exec "$@"
