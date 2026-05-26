#!/usr/bin/env bash
set -euo pipefail

cd "${PI_CPP_HOME:-/workspaces/pi.cpp}"

MODEL_DIR="${PI_CPP_MODEL_DIR:-assets/pi05_libero}"
ENGINE_DIR="${PI_CPP_ENGINE_DIR:-${MODEL_DIR}/engines}"
ONNX_DIR="${PI_CPP_ONNX_DIR:-${MODEL_DIR}/onnx}"
TRT_FLAGS_DEFAULT="--stronglyTyped --allowWeightStreaming --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference"
TRT_FLAGS="${PI_CPP_TRT_FLAGS:-${TRT_FLAGS_DEFAULT}}"

missing=0
for engine in prefix_embed.engine prefix_lm.engine suffix_step.engine; do
  if [[ ! -s "${ENGINE_DIR}/${engine}" ]]; then
    missing=1
    break
  fi
done

if [[ "${missing}" == "1" ]]; then
  for onnx in prefix_embed.onnx prefix_lm.onnx suffix_step.onnx; do
    if [[ ! -s "${ONNX_DIR}/${onnx}" ]]; then
      echo "[pi.cpp] missing ${ONNX_DIR}/${onnx}; cannot build TensorRT engines" >&2
      exit 1
    fi
  done

  echo "[pi.cpp] TensorRT engines missing; building for this GPU under ${ENGINE_DIR}"
  make engines_pi05 \
    PI_ONNX_DIR="${ONNX_DIR}" \
    PI_ENGINE_DIR="${ENGINE_DIR}" \
    TRT_FLAGS="${TRT_FLAGS}"
else
  echo "[pi.cpp] TensorRT engines found under ${ENGINE_DIR}"
fi

exec "$@"
