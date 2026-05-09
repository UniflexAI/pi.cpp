SHELL := /bin/bash

BUILD_DIR ?= build
BUILD_TYPE ?= Release
CMAKE ?= cmake
CTEST ?= ctest
TRTEXEC ?= trtexec
UV ?= uv

PI_ONNX_DIR ?= onnx/pi05_aloha
PI_ENGINE_DIR ?= assets/pi05_aloha

SIGLIP_ONNX ?= $(PI_ONNX_DIR)/siglip.onnx
PREFIX_LM_ONNX ?= $(PI_ONNX_DIR)/prefix_lm.onnx
SUFFIX_DENOISE_ONNX ?= $(PI_ONNX_DIR)/suffix_denoise.onnx

SIGLIP_ENGINE ?= $(PI_ENGINE_DIR)/siglip.engine
PREFIX_LM_ENGINE ?= $(PI_ENGINE_DIR)/prefix_lm.engine
SUFFIX_DENOISE_ENGINE ?= $(PI_ENGINE_DIR)/suffix_denoise.engine

.PHONY: all configure py_sync pi_run pi_bench pi_inspect pi05_offline_run trt_compile test clean help

all: pi_run

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) -GNinja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

py_sync:
	$(UV) sync

pi_run: configure
	$(CMAKE) --build $(BUILD_DIR) --target pi-run

pi_bench: configure
	$(CMAKE) --build $(BUILD_DIR) --target pi-bench

pi_inspect: configure
	$(CMAKE) --build $(BUILD_DIR) --target pi-inspect

pi05_offline_run: py_sync
	$(UV) run pi05-offline-run --skip-dataset-load --dataset lerobot/aloha_sim_transfer_cube_human

trt_compile: $(SIGLIP_ENGINE) $(PREFIX_LM_ENGINE) $(SUFFIX_DENOISE_ENGINE)

$(PI_ENGINE_DIR):
	mkdir -p $@

$(SIGLIP_ENGINE): | $(PI_ENGINE_DIR)
	@test -f $(SIGLIP_ONNX) || { echo "missing ONNX: $(SIGLIP_ONNX)"; exit 1; }
	$(TRTEXEC) --onnx=$(SIGLIP_ONNX) --saveEngine=$@ --bf16

$(PREFIX_LM_ENGINE): | $(PI_ENGINE_DIR)
	@test -f $(PREFIX_LM_ONNX) || { echo "missing ONNX: $(PREFIX_LM_ONNX)"; exit 1; }
	$(TRTEXEC) --onnx=$(PREFIX_LM_ONNX) --saveEngine=$@ --bf16

$(SUFFIX_DENOISE_ENGINE): | $(PI_ENGINE_DIR)
	@test -f $(SUFFIX_DENOISE_ONNX) || { echo "missing ONNX: $(SUFFIX_DENOISE_ONNX)"; exit 1; }
	$(TRTEXEC) --onnx=$(SUFFIX_DENOISE_ONNX) --saveEngine=$@ --bf16

test: configure
	$(CMAKE) --build $(BUILD_DIR)
	$(CTEST) --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "Targets:"
	@echo "  make pi_run       Build the pi-run executable"
	@echo "  make pi_bench     Build the pi-bench executable"
	@echo "  make pi_inspect   Build the pi-inspect executable"
	@echo "  make pi05_offline_run  Build Python binding and run the LeRobot offline runner"
	@echo "  make trt_compile  Convert split PI ONNX files into TensorRT engines"
	@echo "  make test         Build and run tests"
	@echo "  make clean        Remove build directory"
	@echo ""
	@echo "Config variables:"
	@echo "  PI_ONNX_DIR=$(PI_ONNX_DIR)"
	@echo "  PI_ENGINE_DIR=$(PI_ENGINE_DIR)"
	@echo "  TRTEXEC=$(TRTEXEC)"
	@echo "  UV=$(UV)"
