SHELL := /bin/bash

BUILD_DIR ?= build
BUILD_TYPE ?= Release
TRT_FLAGS ?= --fp16 --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference

PI_ONNX_DIR ?= assets/pi05_libero/onnx
PI_ENGINE_DIR ?= assets/pi05_libero/engines

PREFIX_EMBED_ONNX ?= $(PI_ONNX_DIR)/prefix_embed.onnx
PREFIX_LM_ONNX ?= $(PI_ONNX_DIR)/prefix_lm.onnx
SUFFIX_STEP_ONNX ?= $(PI_ONNX_DIR)/suffix_step.onnx
PREFIX_EMBED_ENGINE ?= $(PI_ENGINE_DIR)/prefix_embed.engine
PREFIX_LM_ENGINE ?= $(PI_ENGINE_DIR)/prefix_lm.engine
SUFFIX_STEP_ENGINE ?= $(PI_ENGINE_DIR)/suffix_step.engine

FASTWAM_ONNX_DIR ?= assets/fastwam_libero/onnx
FASTWAM_ENGINE_DIR ?= assets/fastwam_libero/engines

VAE_IMAGE_ENCODER_ONNX ?= $(FASTWAM_ONNX_DIR)/vae_image_encoder.onnx
VIDEO_PREFILL_ONNX ?= $(FASTWAM_ONNX_DIR)/video_prefill.onnx
ACTION_STEP_ONNX ?= $(FASTWAM_ONNX_DIR)/action_step_dynamic_kv.onnx
VAE_IMAGE_ENCODER_ENGINE ?= $(FASTWAM_ENGINE_DIR)/vae_image_encoder.engine
VIDEO_PREFILL_ENGINE ?= $(FASTWAM_ENGINE_DIR)/video_prefill.engine
ACTION_STEP_ENGINE ?= $(FASTWAM_ENGINE_DIR)/action_step_dynamic_kv.engine

.PHONY: all configure py_sync pi05_offline_run engines_pi05 engines_fastwam test clean help FORCE

all: test

configure:
	cmake -S . -B $(BUILD_DIR) -GNinja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

py_sync:
	uv sync

pi05_offline_run: py_sync
	uv run pi_offline_run

engines_pi05: $(PREFIX_EMBED_ENGINE) $(PREFIX_LM_ENGINE) $(SUFFIX_STEP_ENGINE)

engines_fastwam: $(VAE_IMAGE_ENCODER_ENGINE) $(VIDEO_PREFILL_ENGINE) $(ACTION_STEP_ENGINE)

$(PI_ENGINE_DIR) $(FASTWAM_ENGINE_DIR):
	mkdir -p $@

$(PREFIX_EMBED_ENGINE): | $(PI_ENGINE_DIR)
	trtexec --onnx=$(PREFIX_EMBED_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(PREFIX_LM_ENGINE): | $(PI_ENGINE_DIR)
	trtexec --onnx=$(PREFIX_LM_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(SUFFIX_STEP_ENGINE): | $(PI_ENGINE_DIR)
	trtexec --onnx=$(SUFFIX_STEP_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(VAE_IMAGE_ENCODER_ENGINE): | $(FASTWAM_ENGINE_DIR)
	trtexec --onnx=$(VAE_IMAGE_ENCODER_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(VIDEO_PREFILL_ENGINE): | $(FASTWAM_ENGINE_DIR)
	trtexec --onnx=$(VIDEO_PREFILL_ONNX) --saveEngine=$@ $(TRT_FLAGS) --outputIOFormats=fp16:chw

$(ACTION_STEP_ENGINE): | $(FASTWAM_ENGINE_DIR)
	trtexec --onnx=$(ACTION_STEP_ONNX) --saveEngine=$@ $(TRT_FLAGS)

test: configure
	cmake --build $(BUILD_DIR)
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "Targets:"
	@echo "  make pi05_offline_run  Build Python binding and run the PI0.5 wrapper smoke runner"
	@echo "  make engines_pi05     Convert PI0.5 ONNX files into TensorRT engines"
	@echo "  make engines_fastwam  Convert FastWAM ONNX files into TensorRT engines"
	@echo "  make test         Build and run tests"
	@echo "  make clean        Remove build directory"
	@echo ""
	@echo "Config variables:"
	@echo "  PI_ONNX_DIR=$(PI_ONNX_DIR)"
	@echo "  PI_ENGINE_DIR=$(PI_ENGINE_DIR)"
	@echo "  FASTWAM_ONNX_DIR=$(FASTWAM_ONNX_DIR)"
	@echo "  FASTWAM_ENGINE_DIR=$(FASTWAM_ENGINE_DIR)"
	@echo "  TRTEXEC=trtexec"
	@echo "  TRT_FLAGS=$(TRT_FLAGS)"
