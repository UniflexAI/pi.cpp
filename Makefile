SHELL := /bin/bash

BUILD_DIR ?= build
BUILD_TYPE ?= Release
TRT_FLAGS ?= --fp16 --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference

PI_ONNX_DIR ?= assets/pi05/onnx
PI_ENGINE_DIR ?= assets/pi05/engines

PREFIX_EMBED_ONNX ?= $(PI_ONNX_DIR)/prefix_embed.onnx
PREFIX_LM_ONNX ?= $(PI_ONNX_DIR)/prefix_lm.onnx
SUFFIX_STEP_ONNX ?= $(PI_ONNX_DIR)/suffix_step.onnx
PREFIX_EMBED_ENGINE ?= $(PI_ENGINE_DIR)/prefix_embed.engine
PREFIX_LM_ENGINE ?= $(PI_ENGINE_DIR)/prefix_lm.engine
SUFFIX_STEP_ENGINE ?= $(PI_ENGINE_DIR)/suffix_step.engine

FASTWAM_ONNX_DIR ?= assets/fastwam_libero/onnx
FASTWAM_ENGINE_DIR ?= assets/fastwam_libero/engines

QWENVLA_ONNX_DIR ?= assets/qwenvla_libero/onnx
QWENVLA_ENGINE_DIR ?= assets/qwenvla_libero/engines

SMOLVLA_ONNX_DIR ?= assets/smolvla_libero/onnx
SMOLVLA_ENGINE_DIR ?= assets/smolvla_libero/engines

VAE_IMAGE_ENCODER_ONNX ?= $(FASTWAM_ONNX_DIR)/vae_image_encoder.onnx
VIDEO_PREFILL_ONNX ?= $(FASTWAM_ONNX_DIR)/video_prefill.onnx
ACTION_STEP_ONNX ?= $(FASTWAM_ONNX_DIR)/action_step_dynamic_kv.onnx
VAE_IMAGE_ENCODER_ENGINE ?= $(FASTWAM_ENGINE_DIR)/vae_image_encoder.engine
VIDEO_PREFILL_ENGINE ?= $(FASTWAM_ENGINE_DIR)/video_prefill.engine
ACTION_STEP_ENGINE ?= $(FASTWAM_ENGINE_DIR)/action_step_dynamic_kv.engine

QWENVLA_BACKBONE_ONNX ?= $(QWENVLA_ONNX_DIR)/backbone.onnx
QWENVLA_ACTION_STEP_ONNX ?= $(QWENVLA_ONNX_DIR)/action_step.onnx
QWENVLA_BACKBONE_ENGINE ?= $(QWENVLA_ENGINE_DIR)/backbone.engine
QWENVLA_ACTION_STEP_ENGINE ?= $(QWENVLA_ENGINE_DIR)/action_step.engine

SMOLVLA_PREFIX_EMBED_ONNX ?= $(SMOLVLA_ONNX_DIR)/prefix_embed.onnx
SMOLVLA_PREFIX_LM_ONNX ?= $(SMOLVLA_ONNX_DIR)/prefix_lm.onnx
SMOLVLA_SUFFIX_LOOP_ONNX ?= $(SMOLVLA_ONNX_DIR)/suffix_loop.onnx
SMOLVLA_PREFIX_EMBED_ENGINE ?= $(SMOLVLA_ENGINE_DIR)/prefix_embed.engine
SMOLVLA_PREFIX_LM_ENGINE ?= $(SMOLVLA_ENGINE_DIR)/prefix_lm.engine
SMOLVLA_SUFFIX_LOOP_ENGINE ?= $(SMOLVLA_ENGINE_DIR)/suffix_loop.engine

.PHONY: all configure py_sync pi05_offline_run engines_pi05 engines_fastwam engines_qwenvla engines_smolvla test clean help

all: test

configure:
	cmake -S . -B $(BUILD_DIR) -GNinja -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

py_sync:
	uv sync

pi05_offline_run: py_sync
	uv run pi_offline_run

engines_pi05: $(PREFIX_EMBED_ENGINE) $(PREFIX_LM_ENGINE) $(SUFFIX_STEP_ENGINE)

engines_fastwam: $(VAE_IMAGE_ENCODER_ENGINE) $(VIDEO_PREFILL_ENGINE) $(ACTION_STEP_ENGINE)

engines_qwenvla: $(QWENVLA_BACKBONE_ENGINE) $(QWENVLA_ACTION_STEP_ENGINE)

engines_smolvla: $(SMOLVLA_PREFIX_EMBED_ENGINE) $(SMOLVLA_PREFIX_LM_ENGINE) $(SMOLVLA_SUFFIX_LOOP_ENGINE)

$(PI_ENGINE_DIR) $(FASTWAM_ENGINE_DIR) $(QWENVLA_ENGINE_DIR) $(SMOLVLA_ENGINE_DIR):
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

$(QWENVLA_BACKBONE_ENGINE): | $(QWENVLA_ENGINE_DIR)
	trtexec --onnx=$(QWENVLA_BACKBONE_ONNX) --saveEngine=$@ --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference

$(QWENVLA_ACTION_STEP_ENGINE): | $(QWENVLA_ENGINE_DIR)
	trtexec --onnx=$(QWENVLA_ACTION_STEP_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(SMOLVLA_PREFIX_EMBED_ENGINE): | $(SMOLVLA_ENGINE_DIR)
	trtexec --onnx=$(SMOLVLA_PREFIX_EMBED_ONNX) --saveEngine=$@ $(TRT_FLAGS)

$(SMOLVLA_PREFIX_LM_ENGINE): | $(SMOLVLA_ENGINE_DIR)
	trtexec --onnx=$(SMOLVLA_PREFIX_LM_ONNX) --saveEngine=$@ --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference

$(SMOLVLA_SUFFIX_LOOP_ENGINE): | $(SMOLVLA_ENGINE_DIR)
	trtexec --onnx=$(SMOLVLA_SUFFIX_LOOP_ONNX) --saveEngine=$@ --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference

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
	@echo "  make engines_qwenvla  Convert QwenVLA ONNX files into TensorRT engines"
	@echo "  make engines_smolvla  Convert SmolVLA ONNX files into TensorRT engines"
	@echo "  make test         Build and run tests"
	@echo "  make clean        Remove build directory"
	@echo ""
	@echo "Config variables:"
	@echo "  PI_ONNX_DIR=$(PI_ONNX_DIR)"
	@echo "  PI_ENGINE_DIR=$(PI_ENGINE_DIR)"
	@echo "  FASTWAM_ONNX_DIR=$(FASTWAM_ONNX_DIR)"
	@echo "  FASTWAM_ENGINE_DIR=$(FASTWAM_ENGINE_DIR)"
	@echo "  QWENVLA_ONNX_DIR=$(QWENVLA_ONNX_DIR)"
	@echo "  QWENVLA_ENGINE_DIR=$(QWENVLA_ENGINE_DIR)"
	@echo "  SMOLVLA_ONNX_DIR=$(SMOLVLA_ONNX_DIR)"
	@echo "  SMOLVLA_ENGINE_DIR=$(SMOLVLA_ENGINE_DIR)"
	@echo "  TRTEXEC=trtexec"
	@echo "  TRT_FLAGS=$(TRT_FLAGS)"
