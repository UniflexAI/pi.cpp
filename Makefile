SHELL := /bin/bash

BUILD_DIR ?= build
BUILD_TYPE ?= Release
CMAKE ?= cmake
CTEST ?= ctest
TRTEXEC ?= trtexec
TRT_FLAGS ?= --fp16 --builderOptimizationLevel=3 --memPoolSize=workspace:4096
UV ?= uv
PYTHON ?= python

OPENPI_DIR ?= ../openpi
PI_CONFIG ?= pi05_aloha
PI_CHECKPOINT ?=
PI_EXPORT_DIR ?= work/exports/pi05_aloha
PI_EXPORT_DEVICE ?= cuda
PI_EXPORT_DTYPE ?= float16
PI_EXPORT_OPSET ?= 17
PI_ONNX_DIR ?= $(PI_EXPORT_DIR)/onnx
PI_EXPORT_STAMP ?= $(PI_EXPORT_DIR)/.export.stamp
PI_ENGINE_DIR ?= assets/pi05_aloha/engines

PREFIX_EMBED_ONNX ?= $(PI_ONNX_DIR)/prefix_embed.onnx
PREFIX_LM_ONNX ?= $(PI_ONNX_DIR)/prefix_lm.onnx
SUFFIX_STEP_ONNX ?= $(PI_ONNX_DIR)/suffix_step.onnx
PI_ONNX_FILES := $(PREFIX_EMBED_ONNX) $(PREFIX_LM_ONNX) $(SUFFIX_STEP_ONNX)

PREFIX_EMBED_ENGINE ?= $(PI_ENGINE_DIR)/prefix_embed.engine
PREFIX_LM_ENGINE ?= $(PI_ENGINE_DIR)/prefix_lm.engine
SUFFIX_STEP_ENGINE ?= $(PI_ENGINE_DIR)/suffix_step.engine

FASTWAM_DIR ?= ../FastWAM
FASTWAM_TASK ?= robotwin_uncond_3cam_384_1e-4
FASTWAM_CHECKPOINT ?=
FASTWAM_DATASET_STATS ?=
FASTWAM_EXPORT_DIR ?= work/exports/fastwam_robotwin
FASTWAM_EXPORT_DEVICE ?= cuda
FASTWAM_MIXED_PRECISION ?= fp16
FASTWAM_EXPORT_OPSET ?= 20
FASTWAM_ONNX_DIR ?= $(FASTWAM_EXPORT_DIR)/onnx
FASTWAM_EXPORT_STAMP ?= $(FASTWAM_EXPORT_DIR)/.export.stamp
FASTWAM_ENGINE_DIR ?= assets/fastwam_robotwin/engines

VAE_IMAGE_ENCODER_ONNX ?= $(FASTWAM_ONNX_DIR)/vae_image_encoder.onnx
VIDEO_PREFILL_ONNX ?= $(FASTWAM_ONNX_DIR)/video_prefill.onnx
ACTION_STEP_ONNX ?= $(FASTWAM_ONNX_DIR)/action_step_dynamic_kv.onnx
FASTWAM_ONNX_FILES := $(VAE_IMAGE_ENCODER_ONNX) $(VIDEO_PREFILL_ONNX) $(ACTION_STEP_ONNX)

VAE_IMAGE_ENCODER_ENGINE ?= $(FASTWAM_ENGINE_DIR)/vae_image_encoder.engine
VIDEO_PREFILL_ENGINE ?= $(FASTWAM_ENGINE_DIR)/video_prefill.engine
ACTION_STEP_ENGINE ?= $(FASTWAM_ENGINE_DIR)/action_step_dynamic_kv.engine

.PHONY: all configure py_sync pi_run pi_bench pi_inspect pi05_offline_run onnx_pi05 export_fastwam engines_pi05 engines_fastwam test clean help FORCE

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

onnx_pi05: $(PI_ONNX_FILES)

export_fastwam: $(FASTWAM_ONNX_FILES)

engines_pi05: $(PREFIX_EMBED_ENGINE) $(PREFIX_LM_ENGINE) $(SUFFIX_STEP_ENGINE)

engines_fastwam: $(VAE_IMAGE_ENCODER_ENGINE) $(VIDEO_PREFILL_ENGINE) $(ACTION_STEP_ENGINE)

$(PI_ENGINE_DIR) $(FASTWAM_ENGINE_DIR):
	mkdir -p $@

$(PI_ONNX_FILES): $(PI_EXPORT_STAMP)

$(FASTWAM_ONNX_FILES): $(FASTWAM_EXPORT_STAMP)

$(PI_EXPORT_STAMP): FORCE
	@if [ ! -f "$(PREFIX_EMBED_ONNX)" ] || [ ! -f "$(PREFIX_LM_ONNX)" ] || [ ! -f "$(SUFFIX_STEP_ONNX)" ]; then \
		cd $(OPENPI_DIR) && $(UV) run python -m openpi.export.pi05_onnx \
			--config-name $(PI_CONFIG) \
			--checkpoint $(PI_CHECKPOINT) \
			--output-dir $(abspath $(PI_EXPORT_DIR)) \
			--device $(PI_EXPORT_DEVICE) \
			--dtype $(PI_EXPORT_DTYPE) \
			--opset $(PI_EXPORT_OPSET); \
	fi
	@mkdir -p $(dir $@)
	@touch $@

$(FASTWAM_EXPORT_STAMP): FORCE
	@if [ ! -f "$(VAE_IMAGE_ENCODER_ONNX)" ] || [ ! -f "$(VIDEO_PREFILL_ONNX)" ] || [ ! -f "$(ACTION_STEP_ONNX)" ]; then \
		cd $(FASTWAM_DIR) && $(PYTHON) -m fastwam.export.trt_onnx \
			--task $(FASTWAM_TASK) \
			--checkpoint $(FASTWAM_CHECKPOINT) \
			--dataset-stats $(FASTWAM_DATASET_STATS) \
			--output-dir $(abspath $(FASTWAM_EXPORT_DIR)) \
			--device $(FASTWAM_EXPORT_DEVICE) \
			--mixed-precision $(FASTWAM_MIXED_PRECISION) \
			--opset $(FASTWAM_EXPORT_OPSET); \
	fi
	@mkdir -p $(dir $@)
	@touch $@

$(PREFIX_EMBED_ENGINE): $(PREFIX_EMBED_ONNX) | $(PI_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

$(PREFIX_LM_ENGINE): $(PREFIX_LM_ONNX) | $(PI_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

$(SUFFIX_STEP_ENGINE): $(SUFFIX_STEP_ONNX) | $(PI_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

$(VAE_IMAGE_ENCODER_ENGINE): $(VAE_IMAGE_ENCODER_ONNX) | $(FASTWAM_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

$(VIDEO_PREFILL_ENGINE): $(VIDEO_PREFILL_ONNX) | $(FASTWAM_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

$(ACTION_STEP_ENGINE): $(ACTION_STEP_ONNX) | $(FASTWAM_ENGINE_DIR)
	$(TRTEXEC) --onnx=$< --saveEngine=$@ $(TRT_FLAGS)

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
	@echo "  make onnx_pi05        Convert a PI0.5 checkpoint into split ONNX files"
	@echo "  make export_fastwam   Convert a FastWAM checkpoint into split ONNX files"
	@echo "  make engines_pi05     Convert PI0.5 ONNX files into TensorRT engines"
	@echo "  make engines_fastwam  Convert FastWAM ONNX files into TensorRT engines"
	@echo "  make test         Build and run tests"
	@echo "  make clean        Remove build directory"
	@echo ""
	@echo "Config variables:"
	@echo "  OPENPI_DIR=$(OPENPI_DIR)"
	@echo "  PI_CONFIG=$(PI_CONFIG)"
	@echo "  PI_CHECKPOINT=$(PI_CHECKPOINT)"
	@echo "  PI_EXPORT_DIR=$(PI_EXPORT_DIR)"
	@echo "  PI_ONNX_DIR=$(PI_ONNX_DIR)"
	@echo "  PI_ENGINE_DIR=$(PI_ENGINE_DIR)"
	@echo "  FASTWAM_DIR=$(FASTWAM_DIR)"
	@echo "  FASTWAM_TASK=$(FASTWAM_TASK)"
	@echo "  FASTWAM_CHECKPOINT=$(FASTWAM_CHECKPOINT)"
	@echo "  FASTWAM_DATASET_STATS=$(FASTWAM_DATASET_STATS)"
	@echo "  FASTWAM_EXPORT_DIR=$(FASTWAM_EXPORT_DIR)"
	@echo "  FASTWAM_ONNX_DIR=$(FASTWAM_ONNX_DIR)"
	@echo "  FASTWAM_ENGINE_DIR=$(FASTWAM_ENGINE_DIR)"
	@echo "  TRTEXEC=$(TRTEXEC)"
	@echo "  TRT_FLAGS=$(TRT_FLAGS)"
	@echo "  UV=$(UV)"
	@echo "  PYTHON=$(PYTHON)"
