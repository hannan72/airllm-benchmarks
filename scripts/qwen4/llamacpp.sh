#!/usr/bin/env bash
# llama.cpp phase of run_qwen4.sh: Qwen4-35B-A3B Q4_K_M GGUF, attention on the GPU, MoE experts in RAM.
# Usage: scripts/qwen4/llamacpp.sh WORK_DIR OUT_DIR [KEEP=0|1]
# Installs the pinned llama.cpp CUDA build (b13171) under WORK_DIR/llama.cpp if needed, downloads ggml-org's
# 32.9 GB GGUF, benchmarks two placements (all experts in RAM; --fit), and deletes the GGUF unless KEEP=1.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ARGS=(--work-dir "$1" --out-dir "$2")
[[ "${3:-0}" == 1 ]] && ARGS+=(--keep)
exec .venv-litert/bin/python bench/run_llamacpp.py "${ARGS[@]}"
