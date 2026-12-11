#!/usr/bin/env bash
# Qwen4-35B-A3B on this laptop (RTX 2070 Max-Q 8 GB, 31 GB RAM), end to end, in one command:
#
#   scripts/qwen4/run_qwen4.sh            # everything; commits the results (no push)
#   scripts/qwen4/run_qwen4.sh --push     # ... and pushes them
#
#   1. setup      .venv-qwen4 (transformers 5.26 + AirLLM) and .venv-litert (Google LiteRT-LM
#                 + NVIDIA TensorRT-RTX plugin); a few GB of wheels
#   2. self-test  tiny random Qwen4 through the adapter + splitter, checked against transformers
#                 (minutes, ~25 MB of tokenizer/config downloads)
#   3. LiteRT-LM  litert-community/Qwen4-35B-A3B (29.4 GB): CPU, GPU (WebGPU) and TensorRT-RTX
#                 backends, then the .litertlm and its caches are deleted
#   4. AirLLM     Qwen/Qwen4-35B-A3B (114 GB bf16): n-gram table -> 41 GB mmap, layers -> ~20 GB
#                 NF4 split, one layer at a time; benchmark with the tuned config (NF4 on weight
#                 matrices, no per-layer gc, 16 new tokens) like the other 26-27B models
#   5. report     results tables, README tables, charts, LinkedIn article draft; git commit
#
# Resumable: rerun after a crash or a dropped connection. Finished backends / runs are skipped,
# the split continues where it stopped, partially downloaded shards resume.
#
# Options:
#   --only litert|airllm|llamacpp|report   run one phase (plus setup)
#   --skip-selftest               skip step 2
#   --keep                        keep the 29 GB .litertlm and the 61 GB AirLLM split afterwards
#   --push                        git push after committing
#   --no-commit                   leave the results uncommitted
#   --ignore-busy-gpu             run even if other programs hold GPU memory (they will likely
#                                 make the GPU runs fail for lack of VRAM)
#   --wait-gpu                    instead of stopping, wait until the GPU is free (checks every minute)
#
# GPU: the GPU phases need the whole 8 GB. If another program holds more than 256 MiB of GPU
# memory, the script stops (or with --wait-gpu waits) before setup and before each GPU phase.
# Disk: needs >= 75 GB free. With >= ~145 GB free the decoder shards are downloaded and split
# locally (fastest); with less they are read straight from the Hub with parallel range requests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
ONLY=all; SELFTEST=1; KEEP=0; PUSH=0; COMMIT=1; IGNORE_BUSY_GPU=0; WAIT_GPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --skip-selftest) SELFTEST=0; shift ;;
    --keep) KEEP=1; shift ;;
    --push) PUSH=1; shift ;;
    --no-commit) COMMIT=0; shift ;;
    --ignore-busy-gpu) IGNORE_BUSY_GPU=1; shift ;;
    --wait-gpu) WAIT_GPU=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done

mkdir -p logs
LOG="logs/qwen4_run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

# Stop if other programs hold GPU memory: AirLLM and the LiteRT-LM GPU backends need the whole card.
# The desktop (Xorg, gnome-shell, remote desktop) keeps a few MB, below the 256 MiB threshold.
check_gpu_free() {
  [[ $IGNORE_BUSY_GPU == 1 ]] && return 0
  local busy pid mib waited=0
  while true; do
    busy="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
            | awk -F', *' '$2 >= 256 {print $1, $2}')"
    if [[ -z "$busy" ]]; then
      if (( waited > 0 )); then echo "GPU: free after waiting $((waited / 60)) min"
      else echo "GPU: no other program holds GPU memory"; fi
      return 0
    fi
    if (( waited == 0 )); then
      echo
      echo "Other programs are using the GPU (Qwen4 needs all of its memory):"
      while read -r pid mib; do
        echo "  PID $pid, $mib MiB: $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-140 || echo '?')"
      done <<< "$busy"
      if [[ $WAIT_GPU != 1 ]]; then
        echo "STOP. Stop them (e.g. kill <PID>) and rerun the same command; finished parts are skipped."
        echo "Or add --wait-gpu to wait until they are gone, or --ignore-busy-gpu to run anyway"
        echo "(the GPU runs will then likely fail for lack of memory)."
        exit 1
      fi
      echo "Waiting until they are gone (--wait-gpu), checking every minute ..."
    elif (( waited % 1800 == 0 )); then
      echo "$(date +%H:%M) still waiting for the GPU ($((waited / 60)) min): $(echo $busy | tr '\n' ' ')"
    fi
    sleep 60
    waited=$((waited + 60))
  done
}

WORK="${AIRLLM_WORK:-$HOME/airllm-work}"
export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0   # no hf_xet chunk cache: the disk is needed for the split
export PYTHONUNBUFFERED=1

step "GPU and disk"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found"; exit 1; }
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
SHORT="$(echo "$GPU_NAME" | sed -e 's/NVIDIA//; s/GeForce//; s/with Max-Q Design//; s/Laptop GPU//' | tr -cd '[:alnum:]' | tr '[:upper:]' '[:lower:]')"
TAG="${BENCH_HOST_TAG:-local-$SHORT}"
LITERT_DIR="results/litert-$SHORT"
export BENCH_HOST_TAG="$TAG"
mkdir -p "$WORK"
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')
echo "results: results/$TAG (AirLLM), $LITERT_DIR (LiteRT-LM) | work dir $WORK: ${FREE_GB} GB free | log $LOG"
# a .litertlm left by an interrupted run is reused, then deleted after the LiteRT-LM phase: count it as free
RECLAIM_GB=0
if [[ $KEEP == 0 ]]; then
  RECLAIM_GB=$( { du -BG -c "$WORK"/litert/*.litertlm 2>/dev/null || true; } | tail -1 | tr -dc '0-9')
  RECLAIM_GB=${RECLAIM_GB:-0}
  if (( RECLAIM_GB > 0 )); then echo "+ ${RECLAIM_GB} GB of .litertlm from an earlier run, deleted after the LiteRT-LM phase"; fi
fi
if (( FREE_GB + RECLAIM_GB < 75 )); then
  echo "need >= 75 GB free in $WORK (n-gram table 41 GB + split ~20 GB + LiteRT caches); free some space first"
  exit 1
fi
[[ $ONLY == report ]] || check_gpu_free

step "Setup: Python environments"
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[[ -x .venv-qwen4/bin/python ]] || uv venv .venv-qwen4 --python 3.12
uv pip install -q -p .venv-qwen4/bin/python -r requirements-qwen4.txt
[[ -x .venv-litert/bin/python ]] || uv venv .venv-litert --python 3.12
uv pip install -q -p .venv-litert/bin/python -r requirements-litert.txt || {
  echo "WARNING: full LiteRT install failed (NVIDIA plugin?); installing without it (npu backend will be skipped)"
  grep -v nvidia-nightly requirements-litert.txt | uv pip install -q -p .venv-litert/bin/python -r /dev/stdin
}
[[ -x .venv/bin/python ]] || { uv venv .venv --python 3.12; uv pip install -q -p .venv/bin/python -r requirements.txt matplotlib; }
.venv-qwen4/bin/python -c "import torch, transformers, airllm; print('qwen4 env: torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
.venv-litert/bin/litert-lm --version || true

if [[ $SELFTEST == 1 && ( $ONLY == all || $ONLY == airllm ) ]]; then
  step "Self-test: tiny random Qwen4 (adapter + splitter vs transformers)"
  .venv-qwen4/bin/python bench/selftest_qwen4.py
fi

done_ok() { [[ -f "$1" ]] && .venv-qwen4/bin/python -c "import json,sys; sys.exit(json.load(open('$1')).get('status')!='ok')"; }

if [[ $ONLY == all || $ONLY == litert ]]; then
  step "LiteRT-LM: litert-community/Qwen4-35B-A3B on CPU / GPU / TensorRT-RTX"
  check_gpu_free
  ARGS=(--backends cpu,gpu,npu --out-dir "$LITERT_DIR" --model-dir "$WORK/litert")
  [[ $KEEP == 1 ]] || ARGS+=(--delete-model)
  .venv-litert/bin/python bench/run_litert.py "${ARGS[@]}" || echo "some LiteRT-LM backends failed (recorded in $LITERT_DIR)"
fi

if [[ $ONLY == all || $ONLY == airllm ]]; then
  step "AirLLM: Qwen/Qwen4-35B-A3B, NF4 on weight matrices, no per-layer gc, 16 tokens"
  OUT="results/$TAG/Qwen4-35B-A3B__4bit-2d__nogc.json"
  if done_ok "$OUT"; then
    echo "already done: $OUT"
  else
    check_gpu_free
    .venv-qwen4/bin/python bench/run_bench.py --model Qwen4-35B-A3B --compression 4bit-2d --no-gc \
      --max-new-tokens 16 --stream-split auto --work-dir "$WORK" --out-dir "results/$TAG" \
      || echo "AirLLM run failed (recorded in $OUT)"
  fi
  if [[ $KEEP == 0 ]] && done_ok "$OUT"; then
    du -sh "$WORK/layers/Qwen4-35B-A3B-2d" 2>/dev/null || true
    rm -rf "$WORK/layers/Qwen4-35B-A3B-2d"
    echo "deleted the AirLLM split (use --keep to keep it)"
  fi
fi

if [[ $ONLY == all || $ONLY == llamacpp ]]; then
  step "llama.cpp: ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M, attention on the GPU, experts in RAM"
  check_gpu_free
  # scripts/qwen4/llamacpp.sh: builds llama.cpp (CUDA) if needed, downloads the GGUF, benchmarks, deletes it
  bash scripts/qwen4/llamacpp.sh "$WORK" "results/llamacpp-$SHORT" "$KEEP" || echo "llama.cpp run failed (see the log)"
fi

step "Report: tables, charts, article draft"
.venv/bin/python scripts/report.py --readme
.venv/bin/python scripts/plot_gpus.py || true
.venv/bin/python article/qwen4/make_article.py || true
for f in "$LITERT_DIR"/*.json "results/$TAG"/Qwen4*.json; do
  [[ -f "$f" ]] && .venv-qwen4/bin/python -c "
import json; r=json.load(open('$f')); s=r.get('runs',{}); x=s.get('single') or s.get('warm') or {}
print(f\"{r['model']:15s} {r.get('backend', r.get('compression')):8s} {r['status']:6s} decode {x.get('decode_tok_per_s')} tok/s | ttft {x.get('ttft_s')} s | {(r.get('error') or (x.get('text') or ''))[:90]!r}\")"
done

if [[ $COMMIT == 1 ]]; then
  step "git commit"
  ADD=()  # only paths that exist: one missing pathspec makes git add stage nothing
  for p in "$LITERT_DIR" "results/llamacpp-$SHORT" "results/$TAG" results/SUMMARY.md README.md article/qwen4 results/*.png; do
    [[ -e "$p" ]] && ADD+=("$p")
  done
  git add "${ADD[@]}" || true
  git commit -m "Results: Qwen4-35B-A3B on $GPU_NAME (AirLLM tuned + LiteRT-LM)" || echo "nothing to commit"
  if [[ $PUSH == 1 ]]; then git pull --rebase --autostash && git push; fi
fi
step "done (log: $LOG)"
