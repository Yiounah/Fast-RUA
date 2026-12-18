#!/usr/bin/env bash
# Run one LIBERO episode with Fast-RUA-4B-SFT and SAM3 sharing one GPU.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$ROOT"

export MODEL_PATH=${MODEL_PATH:-$ROOT/models/Fast-RUA-4B-SFT}
export SAM3_CHECKPOINT_PATH=${SAM3_CHECKPOINT_PATH:-$ROOT/models/SAM3/sam3.pt}
export RUA_HARNESS_PYTHON=${RUA_HARNESS_PYTHON:-$ROOT/.venvs/harness/bin/python}
export SAM3_PYTHON=${SAM3_PYTHON:-$RUA_HARNESS_PYTHON}
export PYTHON_BIN=${PYTHON_BIN:-$ROOT/.venvs/vllm/bin/python}
export RUA_HARNESS_LIBERO_PYTHON=${RUA_HARNESS_LIBERO_PYTHON:-$ROOT/.venvs/bench-libero/bin/python}
export RUA_HARNESS_LIBERO_ENV=${RUA_HARNESS_LIBERO_ENV:-$ROOT/work/libero/env.sh}

for path in "$MODEL_PATH/config.json" "$SAM3_CHECKPOINT_PATH" "$RUA_HARNESS_LIBERO_ENV"; do
    [[ -r "$path" ]] || { echo "Missing file: $path" >&2; exit 1; }
done
for py in "$RUA_HARNESS_PYTHON" "$PYTHON_BIN" "$SAM3_PYTHON" "$RUA_HARNESS_LIBERO_PYTHON"; do
    [[ -x "$py" ]] || { echo "Missing Python: $py" >&2; exit 1; }
done

export SERVED_NAME=fast-rua-4b-sft SPEC_METHOD=none ENABLE_THINKING=false
export VLLM_GPUS=${GPU:-0} SIM_GPUS=${GPU:-0} SAM3_GPU=${GPU:-0} EGL=${GPU:-0}
export TP_SIZE=1 MAX_NUM_SEQS=1 GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.50}
export TEMPERATURE=${TEMPERATURE:-0} TOP_P=${TOP_P:-1}
export TASK=${TASK:-libero_spatial_t0} SEED=${SEED:-0}
export OUT_DIR=${OUT_DIR:-$ROOT/runs/libero-4b/${TASK}_s${SEED}_$(date +%Y%m%d_%H%M%S)}
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
echo "Output directory: $OUT_DIR"
exec bash "$ROOT/examples/eval/eval_libero.sh" "$@"
