#!/usr/bin/env bash
# run_review_experiments.sh
# Generates synthetic reviews for all model × data_type × split combinations.
# Run from the project root:
#   bash commands/run_review_experiments.sh

set -euo pipefail

DATASET="hummus"
OUTPUT_DIR="reviews"
MAX_TOKENS=300
MAX_THINKING_TOKENS=150
RECIPES_CSV="../PhaseAPI/raw_hummus/pp_recipes.csv"
PYTHON=".venv/bin/python"

# ── GPU assignment ────────────────────────────────────────────────────────────
# Override these to redirect experiments to different physical GPUs.
# GPU_SMALL : single GPU for Llama 3.1 8B (bfloat16, ~16 GB)
# GPU_LARGE : single GPU for Qwen/DeepSeek 32B (int8, ~32 GB)
GPU_SMALL="${GPU_SMALL:-1}"
GPU_LARGE="${GPU_LARGE:-1}"

# The system CUDA toolkit (12.0) is older than the PyTorch cu121 wheels expect.
# Prepend the venv-bundled nvJitLink so its version (12.1) is loaded instead of
# the system's, avoiding an "undefined symbol: __nvJitLinkAddData_12_1" error.
NVJITLINK_LIB=".venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib"
export LD_LIBRARY_PATH="${NVJITLINK_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# ── Helper ────────────────────────────────────────────────────────────────────

# run_experiment MODEL DATA_TYPE SPLIT GPU [EXTRA_FLAGS]
#   GPU          : comma-separated GPU IDs visible to the process (e.g. "0" or "0,1")
#   EXTRA_FLAGS  : optional extra args forwarded to generate_reviews.py
run_experiment() {
    local model=$1
    local data_type=$2
    local split=$3
    local gpu=$4
    local extra_flags="${5:-}"

    echo ""
    echo "======================================================================"
    echo "  Model: ${model}  |  Data: ${data_type}  |  Split: ${split}  |  GPU: ${gpu}"
    echo "======================================================================"

    export CUDA_VISIBLE_DEVICES="${gpu}"

    ${PYTHON} generate_reviews.py \
        --dataset    "${DATASET}"    \
        --split      "${split}"      \
        --data_type  "${data_type}"  \
        --model      "${model}"      \
        --gpu        "${gpu}"        \
        --recipes_csv "${RECIPES_CSV}" \
        --output_dir "${OUTPUT_DIR}" \
        --max_new_tokens ${MAX_TOKENS} \
        ${extra_flags}
}

# ── Experiments ───────────────────────────────────────────────────────────────
# Llama 3.1 8B — bfloat16, single A6000 (~16 GB)

for data_type in nofilter threshold; do
    for split in cal test; do
        run_experiment llama "${data_type}" "${split}" "${GPU_SMALL}"
    done
done

# Qwen 2.5 32B — int8, single A6000 (~32 GB)

for data_type in nofilter threshold; do
    for split in cal test; do
        run_experiment qwen "${data_type}" "${split}" "${GPU_LARGE}" "--load_in_8bit"
    done
done

# DeepSeek-R1-Distill-Qwen 32B — int8, single A6000 (~32 GB)

for data_type in nofilter threshold; do
    for split in cal test; do
        run_experiment deepseek "${data_type}" "${split}" "${GPU_LARGE}" "--load_in_8bit" --thinking_budget ${MAX_THINKING_TOKENS}
    done
done

echo ""
echo "All experiments complete."
echo "Results are in: ${OUTPUT_DIR}/<model>/<data_type>/<split>_reviews.jsonl"
