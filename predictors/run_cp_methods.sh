#!/usr/bin/env bash
# Usage: bash run_cp_methods.sh <model_path> [max_parallel_subsets]
# Example: bash run_cp_methods.sh Qwen/Qwen2.5-32B-Instruct 4
#
# Runs all CP methods on items_list and profiles logits.
# Subsets run in parallel (one background job per subset).
# Methods within each subset run sequentially (single GPU assumption).
#
# Results saved to:
#   results/hummus/{model}/std_*/{predictor}/items_list/
#   results/hummus/{model}/std_*/{predictor}/profiles/

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model_path> [max_parallel_subsets]"
    echo "  model_path           HuggingFace or local path, e.g. meta-llama/Llama-3.1-8B-Instruct"
    echo "  max_parallel_subsets default: 4 (one per subset)"
    exit 1
fi

MODEL=$(basename "$1" | tr '[:upper:]' '[:lower:]')
MAX_PARALLEL="${2:-4}"
N_SIM=30

# ── Fixed paths ──────────────────────────────────────────────────────────────
LOGITS_ROOT="../model_logits/hummus/${MODEL}"
RESULTS_ROOT="../results/hummus/${MODEL}"
PREDICTORS_DIR="./"
LVD_DIR="../LVD"

# ── Helpers ──────────────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] [$$] $*"; }

run_method() {
    local method="$1"
    local script="$2"
    local cal="$3"
    local test="$4"
    local out="$5"
    mkdir -p "$out"
    log "START ${method}"
    if python "$script" \
            --cal_path    "$cal" \
            --test_path   "$test" \
            --output_path "$out" \
            --n_sim       "$N_SIM"; then
        log "OK    ${method}"
    else
        log "FAILED ${method}"
        return 1
    fi
}

run_lvd() {
    local cal="$1"
    local test="$2"
    local out="$3"
    mkdir -p "$out"
    local abs_cal abs_test abs_out
    abs_cal=$(realpath "$cal")
    abs_test=$(realpath "$test")
    abs_out=$(realpath "$out")
    log "START LVD"
    if (cd "$LVD_DIR" && python LVD.py \
            --cal_path    "$abs_cal" \
            --test_path   "$abs_test" \
            --output_path "$abs_out" \
            --n_sim       "$N_SIM"); then
        log "OK    LVD"
    else
        log "FAILED LVD"
        return 1
    fi
}

# ── Per-subset worker (runs all methods sequentially for one subset) ──────────
run_subset() {
    local subset_dir="$1"
    local subset_name
    subset_name=$(basename "$subset_dir")
    local OUT_BASE="${RESULTS_ROOT}/${subset_name}"

    log "======== START ${subset_name} ========"

    for condition in items_list; do #profiles

        local CAL="${subset_dir}${condition}/cal_logits.csv"
        local TEST="${subset_dir}${condition}/test_logits.csv"

        if [[ ! -f "$CAL" || ! -f "$TEST" ]]; then
            log "WARNING: missing logits for ${subset_name}/${condition} — skipping"
            continue
        fi

        local OUT="${OUT_BASE}"

        log "--- ${subset_name}/${condition} ---"

        #run_method "CQR"       "${PREDICTORS_DIR}/CQR.py"        "$CAL" "$TEST" "${OUT}/CQR/${condition}"
        #run_method "CHR"       "${PREDICTORS_DIR}/CHR.py"        "$CAL" "$TEST" "${OUT}/CHR/${condition}"
        run_method "R2CCP"     "${PREDICTORS_DIR}/R2CCP_pred.py" "$CAL" "$TEST" "${OUT}/R2CCP/${condition}"
        #run_method "BoostedCP" "${PREDICTORS_DIR}/BoostedCP.py"  "$CAL" "$TEST" "${OUT}/BoostedCP/${condition}"
        #run_method "OrdinalAPS" "${PREDICTORS_DIR}/OrdinalAPS.py" "$CAL" "$TEST" "${OUT}/OrdinalAPS/${condition}"
        #run_method "OrdinalRC"  "${PREDICTORS_DIR}/OrdinalRC.py"  "$CAL" "$TEST" "${OUT}/OrdinalRC/${condition}"
        #run_lvd "$CAL" "$TEST" "${OUT}/LVD/${condition}"

    done

    log "======== DONE  ${subset_name} ========"
}

export -f run_subset run_method run_lvd log
export MODEL RESULTS_ROOT PREDICTORS_DIR LVD_DIR N_SIM

# ── Collect valid subsets ─────────────────────────────────────────────────────
subsets=()
for subset_dir in "${LOGITS_ROOT}"/std_*/; do
    [[ -d "$subset_dir" ]] && subsets+=("$subset_dir")
done

if [[ ${#subsets[@]} -eq 0 ]]; then
    echo "No subsets found under ${LOGITS_ROOT}"
    exit 1
fi

log "Found ${#subsets[@]} subsets — running up to ${MAX_PARALLEL} in parallel"
log "Model: ${MODEL}"

# ── Launch subsets in parallel with a concurrency limit ──────────────────────
pids=()
for subset_dir in "${subsets[@]}"; do
    # Wait if we've hit the concurrency limit
    while [[ ${#pids[@]} -ge $MAX_PARALLEL ]]; do
        new_pids=()
        for pid in "${pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                new_pids+=("$pid")
            fi
        done
        pids=("${new_pids[@]}")
        [[ ${#pids[@]} -ge $MAX_PARALLEL ]] && sleep 5
    done

    run_subset "$subset_dir" &
    pids+=($!)
    log "Launched subset $(basename $subset_dir) [pid=$!]"
done

# ── Wait for all remaining jobs ───────────────────────────────────────────────
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        log "A subset job [pid=$pid] failed"
        failed=$((failed + 1))
    fi
done

if [[ $failed -gt 0 ]]; then
    log "COMPLETED WITH ${failed} FAILED SUBSET(S)"
    exit 1
fi

log "======== All subsets complete for model: ${MODEL} ========"