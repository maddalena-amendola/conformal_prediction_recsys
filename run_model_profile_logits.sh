#!/usr/bin/env bash
# Usage: bash run_model_profile_logits.sh <model_path> [model_short_name]
set -euo pipefail

# Args
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model_path> [model_short_name]"
    echo "  model_path       HuggingFace path or local path, e.g. Qwen/Qwen2.5-32B-Instruct"
    echo "  model_short_name optional short name used in output dirs (default: last path component, lowercased)"
    exit 1
fi

MODEL_PATH="$1"

if [[ $# -ge 2 ]]; then
    MODEL_SHORT="$2"
else
    MODEL_SHORT=$(basename "$MODEL_PATH" | tr '[:upper:]' '[:lower:]')
fi

# Fixed paths
DATA_ROOT="./data/hummus"
RECIPES_PATH="./data/hummus/clean_recipes_df.csv"
PROMPT_ITEMS_LIST="./prompts/hummus/prompt_logits_items_list.txt"
PROMPT_PROFILES="./prompts/hummus/prompt_logits_profiles.txt"
RESULTS_ROOT="./model_logits/hummus/${MODEL_SHORT}"
PROFILES_ROOT="./profiles/hummus/${MODEL_SHORT}"

# Helpers
log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_step() {
    local step="$1"; shift
    log "START  $step"
    if python "$@"; then
        log "OK     $step"
    else
        log "FAILED $step — check output above"
        exit 1
    fi
}

# Collect all valid subsets upfront
subsets=()
for subset_dir in "${DATA_ROOT}"/std_*/; do
    [[ -d "$subset_dir" ]] || continue
    subset_name=$(basename "$subset_dir")
    CAL_PATH="${subset_dir}cal_df.csv"
    TEST_PATH="${subset_dir}test_df.csv"
    HISTORY_PATH="${subset_dir}history_df.csv"
    missing=0
    for f in "$CAL_PATH" "$TEST_PATH" "$HISTORY_PATH"; do
        if [[ ! -f "$f" ]]; then
            log "WARNING: missing $f — skipping subset ${subset_name}"
            missing=1
            break
        fi
    done
    [[ $missing -eq 0 ]] && subsets+=("$subset_name")
done

log "Found ${#subsets[@]} valid subsets: ${subsets[*]}"

# Pass 1 — extract_logits items_list for all subsets
log "======== PASS 1: items_list logits ========"
for subset_name in "${subsets[@]}"; do
    subset_dir="${DATA_ROOT}/${subset_name}/"
    CAL_PATH="${subset_dir}cal_df.csv"
    TEST_PATH="${subset_dir}test_df.csv"
    HISTORY_PATH="${subset_dir}history_df.csv"
    ITEMS_LIST_OUT="${RESULTS_ROOT}/${subset_name}/items_list"
    mkdir -p "$ITEMS_LIST_OUT"

    run_step "extract_logits/items_list [${subset_name}]" \
        extract_logits.py \
        --cal_path      "$CAL_PATH" \
        --test_path     "$TEST_PATH" \
        --recipes_path  "$RECIPES_PATH" \
        --prompt_path   "$PROMPT_ITEMS_LIST" \
        --output_path   "$ITEMS_LIST_OUT" \
        --model_path    "$MODEL_PATH" \
        --history_path  "$HISTORY_PATH" \
        --model_type    auto
done

# Pass 2 — generate_profiles for all subsets
log "======== PASS 2: generate profiles ========"
mkdir -p "$PROFILES_ROOT"
for subset_name in "${subsets[@]}"; do
    subset_dir="${DATA_ROOT}/${subset_name}/"
    HISTORY_PATH="${subset_dir}history_df.csv"
    suffix="${subset_name#std_}"
    PROFILE_FILE="${PROFILES_ROOT}/users_profiles_${suffix}.jsonl"

    run_step "generate_profiles [${subset_name}]" \
        generate_profiles.py \
        --reviews_path  "$HISTORY_PATH" \
        --recipes_path  "$RECIPES_PATH" \
        --output_file   "$PROFILE_FILE" \
        --model_path    "$MODEL_PATH" \
        --model_type    auto
done

# Pass 3 — extract_logits profiles for all subsets
log "======== PASS 3: profiles logits ========"
for subset_name in "${subsets[@]}"; do
    subset_dir="${DATA_ROOT}/${subset_name}/"
    CAL_PATH="${subset_dir}cal_df.csv"
    TEST_PATH="${subset_dir}test_df.csv"
    HISTORY_PATH="${subset_dir}history_df.csv"
    suffix="${subset_name#std_}"
    PROFILE_FILE="${PROFILES_ROOT}/users_profiles_${suffix}.jsonl"
    PROFILES_OUT="${RESULTS_ROOT}/${subset_name}/profiles"
    mkdir -p "$PROFILES_OUT"

    run_step "extract_logits/profiles [${subset_name}]" \
        extract_logits.py \
        --cal_path      "$CAL_PATH" \
        --test_path     "$TEST_PATH" \
        --recipes_path  "$RECIPES_PATH" \
        --prompt_path   "$PROMPT_PROFILES" \
        --output_path   "$PROFILES_OUT" \
        --model_path    "$MODEL_PATH" \
        #--history_path  "$HISTORY_PATH" \
        --profiles_path "$PROFILE_FILE" \
        --model_type    auto
done

log "======== All passes complete. ========"
