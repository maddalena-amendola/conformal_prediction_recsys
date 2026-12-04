#!/usr/bin/env bash
# Usage: bash run_cp_full.sh
#
# Runs ALL CP methods on the full dataset for every model and condition.
# Models and conditions are hardcoded below.
#
# Logits expected at:
#   ../model_logits/hummus/{model}/full/{condition}/cal_logits.csv
#   ../model_logits/hummus/{model}/full/{condition}/test_logits.csv
#
# Results saved to:
#   ../results/hummus/{model}/full/{predictor}/{condition}/

set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
MODELS=(
    "llama-3.1-8b-instruct"
    "mistral-7b-instruct-v0.3"
    "qwen2.5-32b-instruct"
)

CONDITIONS=(
    "items_list"
    "profiles"
)

N_SIM=30
PREDICTORS_DIR="./"
LVD_DIR="../LVD"

# ── Helpers ───────────────────────────────────────────────────────────────────
log() { echo "[$(date '+%H:%M:%S')] [$$] $*"; }

run_method() {
    local method="$1"
    local script="$2"
    local cal="$3"
    local test="$4"
    local out="$5"
    mkdir -p "$out"
    log "START ${method} → ${out}"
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
    log "START LVD → ${out}"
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

# ── Main loop ─────────────────────────────────────────────────────────────────
total_failed=0

for MODEL in "${MODELS[@]}"; do
    LOGITS_ROOT="../model_logits/hummus/${MODEL}"
    RESULTS_ROOT="../results/hummus/${MODEL}"

    log "######## MODEL: ${MODEL} ########"

    for CONDITION in "${CONDITIONS[@]}"; do
        CAL="${LOGITS_ROOT}/full/${CONDITION}/cal_logits.csv"
        TEST="${LOGITS_ROOT}/full/${CONDITION}/test_logits.csv"
        OUT_BASE="${RESULTS_ROOT}/full"

        log "======== ${MODEL} / ${CONDITION} ========"

        if [[ ! -f "$CAL" || ! -f "$TEST" ]]; then
            log "WARNING: missing logits for ${MODEL}/${CONDITION} — skipping"
            continue
        fi

        failed=0

        run_method "CQR"        "${PREDICTORS_DIR}/CQR.py"         "$CAL" "$TEST" "${OUT_BASE}/CQR/${CONDITION}"        || failed=$((failed+1))
        run_method "CHR"        "${PREDICTORS_DIR}/CHR.py"         "$CAL" "$TEST" "${OUT_BASE}/CHR/${CONDITION}"        || failed=$((failed+1))
        run_method "R2CCP"      "${PREDICTORS_DIR}/R2CCP_pred.py"  "$CAL" "$TEST" "${OUT_BASE}/R2CCP/${CONDITION}"      || failed=$((failed+1))
        #run_method "BoostedCP"  "${PREDICTORS_DIR}/BoostedCP.py"   "$CAL" "$TEST" "${OUT_BASE}/BoostedCP/${CONDITION}"  || failed=$((failed+1))
        run_method "OrdinalAPS" "${PREDICTORS_DIR}/OrdinalAPS.py"  "$CAL" "$TEST" "${OUT_BASE}/OrdinalAPS/${CONDITION}" || failed=$((failed+1))
        run_method "OrdinalRC"  "${PREDICTORS_DIR}/OrdinalRC.py"   "$CAL" "$TEST" "${OUT_BASE}/OrdinalRC/${CONDITION}"  || failed=$((failed+1))
        run_lvd "$CAL" "$TEST" "${OUT_BASE}/LVD/${CONDITION}"                                                           || failed=$((failed+1))

        if [[ $failed -gt 0 ]]; then
            log "WARNING: ${failed} method(s) failed for ${MODEL}/${CONDITION}"
            total_failed=$((total_failed + failed))
        else
            log "======== DONE ${MODEL} / ${CONDITION} ========"
        fi

    done

    log "######## DONE MODEL: ${MODEL} ########"
done

# ── Summary ───────────────────────────────────────────────────────────────────
if [[ $total_failed -gt 0 ]]; then
    log "COMPLETED WITH ${total_failed} TOTAL FAILURE(S)"
    exit 1
fi

log "======== All models and conditions complete ========"
