#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ ! -f ".venv/bin/activate" ]]; then
    echo "[error] Virtualenv not found at ${SCRIPT_DIR}/.venv/bin/activate" >&2
    exit 1
fi
if [[ "${VIRTUAL_ENV:-}" != "${SCRIPT_DIR}/.venv" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.venv/bin/activate"
fi

# Split flags (mutually exclusive):
#   IGNORE_SEEN=1 ./run_ppa_sft.sh      -> passes --ignore-seen (splits all 1,247 designs across 5 folds; matches dataset.ignore_seen=true)
#   CLEAN_TRAIN_ONLY=1 ./run_ppa_sft.sh -> passes --clean-train-only (excludes DeepRTL-seen designs from train as well)
#   Extra CLI flags (e.g. --ignore-seen, --max-steps 20) can also be appended directly after ./run_ppa_sft.sh.
MODEL="${MODEL:-dream-coder-7b-base}"
CHECKPOINT="${CHECKPOINT:-}"
DATA_DIR="${DATA_DIR:-data/circuitNetv3}"
LEAKAGE_DIR="${LEAKAGE_DIR:-embeddings/leakage/circuitNetv3__default}"
TARGETS="${TARGETS:-n_cells,power_total,max_at,tns}"
IGNORE_SEEN="${IGNORE_SEEN:-0}"
CLEAN_TRAIN_ONLY="${CLEAN_TRAIN_ONLY:-0}"

LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
HEAD_HIDDEN="${HEAD_HIDDEN:-256}"
HEAD_DROPOUT="${HEAD_DROPOUT:-0.1}"
LOSS="${LOSS:-huber}"
LR="${LR:-5e-5}"
HEAD_LR="${HEAD_LR:-2e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
EPOCHS="${EPOCHS:-10}"
FOLD="${FOLD:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-runs}"

[[ -e "${DATA_DIR}" && -d "${DATA_DIR}/dataset/Final" ]] || {
    echo "[error] Invalid CircuitNet directory: ${DATA_DIR} (expected dataset/Final)" >&2
    exit 1
}
[[ -d "${LEAKAGE_DIR}" && -f "${LEAKAGE_DIR}/report.json" && -f "${LEAKAGE_DIR}/dedup.csv" ]] || {
    echo "[error] Missing leakage files in: ${LEAKAGE_DIR}" >&2
    exit 1
}

MODEL_ARGS=(--model "${MODEL}")
if [[ -n "${CHECKPOINT}" ]]; then
    [[ -d "${CHECKPOINT}" ]] || {
        echo "[error] Checkpoint directory not found: ${CHECKPOINT}" >&2
        exit 1
    }
    MODEL_ARGS+=(--checkpoint "${CHECKPOINT}")
else
    MODEL_ARGS+=(--pretrained)
fi

SPLIT_ARGS=()
is_true() { [[ "$1" == "1" || "${1,,}" == "true" ]]; }
if is_true "${IGNORE_SEEN}" && is_true "${CLEAN_TRAIN_ONLY}"; then
    echo "[error] IGNORE_SEEN and CLEAN_TRAIN_ONLY are mutually exclusive" >&2
    exit 1
fi
if is_true "${IGNORE_SEEN}"; then
    SPLIT_ARGS+=(--ignore-seen)
elif is_true "${CLEAN_TRAIN_ONLY}"; then
    SPLIT_ARGS+=(--clean-train-only)
fi

mkdir -p logs "${OUTPUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
TAG="$(printf '%s' "${MODEL}" | tr '/:' '__')"
LOG_FILE="logs/ppa_sft_${TAG}_r${LORA_R}_fold${FOLD}_${TS}.log"

echo "=== PPA Supervised Fine-Tuning ==="
echo "  Model      : ${MODEL}"
echo "  Checkpoint : ${CHECKPOINT:-<pretrained base>}"
echo "  Data dir   : ${DATA_DIR}"
echo "  Leakage    : ${LEAKAGE_DIR}"
echo "  Split mode : ignore_seen=${IGNORE_SEEN}, clean_train_only=${CLEAN_TRAIN_ONLY}, fold=${FOLD}"
echo "  Targets    : ${TARGETS}"
echo "  LoRA       : r=${LORA_R}, alpha=${LORA_ALPHA}, dropout=${LORA_DROPOUT}"
echo "  Optim      : loss=${LOSS}, lr=${LR}, head_lr=${HEAD_LR}, wd=${WEIGHT_DECAY}, accum=${GRAD_ACCUM}, epochs=${EPOCHS}"
echo "  Log        : ${LOG_FILE}"

python -m mlops.training.ppa_sft \
    "${MODEL_ARGS[@]}" \
    --data-dir "${DATA_DIR}" \
    --leakage-dir "${LEAKAGE_DIR}" \
    --targets "${TARGETS}" \
    --lora-r "${LORA_R}" \
    --lora-alpha "${LORA_ALPHA}" \
    --lora-dropout "${LORA_DROPOUT}" \
    --head-hidden "${HEAD_HIDDEN}" \
    --head-dropout "${HEAD_DROPOUT}" \
    --loss "${LOSS}" \
    --lr "${LR}" \
    --head-lr "${HEAD_LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --grad-accum-steps "${GRAD_ACCUM}" \
    --epochs "${EPOCHS}" \
    --fold "${FOLD}" \
    --output-dir "${OUTPUT_DIR}" \
    "${SPLIT_ARGS[@]}" \
    "$@" 2>&1 | tee "${LOG_FILE}"
