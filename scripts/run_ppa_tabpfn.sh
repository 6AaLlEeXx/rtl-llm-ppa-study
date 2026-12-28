#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    if [[ -f ".venv/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source ".venv/bin/activate"
    else
        echo "[ERROR] .venv/bin/activate not found in ${SCRIPT_DIR}" >&2
        exit 1
    fi
fi

DATA_DIR="${DATA_DIR:-data/circuitNetv3}"
LEAKAGE_DIR="${LEAKAGE_DIR:-embeddings/leakage/circuitNetv3__default}"
OUT_DIR="${OUT_DIR:-embeddings/ppa_tabpfn}"
N_COMPONENTS="${N_COMPONENTS:-128}"
REDUCER="${REDUCER:-pca}"
TARGET_SPACE="${TARGET_SPACE:-both}"
DEVICE="${DEVICE:-auto}"

[[ -e "${DATA_DIR}" && -d "${DATA_DIR}/dataset/Final" ]] || {
    echo "[ERROR] Invalid CircuitNet folder: ${DATA_DIR}" >&2
    exit 1
}
[[ -d "${LEAKAGE_DIR}" && -f "${LEAKAGE_DIR}/report.json" && -f "${LEAKAGE_DIR}/dedup.csv" ]] || {
    echo "[ERROR] Missing leakage files in: ${LEAKAGE_DIR}" >&2
    exit 1
}

python -c "import tabpfn" >/dev/null 2>&1 || {
    echo "[ERROR] 'tabpfn' is not installed in ${VIRTUAL_ENV:-current python}." >&2
    echo "        Install it with: pip install tabpfn" >&2
    exit 1
}

mkdir -p logs "${OUT_DIR}"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/ppa_tabpfn_${REDUCER}${N_COMPONENTS}_${TARGET_SPACE}_${TS}.log"

echo "=== Running TabPFN CircuitNet 5-Fold Evaluation ==="
echo "  Data dir     : ${DATA_DIR}"
echo "  Leakage dir  : ${LEAKAGE_DIR}"
echo "  Reducer      : ${REDUCER} (n_components=${N_COMPONENTS})"
echo "  Target space : ${TARGET_SPACE}"
echo "  Device       : ${DEVICE}"
echo "  Output dir   : ${OUT_DIR}"
echo "  Log          : ${LOG_FILE}"

python -m mlops.eval.ppa_tabpfn \
    --data-dir "${DATA_DIR}" \
    --leakage-dir "${LEAKAGE_DIR}" \
    --reducer "${REDUCER}" \
    --n-components "${N_COMPONENTS}" \
    --target-space "${TARGET_SPACE}" \
    --device "${DEVICE}" \
    --out-dir "${OUT_DIR}" \
    "$@" 2>&1 | tee "${LOG_FILE}"
