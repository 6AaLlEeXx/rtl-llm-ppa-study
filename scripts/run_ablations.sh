#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_OFFLINE=1

mkdir -p logs runs
MASTER_LOG="logs/overnight_ablations_diffucoder_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

run_sft_if_needed() {
    local run_name="$1"
    local model="$2"
    local ckpt="$3"
    local fold="$4"
    shift 4
    local out="runs/${run_name}"

    if [[ -f "${out}/results.csv" ]]; then
        echo "[skip] ${out}/results.csv already exists"
        return 0
    fi
    if [[ -d "${out}" ]]; then
        echo "[clean] Removing partial/interrupted directory ${out}"
        rm -rf "${out}"
    fi

    echo "=== [$(date '+%F %T')] START ${run_name} (model=${model}, fold=${fold}) ==="
    MODEL="${model}" CHECKPOINT="${ckpt}" FOLD="${fold}" \
    IGNORE_SEEN=1 LORA_R=16 LORA_ALPHA=32 GRAD_ACCUM=8 OUTPUT_DIR="runs" \
    ./run_ppa_sft.sh --run-name "${run_name}" --eval-every 94 "$@"
}

# 1. Fold 0 SFT ablations on dream-coder-7b-base
run_sft_if_needed "ppa_sft_dream_st0_r16_fold0" \
    "dream-coder-7b-base" "runs/curriculum_3st_1ep_dream/checkpoints/step_008000" 0
run_sft_if_needed "ppa_sft_dream_st1_r16_fold0" \
    "dream-coder-7b-base" "runs/curriculum_3st_1ep_dream/checkpoints/step_010250" 0
run_sft_if_needed "ppa_sft_dream_3st_all_mean_r16_fold0" \
    "dream-coder-7b-base" "runs/curriculum_3st_1ep_dream/final" 0 --pooling all_mean
run_sft_if_needed "ppa_sft_dream_3st_code_mean_r16_fold0" \
    "dream-coder-7b-base" "runs/curriculum_3st_1ep_dream/final" 0 --pooling code_mean

# 2. Full 5-fold SFT on diffucoder-7b-base (pretrained)
for f in 0 1 2 3 4; do
    run_sft_if_needed "ppa_sft_diffucoder_pre_r16_fold${f}" \
        "diffucoder-7b-base" "" "${f}"
done

# 3. Extract SFT embeddings for diffucoder_pre (tag inferred -> diffucoder_pre_r16)
echo "=== [$(date '+%F %T')] Extracting SFT embeddings (diffucoder_pre_r16_best) ==="
python -m mlops.eval.extract_sft_embeddings \
    --runs runs/ppa_sft_diffucoder_pre_r16_fold{0..4} \
    --ckpt best

# 4. Run TabPFN (SFT protocol) across all 6 model families + yosys_only
echo "=== [$(date '+%F %T')] Running ppa_tabpfn (SFT protocol, PCA-128) ==="
python -m mlops.eval.ppa_tabpfn \
    --split-protocol sft \
    --feature-modes emb_only yosys_only \
    --reducer pca --n-components 128 \
    --target-space transformed \
    --device cuda \
    --out-dir embeddings/ppa_tabpfn_sft \
    --models \
        qwen_3st_r16_best=embeddings_sft/qwen_3st_r16_best \
        qwen_pre_r16_best=embeddings_sft/qwen_pre_r16_best \
        dream_3st_r16_best=embeddings_sft/dream_3st_r16_best \
        dream_pre_r16_best=embeddings_sft/dream_pre_r16_best \
        diffucoder_3st_r16_best=embeddings_sft/diffucoder_3st_r16_best \
        diffucoder_pre_r16_best=embeddings_sft/diffucoder_pre_r16_best

# 5. Run leak-free late fusion across all 6 models
echo "=== [$(date '+%F %T')] Running late_fusion across all 6 models ==="
python -m mlops.eval.late_fusion \
    --models qwen_3st qwen_pre dream_3st dream_pre diffucoder_3st diffucoder_pre \
    --device cuda

echo "=== [$(date '+%F %T')] ALL OVERNIGHT JOBS COMPLETED ==="
