#!/usr/bin/env bash
set -euo pipefail

run_fold() {
    local tag="$1"
    local model="$2"
    local ckpt="$3"
    local fold="$4"
    local run_name="ppa_sft_${tag}_r16_fold${fold}"
    local out="runs/${run_name}"

    if [[ -f "${out}/results.csv" ]]; then
    echo "[skip] ${out}/results.csv already exists"
    return 0
    fi

    echo "=== [$(date '+%F %T')] START ${tag} fold=${fold} ==="
    MODEL="${model}" CHECKPOINT="${ckpt}" FOLD="${fold}" \
    IGNORE_SEEN=1 LORA_R=16 LORA_ALPHA=32 GRAD_ACCUM=8 \
    OUTPUT_DIR="runs" ./run_ppa_sft.sh \
    --run-name "${run_name}" \
    --eval-every 94
}

# 1. Qwen 3-stage (switch 1..4 to 0..4 if existing fold 0 used different settings/splits)
for f in 0 1 2 3 4; do
    run_fold "qwen_3st" "qwen2.5-coder-7b" "runs/curriculum_3st_1ep_qwen/final" "$f"
done

# 2. Qwen pretrained
for f in 0 1 2 3 4; do
    run_fold "qwen_pre" "qwen2.5-coder-7b" "" "$f"
done

# 3. Dream 3-stage (change 0..4 to 1..4 only if existing Dream fold 0 matches 3st/r16/ignore_seen)
for f in 0 1 2 3 4; do
    run_fold "dream_3st" "dream-coder-7b-base" "runs/curriculum_3st_1ep_dream/final" "$f"
done

# 4. Dream pretrained
for f in 0 1 2 3 4; do
    run_fold "dream_pre" "dream-coder-7b-base" "" "$f"
done

echo "=== [$(date '+%F %T')] ALL DONE ==="