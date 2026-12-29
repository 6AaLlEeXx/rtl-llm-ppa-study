#!/usr/bin/env bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIG="${CONFIG:-mlops/configs/llada_instruct.json}"
VARIANTS="${VARIANTS:-01,07,17,23,30,31}"
DATA_DIR="${DATA_DIR:-data/circuitNetv3}"
LLADA_RUNS="${LLADA_RUNS:-runs}"
RUN_NAME="${RUN_NAME:-llada-instruct-lora}"
CKPT_DIR="$LLADA_RUNS/$RUN_NAME/checkpoints"
OUT_ROOT="${OUT_ROOT:-embeddings/experiments/circuitnet_dedup0.8}"
COMMON_ARGS="--dataset circuitnet --data-dir $DATA_DIR --dedup --variants $VARIANTS"

# Проверка путей
if [ ! -f "$CONFIG" ]; then
    echo "[ОШИБКА] Не найден конфиг: $(pwd)/$CONFIG"; exit 1
fi
if [ ! -d "$DATA_DIR" ]; then
    echo "[ОШИБКА] Не найдена папка датасета: $(pwd)/$DATA_DIR"; exit 1
fi
if [ ! -d "$CKPT_DIR" ]; then
    echo "[ОШИБКА] Не найдена папка чекпоинтов: $(pwd)/$CKPT_DIR"; exit 1
fi

# Собираем все существующие step_* по порядку
shopt -s nullglob
CKPTS=("$CKPT_DIR"/step_*)
shopt -u nullglob

if [ ${#CKPTS[@]} -eq 0 ]; then
    echo "[ОШИБКА] В $CKPT_DIR нет ни одной папки step_*"; exit 1
fi

echo "[$(date '+%H:%M:%S')] Найдено чекпоинтов: ${#CKPTS[@]}"
for CKPT_PATH in "${CKPTS[@]}"; do
    STEP_NAME=$(basename "$CKPT_PATH")
    echo "=== [$(date '+%H:%M:%S')] Запуск: ${RUN_NAME}_${STEP_NAME} ==="
    python cli.py experiments no_reasoning "$CONFIG" output_dir="$LLADA_RUNS" \
        --checkpoint "$CKPT_PATH" \
        --out "$OUT_ROOT/${RUN_NAME}_${STEP_NAME}/no_reasoning" \
        $COMMON_ARGS \
        || echo "[!] Ошибка на ${STEP_NAME}, иду дальше..."
done

echo "=== [$(date '+%H:%M:%S')] ВСЕ ПРОМЕЖУТОЧНЫЕ ЧЕКПОИНТЫ LLADA ГОТОВЫ! ==="