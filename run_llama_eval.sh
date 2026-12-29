#!/usr/bin/env bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAIN_PID="${TRAIN_PID:-}"
CONFIG="${CONFIG:-mlops/configs/llada_instruct.json}"
VARIANTS="${VARIANTS:-01,07,17,23,30,31}"
DATA_DIR="${DATA_DIR:-data/circuitNetv3}"
LLAMA_RUNS="${LLAMA_RUNS:-runs}"
FINAL_CKPT="$LLAMA_RUNS/llada-instruct-lora-llama3/final"
OUT_ROOT="${OUT_ROOT:-embeddings/experiments/circuitnet_dedup0.8}"
COMMON_ARGS="--model llama --dataset circuitnet --data-dir $DATA_DIR --dedup --variants $VARIANTS"

if [ -n "$TRAIN_PID" ] && ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    echo "[ОШИБКА] Процесс PID=$TRAIN_PID не найден! Проверь номер PID."; exit 1
fi
if [ ! -f "$CONFIG" ]; then
    echo "[ОШИБКА] Не найден конфиг: $(pwd)/$CONFIG"; exit 1
fi
if [ ! -d "$DATA_DIR" ]; then
    echo "[ОШИБКА] Не найдена папка датасета: $(pwd)/$DATA_DIR"; exit 1
fi

if [ -n "$TRAIN_PID" ]; then
    echo "[$(date '+%H:%M:%S')] Жду завершения обучения LLaMA (PID=$TRAIN_PID)..."
    while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 30; done
    echo "[$(date '+%H:%M:%S')] Обучение завершилось! Жду 20 сек освобождения VRAM..."
    sleep 20
fi

run_ckpt () {   # $1 = weights folder, $2 = result folder name
    echo "=== [$(date '+%H:%M:%S')] Запуск: $2 ==="
    python cli.py experiments no_reasoning "$CONFIG" output_dir="$LLAMA_RUNS" \
        --checkpoint "$1" --out "$OUT_ROOT/$2/no_reasoning" $COMMON_ARGS \
        || echo "[!] Ошибка на $2, иду дальше..."
}

if [ -d "$FINAL_CKPT" ]; then
    run_ckpt "$FINAL_CKPT" "llada-instruct-lora-llama3_final"
else
    echo "[!] Папка $FINAL_CKPT не найдена. Пропускаю final."
fi

for STEP in 000500 001000 001500 002000 002500 003000 003500; do
    CKPT_PATH="ckpt/llama/step_${STEP}"
    if [ -d "$CKPT_PATH" ]; then
        run_ckpt "$CKPT_PATH" "llada-instruct-lora-llama3_step_${STEP}"
    else
        echo "[!] Пропускаю $CKPT_PATH (папка не найдена)"
    fi
done

echo "=== [$(date '+%H:%M:%S')] Запуск: PRETRAINED (0% данных) ==="
python cli.py experiments no_reasoning "$CONFIG" --pretrained $COMMON_ARGS \
    || echo "[!] Ошибка на PRETRAINED (проверь флаги/пути)"

echo "=== [$(date '+%H:%M:%S')] ОЧЕРЕДЬ ЗАВЕРШЕНА! ==="
