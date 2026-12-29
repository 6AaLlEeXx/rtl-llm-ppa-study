#!/bin/bash

# Configuration
BASE_DIR="${BASE_DIR:-embeddings/experiments/circuitnet_dedup0.8}"
YOSYS_CSV="${YOSYS_CSV:-data/yosys_features_2004.csv}"
DEDUP_CSV="${DEDUP_CSV:-embeddings/leakage/circuitNetv3__default/dedup.csv}"
CLEAN_TXT="${CLEAN_TXT:-embeddings/leakage/circuitNetv3__default/clean_dedup.txt}"
BLIND_TXT="${BLIND_TXT:-embeddings/leakage/circuitNetv3__default/strictly_clean_no_rtlcoder.txt}"

# Embedding type (e.g., 01_answer_ppa, 07_all_mean, 30_raw_code_last_token)
# Default to 01_answer_ppa if not provided as the first argument
EMB_TYPE=${1:-"01_answer_ppa"}

echo "Running sweep for embedding type: $EMB_TYPE"

# Temporary directory for the sweep
SWEEP_TMP="sweep_${EMB_TYPE}_$(date +%m%d_%H%M%S)"

echo "Creating temporary sweep directory: $SWEEP_TMP"
mkdir -p "$SWEEP_TMP"

# Loop through experiments and create symlinks with clean names
# We only want llada-instruct-lora-llama3_step_* folders
for exp_path in "$BASE_DIR"/llada-instruct-lora_step_*; do
    # The actual manifest is in no_reasoning/$EMB_TYPE
    TARGET_DIR="$exp_path/no_reasoning/$EMB_TYPE"
    
    if [ -d "$TARGET_DIR" ]; then
        EXP_NAME=$(basename "$exp_path")
        echo "Adding experiment: $EXP_NAME"
        ln -s "$(realpath "$TARGET_DIR")" "$SWEEP_TMP/$EXP_NAME"
    else
        echo "Warning: Target directory not found: $TARGET_DIR"
    fi
done

# Check if we found any experiments
if [ -z "$(ls -A "$SWEEP_TMP")" ]; then
    echo "Error: No experiments found in $BASE_DIR/*/no_reasoning"
    rmdir "$SWEEP_TMP"
    exit 1
fi

echo "--------------------------------------------------------------------------------"
echo "Starting Validation Sweep..."
echo "--------------------------------------------------------------------------------"

python val_best_embedding.py \
    --sweep_dir "$SWEEP_TMP" \
    --yosys_csv "$YOSYS_CSV" \
    --dedup_csv "$DEDUP_CSV" \
    --clean_txt "$CLEAN_TXT" \
    --blind_test_txt "$BLIND_TXT"

# Cleanup symlinks and temporary directory
echo "--------------------------------------------------------------------------------"
echo "Cleaning up..."
rm -rf "$SWEEP_TMP"
echo "Done. Results saved to embedding_sweep_validation.csv"
