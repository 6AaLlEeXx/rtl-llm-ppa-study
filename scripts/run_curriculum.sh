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

TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs runs

CONFIG_FILE="mlops/configs/default.json"
RUN_DREAM="curriculum_3st_1ep_dream"
RUN_QWEN="curriculum_3st_1ep_qwen"
OUT_DIR="runs"

DREAM_DIR="${OUT_DIR}/${RUN_DREAM}"
QWEN_DIR="${OUT_DIR}/${RUN_QWEN}"
DREAM_LOG="logs/curriculum_3st_1ep_dream_${TS}.log"
QWEN_LOG="logs/curriculum_3st_1ep_qwen_${TS}.log"

format_duration() {
    local total_sec="$1"
    local hrs=$(( total_sec / 3600 ))
    local mins=$(( (total_sec % 3600) / 60 ))
    local secs=$(( total_sec % 60 ))
    printf "%02dh %02dm %02ds (%ds)" "${hrs}" "${mins}" "${secs}" "${total_sec}"
}

echo "========================================================================"
echo "[preflight] DeepRTL 3-Stage (1-Epoch) Sequential Curriculum Training"
echo "  Repo      : ${SCRIPT_DIR}"
echo "  Python    : $(command -v python)"
echo "  Timestamp : ${TS}"
echo "  Logs      : ${DREAM_LOG}, ${QWEN_LOG}"
echo "========================================================================"

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "[error] Missing config file: ${CONFIG_FILE}" >&2
    exit 1
fi

if [[ ! -d "data/circuitNetv3" ]]; then
    echo "[error] Missing CircuitNet cross-leak directory: data/circuitNetv3" >&2
    exit 1
fi
echo "[preflight] data/circuitNetv3 -> $(readlink -f data/circuitNetv3)"

for run_dir in "${DREAM_DIR}" "${QWEN_DIR}"; do
    if [[ -d "${run_dir}/final" ]] && [[ "${ALLOW_EXISTING:-0}" != "1" ]]; then
        echo "[error] Final checkpoint already exists at ${run_dir}/final." >&2
        echo "        Remove/move it or set ALLOW_EXISTING=1 to prevent clobbering." >&2
        exit 1
    fi
    if [[ -d "${run_dir}" ]]; then
        echo "[preflight] Note: existing run directory ${run_dir} (no final/; trainer will resume if checkpoints exist)."
    fi
done

echo "[preflight] Disk space:"
df -h .

echo "[preflight] Verifying GPU, dataset cache, base models, and 3-stage curriculum configuration..."
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" python - <<'PY'
import shutil
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

import config
from mlops.data.deeprtl.selection import settings as deeprtl_settings, stages as deeprtl_stages
from mlops.loading.registry import resolve_model

# 1. Free disk check (~12,764 steps/model with save_every=250 -> ~51 checkpoints/run;
#    each checkpoint stores ~308 MiB adapter + ~645 MiB optimizer state (~0.95 GiB/ckpt) -> ~97 GiB across 2 runs + caches/final)
MIN_FREE_GIB = 120.0
free_gb = shutil.disk_usage(".").free / (1024 ** 3)
print(f"[preflight] Free disk space: {free_gb:.1f} GiB (required >= {MIN_FREE_GIB:.0f} GiB)")
if free_gb < MIN_FREE_GIB:
    raise SystemExit(f"[error] Insufficient free disk space ({free_gb:.1f} GiB < {MIN_FREE_GIB:.0f} GiB).")

# 2. CUDA availability
if not torch.cuda.is_available():
    raise SystemExit("[error] CUDA GPU is not available in .venv.")
dev = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"[preflight] GPU: {dev} ({vram_gb:.1f} GiB), torch={torch.__version__}")

# 3. Config & DeepRTL 3-stage curriculum validation for both architectures
overrides = [
    "output_dir=runs",
    "data.deeprtl.categories.line_level=1.0",
    'data.deeprtl.curriculum=["line_level","specs","functional"]',
    "data.deeprtl.replay=0.0",
    "training.epochs=1",
    "training.max_steps=null",
]

dream_cfg = config.load_config("mlops/configs/default.json", ["run_name=curriculum_3st_1ep_dream"] + overrides)
qwen_base = config.load_config("mlops/configs/default.json", ['baseline.run_suffix=""', "run_name=curriculum_3st_1ep_qwen"] + overrides)
qwen_cfg = config.baseline_config(qwen_base)

for label, cfg in [("dream", dream_cfg), ("qwen", qwen_cfg)]:
    spec = resolve_model(cfg["model"]["name"])
    s = deeprtl_settings(cfg["data"])
    st = deeprtl_stages(s)
    assert s["categories"] == {"line_level": 1.0, "functional": 1.0, "specs": 1.0}, f"Unexpected categories: {s['categories']}"
    assert st == ["line_level", "specs", "functional"], f"Unexpected curriculum stages: {st}"
    assert s["replay"] == 0.0, f"Expected replay=0.0, got {s['replay']}"
    assert cfg["training"]["epochs"] == 1, f"Expected epochs=1, got {cfg['training']['epochs']}"
    assert cfg["training"]["max_steps"] is None, f"max_steps must be None for full curriculum, got {cfg['training']['max_steps']}"
    hf_id = spec["hf_id"]
    print(f"[preflight] {label}: model={cfg['model']['name']} ({hf_id}, family={spec['family']}), run={cfg['run_name']}, lora={cfg['finetune']['lora']}, stages={st}, epochs={cfg['training']['epochs']}")
    snap = snapshot_download(hf_id, local_files_only=True)
    print(f"[preflight] {label} snapshot: {snap}")
    AutoConfig.from_pretrained(hf_id, trust_remote_code=True, local_files_only=True)
    AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True, local_files_only=True)

# 4. DeepRTL dataset availability (from local HF cache or hub)
ds = load_dataset("liuyi2000/deeprtl_finetuning_dataset", split="train")
print(f"[preflight] DeepRTL dataset rows available: {len(ds):,}")
PY

TOTAL_START="$(date +%s)"

COMMON_ARGS=(
    output_dir="${OUT_DIR}"
    data.deeprtl.categories.line_level=1.0
    'data.deeprtl.curriculum=["line_level","specs","functional"]'
    data.deeprtl.replay=0.0
    training.epochs=1
    training.max_steps=null
)

echo ""
echo "========================================================================"
echo "[1/2] Starting Dream-Coder-7B-Base 3-stage 1-epoch curriculum -> ${DREAM_DIR}"
echo "      Started at: $(date '+%F %T')"
echo "========================================================================"
DREAM_START="$(date +%s)"
python cli.py train "${CONFIG_FILE}" \
    run_name="${RUN_DREAM}" \
    "${COMMON_ARGS[@]}" \
    2>&1 | tee "${DREAM_LOG}"
DREAM_END="$(date +%s)"

if [[ ! -d "${DREAM_DIR}/final" ]]; then
    echo "[error] Dream run finished without creating ${DREAM_DIR}/final" >&2
    exit 1
fi
echo "[1/2] Dream-Coder-7B-Base finished in $(format_duration $(( DREAM_END - DREAM_START )))."

echo ""
echo "========================================================================"
echo "[2/2] Starting Qwen2.5-Coder-7B 3-stage 1-epoch curriculum -> ${QWEN_DIR}"
echo "      Started at: $(date '+%F %T')"
echo "========================================================================"
QWEN_START="$(date +%s)"
python cli.py train "${CONFIG_FILE}" \
    --model llama \
    'baseline.run_suffix=""' \
    run_name="${RUN_QWEN}" \
    "${COMMON_ARGS[@]}" \
    2>&1 | tee "${QWEN_LOG}"
QWEN_END="$(date +%s)"

if [[ ! -d "${QWEN_DIR}/final" ]]; then
    echo "[error] Qwen run finished without creating ${QWEN_DIR}/final" >&2
    exit 1
fi
echo "[2/2] Qwen2.5-Coder-7B finished in $(format_duration $(( QWEN_END - QWEN_START )))."

TOTAL_END="$(date +%s)"

echo ""
echo "========================================================================"
echo "[done] Both 3-stage (1-epoch) DeepRTL curriculum runs completed!"
echo "  Dream checkpoint : ${SCRIPT_DIR}/${DREAM_DIR}/final"
echo "  Qwen  checkpoint : ${SCRIPT_DIR}/${QWEN_DIR}/final"
echo "  Dream log        : ${SCRIPT_DIR}/${DREAM_LOG}"
echo "  Qwen  log        : ${SCRIPT_DIR}/${QWEN_LOG}"
echo "  Dream elapsed    : $(format_duration $(( DREAM_END - DREAM_START )))"
echo "  Qwen  elapsed    : $(format_duration $(( QWEN_END - QWEN_START )))"
echo "  Total elapsed    : $(format_duration $(( TOTAL_END - TOTAL_START )))"
echo "========================================================================"
