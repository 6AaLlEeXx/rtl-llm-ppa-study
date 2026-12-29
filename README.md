# How LLMs Learn Hardware Representations: Decontamination, Feature Learning, and Readout Design for RTL PPA Prediction

Official codebase for studying masked diffusion (`Dream-Coder-7B-Base`, `DiffuCoder-7B-Base`) and autoregressive (`Qwen2.5-Coder-7B`) code LLMs for register-transfer level (RTL) representation learning and post-implementation power, performance, and area (PPA) prediction on CircuitNet 3.0.
The repository implements cross-corpus decontamination and deduplication between DeepRTL and CircuitNet 3.0, 3-stage curriculum domain adaptation, supervised LoRA fine-tuning (SFT), TabPFN v2 probing and leak-free late fusion with Yosys synthesis features, and empirical Neural Tangent Kernel (eNTK) shift diagnostics.

## Repository Structure

```text
.
├── cli.py                  # Main CLI (train, embed, experiments, doctor, smoke, vram)
├── config.py               # JSON config loading, dotted overrides, and baseline mapping
├── compat.py               # Compatibility import redirects
├── plot_metrics.py         # Training and validation curve plotter
├── data/                   # CircuitNet 3.0 data pointer and Yosys synthesis features
├── docs/                   # Reference docs (DATASETS.md, PPA_KERNEL.md, REFERENCE.md)
├── embedding/              # RTL chunking, similarity/dedup, readout, and embedding pipelines
├── mlops/
│   ├── configs/            # Model and training JSON presets
│   ├── data/               # DeepRTL loading, filtering, cross-leakage removal, and prompts
│   ├── encoders/           # Diffusion, causal LM, and classical RTL feature baselines
│   ├── eval/               # SFT embedding extraction, TabPFN probing, and late fusion
│   ├── loading/            # Model registry, contracts, LoRA/DoRA loading, and weight checks
│   └── training/           # Curriculum pretraining loop and CircuitNet PPA SFT
├── ppa_kernel/             # eNTK / LoRA-gradient kernel extraction and per-target KRR evaluation
├── scripts/                # End-to-end reproduction, NTK shift, and paper plotting scripts
├── tools/                  # Environment diagnostics (doctor), smoke tests, and leakage CLI
└── tests/                  # Offline unit and regression test suite
```

## Environment Setup

Use Python 3.12 (or 3.10+) with PyTorch >= 2.7 (CUDA 12.8+ for Blackwell GPUs):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-dream.txt   # Dream-Coder / DiffuCoder / Qwen2.5-Coder (transformers==4.53.0)
pip install tabpfn                      # Required for TabPFN v2 probing and late fusion
```

For LLaDA-8B / LLaMA-3 experiments, use `requirements.txt` (`transformers==4.38.2`) in a separate environment. Verify the machine and model contracts before running training:

```bash
python cli.py doctor
python cli.py doctor --model qwen2.5-coder-7b
python cli.py doctor --model dream-coder-7b-base
python cli.py doctor --model diffucoder-7b-base
python -m pytest tests
```

Place CircuitNet 3.0 under `data/circuitNetv3` (expecting `data/circuitNetv3/dataset/Final`).

## Reproducing Experiments

### 1. Decontamination & Deduplication

Compute cross-corpus similarity against DeepRTL and deduplicate CircuitNet 3.0 (`J >= 0.8`):

```bash
python tools/leakage.py data/circuitNetv3 mlops/configs/default.json \
    --dedup --out embeddings/leakage/circuitNetv3__default
```

### 2. 3-Stage Curriculum Domain Adaptation

Train `Qwen2.5-Coder-7B`, `Dream-Coder-7B-Base`, and `DiffuCoder-7B-Base` sequentially across DeepRTL stages (`line_level -> specs -> functional`) with CircuitNet 3.0 decontaminated:

```bash
./scripts/run_curriculum.sh
```

### 3. Downstream PPA SFT, TabPFN Probing, and Late Fusion

Run 5-fold LoRA PPA fine-tuning (`r=16, alpha=32`), extract pre-head embeddings, evaluate frozen and SFT TabPFN v2 probes, and run leak-free late fusion with Yosys features:

```bash
./scripts/run_ppa_sft_full.sh
./scripts/run_all_mean_full_pipeline.sh
```

### 4. eNTK Diagnostics & Pre-SFT / Post-SFT Shift Analysis

Compute per-target eNTK (`probe`, `probe_ntk`, `lora_ntk`, `entk`) diagnostics and pre-to-post-SFT kernel shift metrics:

```bash
./scripts/run_ntk_diagnostic_fixed.sh
./scripts/run_ntk_pretrained_and_shift.sh
./scripts/run_ntk_sft_shift.sh
```

### 5. Figures

Regenerate paper figures from saved CSVs and run histories (CPU-only):

```bash
python scripts/plot_curriculum_3st_curves.py
python scripts/plot_late_fusion_all_models.py
python scripts/plot_sft_training_curves.py
```

## Citation

```bibtex
@misc{rtl_llm_ppa_2026,
  title     = {How LLMs Learn Hardware Representations: Decontamination, Feature Learning, and Readout Design for RTL PPA Prediction},
  author    = {Malyshev, Viktor and Saibodalov, Marat},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25750485},
  url       = {https://doi.org/10.5281/zenodo.25750485},
  note      = {Preprint (v1). Code available at \url{https://github.com/6AaLlEeXx/rtl-llm-ppa-study}}
}

```
