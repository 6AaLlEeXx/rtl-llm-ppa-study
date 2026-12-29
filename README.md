# DiffusionRTL (Legacy Archival Snapshot)

This directory archives the legacy **DiffusionRTL / LLaDA-RTL** codebase used during development of our paper. It fine-tunes masked diffusion language models (**LLaDA**) on Verilog/RTL and extracts RTL design embeddings for downstream Power, Performance, and Area (PPA) prediction, alongside autoregressive baselines (**LLaMA-3**, **RTLCoder**) and classical hardware/token features.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA >= 12.8 for RTX 50xx
pip install -r requirements.txt
huggingface-cli login   # required only for gated LLaMA-3 weights
```

Optional environment variables (defaults fall back to Hugging Face IDs or relative local paths):

- `LLADA_INSTRUCT_PATH`, `LLAMA3_INSTRUCT_PATH`, `RTLCODER_DEEPSEEK_PATH`: override default Hugging Face model IDs with local weight directories (or pass `model.path=<dir>`).
- `TABPFN_API_KEY`: API key for TabPFN cloud evaluation scripts (`train_tabpfn_pca32.py`, `train_tabpfn_pca32_plot.py`, `val_best_embedding.py`).
- `DATA_DIR`, `LLADA_RUNS`, `LLAMA_RUNS`, `OUT_ROOT`: override paths in `run_llada_eval.sh`, `run_llama_eval.sh`, and `run_sweep.sh`.

## Main Commands

```bash
python cli.py doctor                                                # check environment, CUDA, Yosys, configs
python cli.py smoke                                                 # tiny end-to-end smoke check
python cli.py train llada_instruct.json                             # fine-tune LLaDA-8B-Instruct (LoRA)
python cli.py train llada_instruct.json --model llama               # matched LLaMA-3-8B-Instruct baseline
python cli.py embed llada_instruct.json                             # embed RTL-Dataset designs
python cli.py embed llada_instruct.json --circuitnet data/circuitNetv3 --dedup
python cli.py experiments no_reasoning llada_instruct.json          # run embedding variant sweeps
python cli.py experiments --simple                                  # classical feature baselines
python tools/leakage.py data/circuitNetv3 llada_instruct.json --dedup
python -m pytest tests                                              # offline unit tests
```

## Repository Layout

| Path | Description |
|---|---|
| `cli.py`, `config.py`, `compat.py` | Main CLI entry point, JSON config loader/overrides, and backward-compatible import redirects |
| `mlops/configs/` | `default.json` and experiment presets (`llada_instruct.json`, `rtlcoder.json`, etc.) |
| `mlops/loading/` | Model registry (`registry.py`), PEFT/quantization loading (`model.py`), weight resolution (`weights.py`) |
| `mlops/data/` | Dataset registry, filtering, deduplication, and prompt formatting |
| `mlops/training/` | Training loop, WSD/cosine schedules, token-matched arm calibration, metrics |
| `mlops/encoders/` | Family-specific objectives/readouts (`diffusion_rtl/`, `causal_lm/`) and `simple_features/` |
| `embedding/` | Chunking, hidden-state reading/pooling, Yosys weights, similarity/dedup, and experiment pipelines |
| `ppa_kernel/` | Empirical NTK (eNTK) gradient features and kernel ridge regression for PPA prediction |
| `tools/` | `doctor.py`, `smoke.py`, and `leakage.py` (train/test overlap & deduplication) |
| `tests/` | Offline unit tests, tiny toy fixtures (`tests/fixtures/`), and golden outputs (`tests/golden/`) |
| `extract_yosys_features.py`, `debuf_failed_designs.py`, `inspect_dataset.py` | Yosys feature extraction and CircuitNet dataset inspection helpers |
| `train_tabpfn_pca32.py`, `train_tabpfn_pca32_plot.py`, `val_best_embedding.py` | Downstream PCA-32 + TabPFN / LightGBM evaluation and sweep validation scripts |
| `train_multitarget_normalized.py`, `train_power_ablation.py` | CatBoost multi-target and power ablation baselines |
| `merge_sweep_results.py`, `merge_pretrained.py`, `plot_metrics.py`, `plot_uncertainty.py` | Result aggregation and plotting utilities |
| `run_llada_eval.sh`, `run_llama_eval.sh`, `run_sweep.sh` | Shell runners for checkpoint evaluation and validation sweeps |
