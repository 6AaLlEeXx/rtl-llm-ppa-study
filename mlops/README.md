# mlops/ — data, training, model loading, model families, configs

Everything that makes and serves the models. The embedding code (`embedding/`), the PPA kernels
(`ppa_kernel/`) and the tools use it; it never uses them.

| folder | what is there |
|---|---|
| [configs/](configs/README.md) | `default.json` (every setting) and the presets that `"extends"` it |
| [data/](data/README.md) | training datasets, prompts, cleaning, splits, batching |
| [training/](training/README.md) | the fine-tuning loop, optimisers and schedules, metrics, loss-token matching with the baseline |
| [loading/](loading/README.md) | model registry, loading with trained weights (LoRA / DoRA / full), quantization, which weights a command uses |
| [encoders/](encoders/README.md) | model families: `diffusion_rtl/` (LLaDA), `causal_lm/` (LLaMA-3, RTLCoder), and the classical `simple_features/` |
| `code_version.py` | the git commit (and uncommitted changes) recorded with embeddings and PPA-kernel results |

**Moved here from the repository root.** Nothing changes for commands or configs:

- presets are found by name as before: `python cli.py train llada_instruct.json` (the old path
  `configs/llada_instruct.json` works too), and a config of your own anywhere can still say
  `"extends": "llada_instruct.json"`;
- the old import names `data`, `training`, `loading`, `encoders` and all their submodules give the very same
  modules as `mlops.data`, ... once any project module is imported (`config`, `cli`, `embedding`, `mlops`, ...);
  this also keeps pickles written before the move loadable (`compat.py`, `tests/test_compat.py`);
- new code imports `mlops.<package>`.
