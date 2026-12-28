# tools/ — setup check and smoke test

Two commands for the first day on a new machine (run them in this order), and a leakage check.

| script | what it does |
|---|---|
| `python tools/leakage.py <target> [config]` | which target designs (CircuitNet 3.0 folder, or any folder of `.v` files) share a module with a config's training data (default: DeepRTL only); training datasets are read from `--data-dir` (default `cache/datasets/<org>__<name>/`) and downloaded there if missing (`--no-download` to stop instead); exact + MinHash near-duplicates; `--dedup` first groups near-duplicates inside the target (similarity ≥ `--dedup-threshold`, default 0.8) and also reports leakage per group (`dedup.csv`, `clean_dedup.txt`); `--reference FILE` checks against a training-data file instead of a config (RTLCoder's `Resyn27k.json`: JSON Lines of `Instruction` / `Response` rows; output folder `<target>__<file stem>`); prints and writes (`levels.csv`) the share of designs / modules whose best match reaches each `--levels` similarity (default 1.0, 0.95, 0.9, 0.8, 0.7, 0.6); writes `report.json`, `pairs.csv`, `exclude.txt` to `embeddings/leakage/` (see `leakage.py` docstring and `docs/Ru/circuitnet.md`) |


| command | file | time | what it does |
|---|---|---|---|
| `python cli.py doctor` | `doctor.py` | ~1 min | checks the machine, prints OK / ! / FAIL per item with a `->` fix line |
| `python cli.py doctor --model NAME` | `doctor.py`, `mlops/loading/contract.py` | a few min (GPU) | the model checks on its real weights; writes the stamp `train` / `embed` require |
| `python cli.py smoke` | `smoke.py` | 5–15 min (+ first download) | runs every command, tiny, on the real model |
| `python cli.py vram [config]` | `vram_check.py` | a few min (GPU) | peak memory of one training pass at growing token budgets; prints the largest `training.max_tokens_per_micro_batch` that fits; `--eval`: the evaluation passes, for `training.eval_max_tokens_per_micro_batch` |

## `doctor`

```bash
python cli.py doctor              # everything
python cli.py doctor --offline    # skip network / Hugging Face checks
python cli.py doctor --model diffucoder-7b-base            # model checks on the real weights (once per environment)
python cli.py doctor --model llada-8b-instruct --compare ~/.cache/diffusionrtl/contracts/<stamp>.json
                                                           # + vectors equal to a stamp from another environment
```

`--model` loads the pre-trained weights (no adapter) and checks the [MASK] token, where predictions sit
(single-token cloze), that the loss recovers code, attention direction, padding, loss accounting, LoRA
attach / save / reload / removal, the chat template and the partner's tokenizer (see `mlops/loading/contract.py`).
All passing writes a stamp for exactly these weights, library versions, dtype and quantization; `train` and
`embed` refuse the model without one (`model.require_contract=false` overrides).

| section | checks |
|---|---|
| Python and packages | Python 3.10–3.11; `transformers` 4.38.2 (LLaDA environment, `requirements.txt`) or 4.53.0 (Dream environment, `requirements-dream.txt`), `peft 0.12.0`, `datasets 3.2.0` exactly (FAIL otherwise); optional `bitsandbytes`, `tensorboard`, `matplotlib`, `plotly`, `yowasp_yosys` |
| GPU | a CUDA GPU is visible; RTX 50xx (sm_120) needs a CUDA ≥ 12.8 PyTorch build; a bf16 kernel runs; < 20 GB VRAM → hint to use QLoRA |
| Disk | ≥ 30 GB free for the repo outputs, ≥ 40 GB for the Hugging Face cache |
| Network and accounts | huggingface.co reachable; Hugging Face login and gated LLaMA-3 access (only for `--model llama`); GitHub for RTL-Dataset (or an existing clone) |
| Tools and project | Yosys (native or the slower WebAssembly build); every preset config validates; write access to `runs/ cache/ embeddings/ features/`; the environment's diffusion model (LLaDA with 4.38.2, else DiffuCoder): its `trust_remote_code` config, tokenizer and model file load with the installed `transformers` (no weights) |

Exit code 0 means no FAIL (warnings are fine: they are optional features or slower paths).

## `smoke`

```bash
python cli.py smoke                         # LLaDA, mlops/configs/llada_instruct.json
python cli.py smoke --model both            # LLaDA and its LLaMA-3 partner
python cli.py smoke llada_qlora.json        # any config: its model / fine-tuning / data settings are used
python cli.py smoke --design uart_top --keep
```

Steps per model family: `train` (4 optimizer steps on 300 rows, with loss-token matching, eval and
checkpoints) → `embed` one design → `experiments no_reasoning` (variants 01, 16) → `experiments
no_reasoning` (variants 17, 20, 23, 27: raw code, its robust views, the fine-tuning format with its
opening, plain and robust; the robust ones LLaDA only). Then `experiments --simple` (all four extractors,
TokenFeatures fitted on 300 rows of the config's sources) and `plot_metrics.py`.

- **Outputs** go to `runs/smoke`, `runs/smoke-llama3`, `embeddings/smoke/`, `features/smoke/`; real runs are never touched. They are deleted at the start of each smoke run unless `--keep`.
- **Logs:** one file per step in `runs/smoke-logs/NN_<step>.log`. On a failure, smoke stops and prints the last lines of that log.
- The numbers it produces are meaningless (4 steps, one design; the regex-vs-Yosys correlation table is NaN with a single design). It only proves that every part runs.
