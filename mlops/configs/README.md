# configs/ — experiment configurations

Every run is described by one JSON file. `default.json` contains **every key** with its default
value; all other files only contain what they change.

## Features

- **Defaults + overrides.** A config is deep-merged over `default.json`, so it only needs the keys it changes.
- **Inheritance.** `"extends": "other.json"` builds on another preset. The path is relative to the file, and chains are allowed.
- **Command-line overrides** with dotted keys: `training.lr=5e-5`. Values are parsed as JSON, so `[0.5]`, `true` and `null` all work.
- **Name lookup.** You can pass `llada_instruct.json` instead of `mlops/configs/llada_instruct.json`, from any working directory.
- **Repo-relative paths.** Relative `output_dir`, `embeddings_dir` and `data.cache_dir` always resolve inside the repo.
- **Baseline swap.** `--model llama` runs the same config with the autoregressive partner model (`baseline.*` keys).

## Presets

| file | kind | what it does |
|---|---|---|
| `default.json` | training | Dream-Coder-7B-Base (partner Qwen2.5-Coder-7B), LoRA r=32, DeepRTL (functional + specs, leak-safe split), 3000 steps of 32 sequences, response-only loss |
| `llada_base.json` | training | LLaDA-8B-Base (the former default model and run name) |
| `diffucoder_base.json` | training | DiffuCoder-7B-Base: a second conversion of the same Qwen2.5-Coder-7B (replication pair) |
| `diffucoder.json` | training | DiffuCoder-7B-Instruct (the default before Dream-Coder-7B-Base; run `diffucoder-instruct-lora`) |
| `dream_coder.json`, `dream_coder_base.json` | training | Dream-Coder-7B-Instruct / -Base (`dream_coder_base.json` = the default model) |
| `dream_base.json` | training | Dream-7B-Base with Qwen2.5-7B: the general (non-code) control pair |
| `llada_instruct.json` | training | LLaDA-8B-Instruct, chat template; **recommended start** |
| `llada_instruct_qlora.json` | training | same, 4-bit base weights (QLoRA) for less memory |
| `llada_1.5.json` | training | LLaDA-1.5 |
| `llada_instruct_mixdata.json` | training | DeepRTL + OpenRTLSet + MG-Verilog + VeriThoughts, 6000 steps |
| `quick_test.json` | training | 3000 rows, 40 steps; checks that the setup works |
| `legacy_extended.json` | training | the defaults of the `extended` branch: LLaDA-8B-Base, 1 % row split, `min_chars` 32, all DeepRTL rows, no leak removal, full-sequence loss, loss-token matching, the old validation, last 3 checkpoints. To reproduce or resume an older run: `"extends": ["legacy_extended.json", "<its config>"]` (its config last) |
| `rtlcoder.json` | embedding | RTLCoder-DeepSeek-6.7B, inference-only (no training; `model.name=rtlcoder-mistral` for the Mistral one) |
| `embed_function_prompt.json` | embedding | functional prompt instead of PPA |
| `embed_one_word.json` | embedding | PromptEOL "in one word" prompt, 1 answer slot |
| `embed_code_mean.json` | embedding | mean over code tokens, middle layer |
| `embed_multilayer.json` | embedding | answer + code mean over 3 layers |
| `embed_fields.json` | embedding | one answer per property (Function/Area/Power/Timing/Congestion), concatenated (LLaDA only) |
| `embed_robust.json` | embedding | robust vectors: 8 views with 15 % of the code masked, averaged (LLaDA only) |

The `embed_*` presets extend `llada_instruct.json` and keep its `run_name`, so they reuse its
trained weights. Their outputs go to separate folders, `embeddings/<run_name>/<preset name>/`.
(`embed_reason.json` was removed with the reasoning mode; raw code and the fine-tuning format are
overrides: `embedding.raw_code=true embedding.pooling='["code_mean"]'`, `embedding.prompt.preset=deeprtl_boiler`.)

## Examples

```bash
python cli.py train llada_instruct.json                         # a preset
python cli.py train llada_instruct.json training.lr=5e-5 training.max_steps=1000
python cli.py embed embed_robust.json                           # a variant on the same weights
python cli.py train llada_instruct.json --model llama           # same config, LLaMA-3 baseline
```

Your own experiment, saved as `mlops/configs/my_lora64.json`:

```json
{
  "extends": "llada_instruct.json",
  "run_name": "llada-instruct-lora64",
  "finetune": {"lora": {"r": 64, "alpha": 128}},
  "data": {"sources": ["deeprtl", "openrtlset"]}
}
```

```bash
python cli.py train my_lora64.json && python cli.py embed my_lora64.json
```

From Python:

```python
from config import load_config, baseline_config

cfg = load_config("llada_instruct.json", ["training.lr=5e-5"])
cfg["model"]["name"], cfg["training"]["lr"]        # ('llada-8b-instruct', 5e-05)
llama_cfg = baseline_config(cfg)                    # model -> llama-3-8b-instruct, run_name + '-llama3'
```

## Notes

- If you change *training* keys, give the run a new `run_name`. Otherwise training resumes from the old checkpoints.
- If you change *embedding* keys on the command line, also pass `--out`. Otherwise the result overwrites that config's embedding folder.
- The full key reference is in the main README, section 9.
