# loading/ — models, fine-tuning setup, checkpoints

Builds the model described by the `model` and `finetune` config sections. The same code serves
both model families: LLaDA (masked diffusion) and causal LMs such as LLaMA-3.

| file | contents |
|---|---|
| `registry.py` | `MODEL_REGISTRY` (short names → HF ids, family, mask id, baseline partner), `resolve_model`, `family_package` |
| `dream.py` | Dream-family models (DiffuCoder, Dream-Coder): the pairwise bool attention mask and positions they need, the re-alignment of their shifted logits, SDPA only |
| `contract.py` | the model checks on real weights (`cli.py doctor --model`), the stamps, and the refusal of unchecked models |
| `model.py` | `load_model` (in named steps: base weights, checkpoint restore with a base-model check, trainable parts, inference finish), `save_trainable`, `find_blocks`, `forward_logits`, `count_parameters` |
| `weights.py` | which model and weights a command uses (a run's `final/`, else `best/`, else stop) and its output run name: `embed_checkpoint`, `trained_run` (experiments), `pretrained_run_name`, `check_trained_model`; what is recorded with the outputs: `weights_summary`, `weights_stamp` |
| [`docs/Ru/loading_explained.md`](../../docs/Ru/loading_explained.md) | the concepts behind `mlops/loading/`, in Russian with worked examples and references: model registry, memory budget, LoRA / DoRA and merging, quantization / QLoRA, why full fine-tuning can't use quantized weights, activation checkpointing, Auto classes, the silent-error checks, forward hooks, checkpoints |

## Features

- **Short model names.** `llada-8b-base`, `llada-8b-instruct`, `llada-1.5`, `llada-moe-7b-a1b-base/-instruct`, `diffucoder-7b-base/-instruct`, `dream-coder-7b-base/-instruct`, `dream-7b-base`, `qwen2.5-coder-7b(-instruct)`, `qwen2.5-7b`, `llama-3-8b`, `llama-3-8b-instruct`, `rtlcoder` (= `rtlcoder-deepseek`), `rtlcoder-mistral`. Registry `shift` (where a diffusion model predicts token i) and `transformers` (the versions its code works with).
- **Dream-family models** (`dream.py`): hooks installed at load give them LLaDA's interface (pairwise mask, positions, re-aligned logits); `Loaded.shift = 1` tells the readout to read answer slots one position earlier.
- **Model checks** (`contract.py`): `load_model` refuses a model without a passing `cli.py doctor --model` stamp for these weights and this environment (`model.require_contract`); cheap checks (mask id vs config, shift vs architecture, padding probe) run at every load. Any HF id or local path also works; its family is guessed from the name or set with `model.family`.
- **Fine-tuning modes** (`finetune.method`):
  - `lora` and `dora` place adapters on every linear layer inside the transformer blocks.
  - `full` trains all weights, or only the last N blocks (`full.trainable_last_n_layers`).
- **Quantization** (`finetune.quantization`): `4bit` (NF4 + double quantization, i.e. QLoRA) or `8bit`, via bitsandbytes.
- **Structural model discovery.** `find_blocks` locates the transformer block list without relying on module names. LoRA targets are derived from it, which keeps LLaDA's LM head out even though LLaDA calls both the MLP output and the LM head `ff_out`.
- **Activation checkpointing** per block, independent of the remote modeling code.
- **Checkpoint restore by content.** A folder with `adapter_config.json` is loaded as a LoRA adapter; a folder with `trainable.safetensors` has those tensors loaded into the model.
- **Inference.** LoRA / DoRA is merged into the bf16 weights for faster inference. Merging rounds the update to bf16, so logits differ from the unmerged training model by about 1e-2 at most.
- **Local weights.** `model.path=/folder` loads `model.name`'s weights from a local folder (a downloaded HF repo) and keeps that name's registry settings (family, mask id, inference-only, prompt style, baseline, output names). `baseline.path` does the same for the `--model llama` partner.
- **Inference-only models** (`"inference_only": True`, e.g. RTLCoder): `load_model(training=True)` refuses them and a checkpoint is ignored, so they are always embedded with their own weights.
- **Per-model prompt style**: a registry `prompt_style` is what `prompt_style: "auto"` means for that model (`Loaded.prompt_style`).
- **`[MASK]` id resolution** for diffusion models: config value, then registry, then `tokenizer.mask_token`, then `<|mdm_mask|>`.
- **`family_package(family)`** returns `diffusion_rtl` or `llama`. This is how shared code reaches the family-specific `objective` and `readout`.

## Examples

```python
from config import load_config
from pathlib import Path
from mlops.loading import load_model, save_trainable, count_parameters

cfg = load_config("llada_instruct_qlora.json")
lm = load_model(cfg, training=True)                 # 4-bit base + LoRA, checkpointing on
print(lm.family, lm.mask_id, count_parameters(lm.model))   # diffusion 126336 (trainable, total)

# ... train ...
save_trainable(lm.model, Path("runs/my-run/final"), cfg["finetune"]["method"])

# inference with fine-tuned weights (LoRA is merged)
lm = load_model(cfg, training=False, checkpoint_dir="runs/llada-instruct-qlora/final")
```

```python
from mlops.loading import resolve_model, family_package, find_blocks, forward_logits

resolve_model("llada-1.5")   # {'hf_id': 'GSAI-ML/LLaDA-1.5', 'family': 'diffusion', 'instruct': True, ...}
family_package("autoregressive").objective.PRIMARY_METRIC   # 'nll'
prefix, blocks = find_blocks(lm.model)                      # e.g. ('model.transformer.blocks', ModuleList(32))
logits = forward_logits(lm.model, input_ids, attention_mask)
```

Config snippets:

```json
{"finetune": {"method": "dora"}}
{"finetune": {"method": "lora", "quantization": "4bit", "lora": {"r": 64, "alpha": 128, "use_rslora": true}}}
{"finetune": {"method": "full", "full": {"trainable_last_n_layers": 4}}}
{"model": {"name": "/path/to/my-llada", "family": "diffusion", "mask_token_id": 126336}}
```

## Adding a model

Add an entry to `MODEL_REGISTRY` in `registry.py`:

```python
"my-dllm": {"hf_id": "org/my-dllm", "family": "diffusion", "instruct": True,
            "mask_token_id": None, "baseline": "llama-3-8b-instruct"},
"my-coder": {"hf_id": "org/my-coder", "family": "autoregressive", "instruct": False,
             "inference_only": True, "prompt_style": "plain"},     # embed only, never trained
```

A new *family*, with a different objective or readout, needs a package that has `objective.py` and
`readout.py` (see `mlops/encoders/diffusion_rtl/` and `mlops/encoders/causal_lm/`) and an entry in `FAMILY_PACKAGES`.
