# data/ — training data and prompt formats

Turns datasets into tokenized `(prompt, response)` sequences, identically for both model families.

| file | contents |
|---|---|
| `registry.py` | `DATASET_REGISTRY`: built-in datasets and how to format them (see `docs/DATASETS.md`) |
| `prompts.py` | prompt styles (Alpaca / chat template / plain), embedding prompt presets, `chat_wrapper` |
| `pipeline.py` | `build_text_splits` (load → filter → dedup → split) and `build_datasets` (→ tokenize) |
| `batching.py` | `length_grouped_batches`, `Collator` (padding, target-token mask) |

## Features

- **Seven built-in datasets**: `deeprtl`, `openrtlset`, `pyranet`, `mg_verilog`, `verithoughts`, `origen`, `verigen`. Any HF dataset or local `.jsonl/.json/.csv/.parquet` file can be added from the config, without code.
- **Format strings over columns** (`"prompt": "{instruction}\n\n{input}"`), plus:
  - `json_fields`: parse JSON text columns first;
  - `where`: a Python filter over the row.
- **Cleaning:**
  - minimum length and `max_chars`;
  - testbench removal (see "Why these filters" below);
  - down-sampling of sky130 standard-cell stubs (see below);
  - deduplication that ignores comments and whitespace (`normalized`), or exact deduplication.
- **Model-independent split.** All selection and the train/val split happen on text, so LLaDA and LLaMA see the same rows. Longer-than-`max_length` rows are then dropped, never truncated.
  - `data.split_by: "module"` (default `"row"`): no module is in both train and validation. DeepRTL has two tasks per module (code → description, description + header → code); the row split can put one in train and the other in validation, which makes validation NLL (and the choice of `best/`) optimistic.
  - `data.length_filter_models` (default `[]`): also drop rows longer than `max_length` for these models' tokenizers, e.g. `["llada-8b-instruct", "llama-3-8b-instruct"]`. A LLaDA run and its baseline share the config, so both then keep exactly the same rows; `runs/<run>/data.json` shows it (`kept_rows_hash`).
- **Prompt styles.**
  - `auto` picks the chat template for instruct models and Alpaca for base models.
  - `alpaca`, `chat` and `plain` can be forced.
  - Rows with an empty prompt are raw code (pre-training style).
- **Two-level cache** in `cache/`: `text_*` is shared by all models, `tok_*` is per tokenizer and style.
- **Batching.** Length-grouped batches reduce padding. `Collator` marks the target tokens (`loss_scope`: `full` or `response`) that both objectives train on.
- **Embedding prompt presets**: `ppa`, `function`, `one_word`, `code_only`.

## Why these filters

The goal is an encoder for hardware that will be **physically implemented**. Both filters remove
data that teaches the model little about such hardware, and both can be switched off in
`data.filters`.

**Testbenches** (`drop_testbenches: true`)

- **They are not hardware.** A testbench is simulation-only code: `initial` blocks, `#10` delays, `$display`, `$finish`. It is never synthesised, so it has no area, power, timing or congestion, which are exactly the properties our embeddings are meant to capture.
- **Different language.** They use a different part of Verilog (stimulus scripting) than synthesisable RTL (registers, combinational logic, FSMs). Training on them spends capacity on idioms that never appear in the designs we embed. RTL-Dataset's `rtl/` folders contain no testbenches.
- **Misleading pairs.** Their descriptions in DeepRTL describe the stimulus ("toggles A, then powers down VPWR…") rather than a circuit, so they make poor training pairs.
- **How they're detected:** `$finish`/`$stop`, or a module without ports (`module top();`). This is a heuristic. It can occasionally drop a port-less synthesisable top module, but those are very rare in practice.

**sky130 standard-cell stubs** (`stdcell_keep_prob: 0.1`)

- **What they are.** DeepRTL contains a very large number of near-identical rows for SkyWater 130 nm standard cells: `sky130_fd_sc_hd__nand2_1`, `..._2`, `..._4`, the `hd`/`ls`/`lp`/`hvl` libraries, and so on. Most are one-line wrappers that pass power pins to a base cell, or empty black-box stubs with only port declarations.
- **They skew the training mix.** Thousands of copies that differ only in a name or drive strength make the model memorise cell names and pin lists instead of learning design structure.
- **They inflate the metrics.** They are trivially predictable, so a large share of "easy" tokens makes the loss and accuracy look better than they are.
- **Their descriptions are often guesses.** Many stubs have no logic, so their LLM-written descriptions guess the function ("likely implements…").
- **Why 10 % are kept, not 0 %.** Cell-level primitives still appear in real code, for example gate-level netlists and hand-instantiated cells. The kept 10 % is chosen by a hash of the text, so it is deterministic and identical for LLaDA and LLaMA.

## Examples

Config:

```json
"data": {
  "sources": ["deeprtl",
              {"registry": "pyranet", "where": "int(description['rank']) >= 18"},
              {"path": "my_rtl.jsonl", "prompt": "Describe this module.\n\n{code}", "response": "{summary}"}],
  "max_chars": 6000, "max_length": 2048, "subsample": 50000,
  "filters": {"dedup": "normalized", "drop_testbenches": true, "stdcell_keep_prob": 0.1}
}
```

Python:

```python
from config import load_config
from mlops.loading import load_model
from mlops.data import build_text_splits, build_datasets, Collator, length_grouped_batches

cfg = load_config("llada_instruct.json", ["data.subsample=2000"])
train_txt, val_txt = build_text_splits(cfg)          # text only, no model needed
print(train_txt[0]["prompt"][:200], "->", train_txt[0]["response"][:100])

lm = load_model(cfg)
train, val = build_datasets(cfg, lm.tokenizer, lm.instruct)   # input_ids, prompt_len, length
collate = Collator(lm.tokenizer, cfg["objective"]["loss_scope"], cfg["objective"]["pad_policy"])
batch_idx = length_grouped_batches(train["length"], batch_size=4, seed=0)[0]
batch = collate([train[i] for i in batch_idx])        # input_ids, attention_mask, maskable, prompt_len
```

Prompts:

```python
from mlops.data.prompts import EMBED_PRESETS, wrap, chat_wrapper

head, tail, add_bos = wrap("alpaca", tokenizer)       # text before / after the user message
head, tail = chat_wrapper(tokenizer)                  # the same, read from the chat template
EMBED_PRESETS["ppa"]["answer"]                        # 'Predicted post-implementation characteristics of this design:'
```

Inspect what a model will actually see:

```python
row = train[0]
print(lm.tokenizer.decode(row["input_ids"][:row["prompt_len"]]))   # the wrapped prompt
```
