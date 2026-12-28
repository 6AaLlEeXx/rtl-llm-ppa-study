# embedding/ — Verilog → vectors

Shared embedding code. The model-specific part (where the answer is read) comes from
`mlops/encoders/diffusion_rtl/readout.py` or `mlops/encoders/causal_lm/readout.py`.

| folder | file | contents |
|---|---|---|
| `core/` — one chunk → one vector | `embedder.py` | `Embedder`: checks the configuration, picks one part per step, batches (step-by-step docstring and a map of the files) |
| | `family.py` | `Readout` protocol (what `mlops/encoders/<family>/readout.py` provides), capability names and the check |
| | `stats.py` | `EmbedStats`: batches, chunks, answer openings without a module name (written to `meta.json`) |
| `core/input/` — step 1, no model | `layout.py` | `Layout`: prompt templates, the input of one chunk (prompt + code + answer parts, or raw code), the `{module}` opening, `pad`, `overhead_tokens`; tokenizer only |
| | `roles.py` | token roles: PAD, PROMPT, CODE, SLOT (answer), FIELD_BASE + f (property fields) |
| `core/reading/` — steps 2–3 | `hidden.py` | `capture_hidden` (forward hooks, stops after the deepest layer), `resolve_layers` |
| | `reading.py` | step 2: `Reader` (one stopped forward pass, layers pooled and combined), `RobustReader` (masked views averaged) |
| | `pooling.py` | step 3: pooling strategies registered by name (`@pooler`), `pool` |
| | `outputs.py` | step 3: `Outputs` (`main`, normalised) |
| `rtl/` — Verilog designs, no model | `chunking.py` | `load_design`, `module_spans`, `chunk_design` (module-aware) |
| | `yosys.py` | `run_yosys`, `module_contributions`, `chunk_weights`, `stage_design` |
| | `similarity.py` | token 5-gram Jaccard, MinHash/LSH search (`LSHIndex`), near-duplicate groups (`dedup_groups`); used by `tools/leakage.py` and `embed --circuitnet --dedup` |
| `pipelines/` — the commands | `designs.py` | `embed_designs`: the whole-design pipeline behind `cli.py embed` |
| | `circuitnet.py` | `embed_circuitnet`, `load_packages`: `cli.py embed --circuitnet` ([docs/Ru/circuitnet.md](../docs/Ru/circuitnet.md)) |
| | `experiment.py` | `run_experiment`: the embedding experiments (behind `cli.py experiments`): one job loop, a runner per dataset (`Inhouse`, `CircuitNet`) |
| | `jobs.py` | the variants of the experiment (`no_reasoning_jobs`: 01–16, raw code 17–21 and 30, fine-tuning format 22–29, poem control 31–32), pure data |
| | `report.py` | `README.md` / `experiment.json` and `all_designs.npz` of an experiment |
| | `options.py` | command-line options shared by `embed`, `experiments` and `tools/leakage.py` |

`from embedding import Embedder, embed_designs` works as before, and so do the old module paths of `core/`
(`embedding.core.roles`, `embedding.core.hidden`, ...: the same modules, see `compat.py`).

**Adding to `core/`.** Each step is a small part that `Embedder.__init__` picks from the config:

- a pooling strategy: one `@pooler("name")` function in `reading/pooling.py` (and the name in `config.py`'s choices);
- a prompt: one entry in `EMBED_PRESETS` (`mlops/data/prompts.py`) and its name in `config.py`'s choices;
- another way to read the input: a `Reader` subclass in `reading/reading.py`;
- more vectors per item: an `Outputs` subclass in `reading/outputs.py`.

A part that needs something only some model families can do sets `needs = {"<capability>": "<feature>"}`;
`Embedder` checks all parts against the family's `CAPABILITIES` in one place (`family.py`).

## Features

- **Task-aware embeddings.** The code is wrapped in a question (prompt presets `ppa`, `function`, `one_word`, `code_only`, and `poem`, a control that asks for something unrelated to function or PPA), and the vector is read where the model answers:
  - LLaDA uses `k` `[MASK]` answer slots;
  - LLaMA uses the last token.
- **The fine-tuning format** (presets `deeprtl`, `deeprtl_boiler`). The input is exactly how a DeepRTL code → description row looked in fine-tuning: the instruction "Generate a simple yet accurate functional description for the given Verilog code.", a blank line and the code, unfenced, then the answer. `deeprtl_boiler` also writes the description's usual opening, "The module \`<name>\` implements", before the answer slots, so the slots fall on the content words; `<name>` is the chunk's first `module`. A chunk without a `module` header (the later parts of a split module) gets "The module implements"; `meta.json` → `openings_without_module` counts them.
- **Raw code** (`embedding.raw_code`). Only BOS and the code: no chat wrapper, prompt or answer slots. Pool it with `code_mean`, `code_max`, `all_mean`, `last_token` (the last code token: for a causal model the only one that has read the whole design, the usual decoder embedding), or `masked_mean` with robust views; an answer pooling, property fields or a prompt override stop with an error.
- **Layers.** Any layers can be chosen: integers, negative integers, or fractions of depth (`0.75`). Several layers can be averaged or concatenated.
- **Pooling:** `answer`, `code_mean`, `code_max`, `all_mean`, `last_token` (the last non-padding token), `masked_mean` (robust views only: the positions the view masked). Several can be concatenated.
- **Efficient forward pass.** The pass stops after the deepest needed layer, so the LM head is never computed. Batches are packed by a token budget.
- **Module-aware chunking.** Modules are never split while they fit. Oversized modules become full-size windows spread evenly with minimal overlap.
- **Property fields** (optional, LLaDA only): one answer per property (`Function`, `Area`, `Power`, `Timing`, `Congestion`), either averaged (`mean`) or concatenated into one sub-vector per property (`concat`).
- **Robust vectors** (optional, LLaDA only): `num_views` passes, each with a random fraction `mask_temperature` of the `prefix`, `code` or `full` input masked, then averaged. Each view pools what `pooling` says; with `pooling: ["answer"]` the answer positions, or the answer plus masked positions (`pool_over: masked_and_answer`); with `masked_mean` only the masked positions - the states the model is trained on, each predicting its hidden token from the rest. The masks of each chunk are seeded by its own tokens, so a design gets the same vector whatever else is embedded with it (for example with `--only`).
- **Experiment runner** (`cli.py experiments no_reasoning`): 32 variants (01–16 prompts, poolings, layers, fields, robust; 17–21 raw code; 22–29 the fine-tuning format without and with the opening; 30 raw code read at its last token; 31–32 the `poem` control prompt). It loads the model once, writes an index of the results, resumes after interruption and skips finished variants, so adding variants computes only the new ones.
- **Three design vectors:** `mean`, `tokens` (token-weighted) and `yosys` (weighted by synthesised logic, with automatic fallback). Yosys results are cached.

## Examples

Whole designs (RTL-Dataset is cloned automatically):

```bash
python cli.py embed llada_instruct.json                              # uses runs/llada-instruct-lora/final
python cli.py embed embed_robust.json --only FIR_filter,ac97_top
python cli.py embed llada_instruct.json embedding.raw_code=true embedding.pooling='["code_mean"]' --out embeddings/raw
python cli.py embed llada_instruct.json embedding.prompt.preset=deeprtl_boiler --out embeddings/deeprtl_boiler
python cli.py embed llada_instruct.json --model llama                # baseline
python cli.py embed llada_instruct.json --designs /data/my_designs --checkpoint runs/x/best
python cli.py embed llada_instruct.json embedding.layers=[0.5] embedding.pooling='["code_mean"]' --out embeddings/test
```

Property fields and robust vectors:

```bash
python cli.py embed embed_fields.json                     # concat: [Function | Area | Power | Timing | Congestion]
python cli.py embed embed_robust.json                     # 8 masked views, averaged
python cli.py embed llada_instruct.json embedding.robust.enabled=true embedding.robust.maskable=full \
    embedding.robust.pool_over=masked_and_answer embedding.robust.num_views=16 --out embeddings/robust16
```

Robust views of the raw code, pooled over the masked positions:

```bash
python cli.py embed llada_instruct.json embedding.raw_code=true embedding.robust.enabled=true \
    embedding.pooling='["masked_mean"]' --out embeddings/raw_masked
```

CircuitNet 3.0 (2004 designs with RTL and PPA labels; explained in [docs/Ru/circuitnet.md](../docs/Ru/circuitnet.md)):

```bash
python cli.py embed llada_instruct.json --circuitnet "/data/circuitNetv3 2" --limit 500 --package-size 64
python cli.py embed llada_instruct.json --circuitnet "/data/circuitNetv3 2" --dedup   # one design per near-duplicate group (similarity >= 0.8)
python tools/leakage.py "/data/circuitNetv3 2"            # which of them are in DeepRTL
```

Writes `package_<k>.npz` (`ids`, `embeddings`, `embeddings_mean`, `labels`, `label_names`) and
`manifest.jsonl`; rerunning continues, a larger `--limit` adds designs, and other embedding settings
in the same folder are refused. `embedding.pipelines.circuitnet.load_packages(folder)` returns `X, y, ids, label_names`.

Every variant at once (see docs/Ru/2_embedding_experiments.md):

```bash
python cli.py experiments no_reasoning     # best trained LLaDA run, 32 variants, 62 designs
python cli.py experiments no_reasoning llada_instruct.json --pretrained            # the same without fine-tuning
python cli.py experiments no_reasoning llada_instruct.json --pretrained --model llama
python cli.py experiments no_reasoning --model llama             # the same for the baseline
python cli.py experiments no_reasoning --variants 17-32          # only raw code, the fine-tuning format and the poem control
python cli.py experiments no_reasoning --list                    # which jobs and result folders
```

```python
import numpy as np
d = np.load("embeddings/experiments/inhouse/llada-instruct-lora/no_reasoning/all_designs.npz")
d["names"], d["01_answer_ppa__yosys"], d["11_fields_concat__mean"], d["17_raw_code_mean__tokens"]
```

Embed code strings:

```python
from config import load_config
from embedding import Embedder

cfg = load_config("llada_instruct.json")
emb = Embedder(cfg, checkpoint="runs/llada-instruct-lora/final")    # or checkpoint=None for the base model
X = emb.embed_texts([verilog_a, verilog_b])                          # np.ndarray [2, hidden_size], L2-normalised
X @ X.T                                                              # cosine similarities
```

See exactly what the model reads:

```python
ids, roles = emb.build(emb._ids("module inv(input a, output y); assign y = ~a; endmodule"))
print(emb.tok.decode(ids))
```

Chunking and Yosys weights:

```python
from pathlib import Path
from embedding.rtl.chunking import load_design, chunk_design, module_spans
from embedding.rtl.yosys import find_yosys, run_yosys, module_contributions, chunk_weights

d = load_design(Path("cache/RTL-Dataset/designs/ac97_top"), exclude=["latch_map.v"])
chunks = chunk_design(d.text, emb.tok, max_tokens=1024, min_overlap=128)
[(c.line_start, c.line_end, len(c.ids), c.meta.get("split", False)) for c in chunks[:5]]

stats = run_yosys(d.rtl_dir, d.files, d.top, find_yosys(), timeout_s=900)
contrib = module_contributions(stats, metric="cells")        # {'ac97_soc': 1234.0, ...}
w = chunk_weights(d.text, [(c.line_start, c.line_end) for c in chunks], contrib)   # sums to 1
```

Read the outputs:

```python
import numpy as np
d = np.load("embeddings/llada-instruct-lora/llada_instruct/design_embeddings.npz")
names, X = d["names"], d["yosys"]          # also d["mean"], d["tokens"], d["yosys_ok"]
c = np.load("embeddings/llada-instruct-lora/llada_instruct/chunk_embeddings.npz")
c["embeddings"][c["design_index"] == 0]    # the chunk vectors of the first design
```

## Config keys

These live in the `embedding` and `rtl` config sections:

- `embedding.raw_code`, `prompt.preset`, `num_answer_slots`, `layers`, `layer_aggregation`, `pooling`, `token_norm`, `max_tokens_per_batch`
- `embedding.answer_fields.{enabled,names,pooling}`, `embedding.robust.{enabled,num_views,mask_temperature,maskable,pool_over}`

Reasoning before the read (`embedding.mode = "reason"`, `embedding.reasoning`) and in-code comments
(`embedding.comments`) were removed. Run configs saved with them switched off still load; a config
that switches them on stops with a message.
- `rtl.chunk_tokens`, `min_overlap_tokens`, `exclude_files`, `yosys.*`

See the main README, sections 6, 7 and 9.
