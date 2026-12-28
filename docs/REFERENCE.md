# DiffusionRTL — full reference

The complete description of every part of the project. The short version is the
[README](../README.md); a practical guide in Russian is [docs/Ru](Ru/README.md). eNTK kernel regression for PPA (`ppa_kernel/`): [PPA_KERNEL.md](PPA_KERNEL.md).

## 1. Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx needs CUDA ≥ 12.8
pip install -r requirements.txt
huggingface-cli login        # only for the LLaMA baseline (gated model; accept the licence on its HF page)
```

Two environments: `requirements.txt` pins `transformers` 4.38.2, the version the LLaDA authors recommend
for their `trust_remote_code` model file; `requirements-dream.txt` has 4.53.0 for the Dream-family models
(DiffuCoder, Dream-Coder; their code needs ≥ 4.46) and the Qwen2.5-Coder partners. LLaMA-3 works in both.
LLaDA may be used in the Dream environment once `cli.py doctor --model llada-8b-instruct --compare <stamp
from the 4.38.2 environment>` passes there. Models and datasets download on first use.

Then check the setup ([tools/README.md](../tools/README.md)):

```bash
python cli.py doctor         # ~1 min: Python, pinned packages, GPU / CUDA, disk, Hugging Face, Yosys, configs
python cli.py smoke          # 5-15 min: every command, tiny, on the real model (--model both adds LLaMA-3)
python cli.py doctor --model llada-8b-instruct   # model checks on the real weights; train / embed require them
```

**Model checks** (`mlops/loading/contract.py`). A wrong assumption about a model rarely crashes, so every
model is checked once on its real weights in each environment, and `train` / `embed` refuse it until a check
passed for exactly these weights, transformers / torch / peft versions, dtype, quantization, [MASK] id and
prediction position (`model.require_contract=false` overrides; it is then in the run's `config.json`):

| check | what must hold |
|---|---|
| tokens | the [MASK] id is a mask token, agrees with the model config, differs from pad / EOS, has a trained embedding; the outputs cover the vocabulary |
| position | single-token cloze on code: a diffusion model predicts token i at position i (LLaDA) or i−1 (Dream family), as the registry says, by a margin of > 1 nat; a causal model predicts the next token |
| loss | the training objective recovers code tokens (loss < 0.5 × the uniform guess, accuracy ≥ 0.2): random or mis-aligned predictions do not |
| direction | diffusion attention is bidirectional; causal attention is causal |
| padding | outputs do not change with right padding next to a longer sequence (left padding is reported) |
| accounting | the collator / loss count exactly response + EOS as targets, never padding, prompt or position 0 |
| adapter | LoRA attaches to every linear layer of every block, changes the output, reloads identically, and leaves the base unchanged when removed |
| bos | the BOS convention in use (BOS for LLaDA / LLaMA, none for the Dream family) is not clearly worse than the other one on the probes' cloze loss |
| activations | report only: the largest token norm at the embedding layers vs the median (a few huge tokens dominate mean pooling; `embedding.token_norm="layernorm"`) |
| chat, pair | the chat template wraps prompts (end-of-turn token vs EOS reported); the partner tokenizes and wraps identically (warnings otherwise) |
| vectors | probe vectors stored in the stamp; `--compare <stamp>` from another environment must agree (cosine > 0.999) |

Cheap checks run at every load: the [MASK] id against the model config, the prediction position against the
architecture, Dream's attention implementation, and the padding probe.

Changing the code? Run the tests first and after ([tests/README.md](../tests/README.md)):

```bash
python -m pytest tests       # ~1 min, CPU, offline: tiny committed models; golden prompts and vectors
```

## 2. Layout

```
cli.py                 command line: `train` / `embed` / `experiments` (`no_reasoning`, `reasoning`, `comments`, `--simple`) / `features`, `--model llada|llama`;
                       `doctor` / `smoke` (setup check, end-to-end test)
config.py              JSON configs: defaults, presets ("extends"), overrides, baseline swap
compat.py              old import paths of moved modules keep working
plot_metrics.py        plot / compare the metrics of training runs
tools/                 `cli.py doctor` (setup check), `cli.py smoke` (end-to-end smoke test), `leakage.py` (train/test overlap)

mlops/                 data, training, model loading, model families, configs
  configs/               default.json (every key) + presets
  loading/               model + tokenizer, quantization, LoRA / DoRA / full FT, checkpoints
    registry.py            supported models, model family -> code package
    model.py               load_model(), save_trainable(), structural helpers
  data/                  training data
    registry.py            built-in datasets (docs/DATASETS.md)
    prompts.py             prompt styles (Alpaca / chat template), embedding prompt presets
    pipeline.py            load -> clean -> dedup -> split -> tokenize
    batching.py            length-grouped batches, collator (marks target tokens)
  training/              training loop (trainer.py), metric files (metrics.py), optimiser + schedule (optim.py),
                         loss-token matching with the baseline (token_matching.py)
  encoders/              the representations being compared
    diffusion_rtl/         LLaDA-specific code
      objective.py           masked-diffusion loss, likelihood-bound evaluation
      readout.py             [MASK] answer slots
    causal_lm/             causal LMs (LLaMA-3 baseline, RTLCoder), same interface
      objective.py           next-token loss, exact likelihood evaluation
      readout.py             last-token answer
    simple_features/       classical baselines: keyword counts, LSA-style token features,
                           hardware / MasterRTL-style SOG features (`cli.py experiments --simple`)

embedding/             Verilog -> vectors
  core/                  one chunk -> one vector
    embedder.py            Embedder: checks the config, picks one part per step, batches
    family.py              what a model family's readout provides; capabilities; stats.py: counters
    input/                 step 1, no model: layout.py (prompt templates, raw code, the input of a chunk),
                           roles.py (token roles)
    reading/               steps 2-3: hidden.py (hidden-state capture), reading.py (one read or robust views),
                           pooling.py (pooling strategies), outputs.py (output vectors)
  rtl/                   Verilog designs, no model
    chunking.py            design folders -> module-aware chunks
    yosys.py               synthesis-based chunk weights
    similarity.py          code similarity (token 5-gram Jaccard, MinHash/LSH), near-duplicate groups
  pipelines/             the commands
    designs.py             the whole-design pipeline (`cli.py embed`)
    circuitnet.py          CircuitNet 3.0 designs + PPA labels -> resumable packages (`embed --circuitnet`)
    experiment.py          embedding experiments (`cli.py experiments`); jobs.py: their variants,
                           report.py: their index files, options.py: shared command-line options

```

Shared code (`loading`, `data`, `training`, `embedding`) never mentions a model family. It asks
`loading.family_package(family)` for the `objective` (loss + evaluation) and `readout` (where the
embedding answer sits) of `encoders/diffusion_rtl/` or `encoders/causal_lm/`.
What a readout must provide is written down in `embedding/core/family.py` (`Readout`, `CAPABILITIES`).

**Folder guides.** Every folder has a README listing its features, with CLI and Python examples:
[configs](../mlops/configs/README.md) · [loading](../mlops/loading/README.md) · [data](../mlops/data/README.md) ·
[training](../mlops/training/README.md) · [embedding](../embedding/README.md) ·
[diffusion_rtl](../mlops/encoders/diffusion_rtl/README.md) · [causal_lm](../mlops/encoders/causal_lm/README.md) ·
[simple_features](../mlops/encoders/simple_features/README.md) · [encoders](../mlops/encoders/README.md) · [tools](../tools/README.md).
The Python examples assume you run them from the repo root, or have it on `sys.path`.

## 3. Configs and presets

A config contains only the keys it changes; everything else comes from `mlops/configs/default.json`.
A config may build on another one with `"extends"`. Command-line overrides use dotted keys:

```bash
python cli.py train llada_instruct.json training.lr=5e-5 data.subsample=20000
```

Config names are looked up in `mlops/configs/` when they are not a path.

**Training presets** (each one is a separate run in `runs/<run_name>/`):

| preset | model | what changes |
|---|---|---|
| `default.json` | Dream-Coder-7B-Base | LoRA r=32 on all block linears, Alpaca prompt format, DeepRTL functional + specs, leak-safe split, response-only loss; partner Qwen2.5-Coder-7B |
| `llada_base.json` | LLaDA-8B-Base | the former `default.json` model and run name (Alpaca prompt format) |
| `diffucoder_base.json`, `diffucoder.json`, `dream_coder.json`, `dream_coder_base.json` | DiffuCoder-7B-Base / -Instruct, Dream-Coder-7B-Instruct / -Base | DiffuCoder-Base = a second conversion of the same Qwen2.5-Coder-7B; `diffucoder.json` = the previous default |
| `dream_base.json` | Dream-7B-Base | general (non-code) control: Qwen2.5-7B turned into a diffusion model, partner Qwen2.5-7B | the other Dream-family models (partners: Qwen2.5-Coder-7B(-Instruct)) |
| `llada_instruct.json` | LLaDA-8B-Instruct | chat template; **recommended starting point** |
| `llada_instruct_qlora.json` | LLaDA-8B-Instruct | 4-bit base weights (QLoRA), micro-batch 4 |
| `llada_1.5.json` | LLaDA-1.5 | the VRPO-aligned Instruct model |
| `llada_instruct_mixdata.json` | LLaDA-8B-Instruct | DeepRTL + OpenRTLSet + MG-Verilog + VeriThoughts, 6000 steps |
| `quick_test.json` | LLaDA-8B-Instruct | 3000 rows, 40 steps: checks that everything works (~15 min) |
| `legacy_extended.json` | LLaDA-8B-Base | the defaults of the `extended` branch: LLaDA-8B-Base, 1 % row split, `min_chars` 32, all DeepRTL rows, no leak removal, full-sequence loss, loss-token matching, the old validation, last 3 checkpoints. To reproduce or resume an older run: `"extends": ["legacy_extended.json", "<its config>"]` (its config last) |

**Embedding variants.** These extend `llada_instruct.json`, so they reuse its trained weights
and only change how vectors are extracted. Output goes to `embeddings/<run>/<variant>/`.

| preset | embedding strategy |
|---|---|
| `llada_instruct.json` | `ppa` prompt, 8 answer slots, one layer at 75 % depth |
| `embed_function_prompt.json` | functional-description prompt instead of PPA |
| `embed_one_word.json` | PromptEOL-style "in one word:" prompt, 1 answer slot |
| `embed_code_mean.json` | classic mean pooling over code tokens, middle layer |
| `embed_multilayer.json` | answer + code mean, averaged over 3 layers |
| `embed_fields.json` | property fields: one answer per Function/Area/Power/Timing/Congestion, concatenated (LLaDA only) |
| `embed_robust.json` | robust vectors: 8 views with 15 % of the code masked, averaged (LLaDA only) |

Raw code and the fine-tuning (DeepRTL) format have no preset; they are overrides:
`embedding.raw_code=true embedding.pooling='["code_mean"]'` and `embedding.prompt.preset=deeprtl` /
`deeprtl_boiler` (section 6).

**Run every variant at once:** `python cli.py experiments no_reasoning` (add `--model llama` for the
baseline). It finds the trained weights, embeds all 62 designs with every variant, and writes an
index explaining each output folder. See section 6. The classical baselines (keyword counts, token features, hardware / MasterRTL-style SOG features) run as a third experiment, `python cli.py experiments --simple`, into `embeddings/experiments/inhouse/simple_features/` (see `mlops/encoders/simple_features/README.md`).

```bash
python cli.py train llada_instruct.json           # train once
for v in llada_instruct embed_robust embed_one_word embed_code_mean; do
  python cli.py embed $v.json                     # compare strategies on the same weights
done
```

## 4. Training

LLaDA is a *mask predictor*: a bidirectional Transformer trained to fill in masked tokens. For a
sequence with `L` target tokens it draws a mask ratio `t ~ U[ε, 1]`, masks tokens, predicts all
masked tokens at once and minimises

```
L(θ) = − E_t [ (1/t) Σ_i 1[x_t^i = MASK] · log p_θ(x_0^i | x_t) ] / L
```

an upper bound on the per-token negative log-likelihood (LLaDA paper, Eq. 3–5).

`objective` settings:

| key | options | default and rationale |
|---|---|---|
| `loss_scope` | `full`, `response`, `code&response` | **`response`**: LLaDA's SFT recipe (Eq. 5), the conditional bound -log p(response \| prompt): the standard choice and the one reviewers expect. `full` also reconstructs the prompt (including the code); it was the default before (`legacy_extended.json`). `code&response`: the response and the module code inside the prompt, never the instruction or template text, so the code tokens are trained directly without the repeated instruction diluting each row's mean. The code is located as `mlops/data/codekeys.py` reads it (DeepRTL: code2text input, text2code module header; other rows: first module declaration to last `endmodule`); its token range is stored per row (`code_start` / `code_end`, a separate tokenized cache) and needs a fast or byte-level BPE tokenizer (all registered models). `line_level` rows have no module code: response only. |
| `masking` | `exact`, `bernoulli` | **`exact`**: mask exactly `⌈tL⌉` tokens with weight `L/l` (Eq. 6), which has much lower variance. `bernoulli` is Eq. 3. Both are unbiased. |
| `t_sampling` | `stratified`, `uniform` | **`stratified`**: evenly spaced `t` within a micro-batch, for lower gradient variance. |
| `eps` | float | 1e-3, the minimum mask ratio |
| `pad_policy` | `attention_mask`, `eos` | **`attention_mask`**: padding is invisible. `eos` is the paper's SFT padding. |
| `complementary_masks` | bool | **false**. True: every training sequence is used twice in the same forward pass, with a mask M and with its complement, so every target is predicted exactly once per pair (twice the micro-batch in memory). Exact masking draws l ~ U{0..L} with weight (L+1)/l, its complement then has L−l; Bernoulli uses t and 1−t with weights 1/t, 1/(1−t). Both members are unbiased for the same bound. |
| `loss_chunk_tokens` | int or null | **2048**: in training, the vocabulary logits are computed only at the target positions, this many rows at a time and recomputed in the backward pass, instead of B × T × V logits at once (several GB in float32 for 2k tokens) - same loss and gradients (`mlops/loading/head.py`). Checked once against the full logits on the first batch; a model that post-processes its logits stops (set `null`). Evaluation always uses the full logits |
| `eval_masks` | `complementary`, `independent` | **`complementary`**: validation Monte-Carlo draws come in complementary pairs (`eval_mc_samples` counts forward passes, so it must be even); lower variance at the same cost. `independent`: the stratified exact draws used before. |

The rest of the training setup:

- AdamW, no weight decay on norms and biases.
- **Warmup–Stable–Decay** learning-rate schedule, as used for LLaDA; cosine and constant are also available.
- Gradient accumulation and clipping.
- bf16.
- Per-block activation checkpointing.
- CUDA memory in expandable segments (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, set by `cli.py` unless
  the environment sets it): variable sequence lengths otherwise fragment memory into out-of-memory errors.
- Length-grouped batches.
- Exact automatic resume from the latest checkpoint (batch order and random states).
- Config values are validated: a misspelt option (e.g. `training.schedule=linear`) stops with the list of allowed values instead of silently falling back.
- **No silent wrong results.** Each of these stops with an error that says what to do:
  - an unknown setting name (with a "did you mean" hint) or a value of the wrong type;
  - resuming a run with settings that change what is learned (only `max_steps`, logging, evaluation and saving cadence, folders and monitoring may change);
  - `embed` without trained weights (it used to fall back to the pre-trained model);
  - a checkpoint trained on another base model (`model.check_checkpoint_base=false` to allow);
  - experiment / CircuitNet results made with other weights, settings or designs (`--force` recomputes);
  - an automatically found `[MASK]` id that is not a mask token;
  - a diffusion model that attends to padding despite the attention mask (LLaDA's `modeling_llada.py` before October 2025);
  - a data source whose templates name a missing column, that yields no rows, or with more than 1 % malformed / null rows;
  - an input longer than the model context (chunk + prompt + answer opening + slots), for designs and CircuitNet;
  - raw code (`embedding.raw_code`) with an answer pooling, property fields, a prompt override or `robust.maskable = "prefix"`, and `masked_mean` without robust views;
  - a config that switches on the removed reasoning mode or in-code comments;
  - `--only` / `--variants` names that do not exist; experiments end with an error when a variant failed.
- **Provenance.** `runs/<run>/data.json` (rows trained / validated on, with a hash of the rows kept after the
  token-length filter: equal for a LLaDA run and its baseline when they saw the same rows); `meta.json` of
  `embed` records the weights (folder + `weights_stamp`), the resolved prompt style and the RTL-Dataset commit;
  `all_designs.npz` has `<result>__yosys_ok`. Data caches are keyed by the resolved source templates and the
  tokenizer's vocabulary. Designs are read from `.v` and `.sv` files (RTL-Dataset: 62 designs).

**Validation.** Validation is 2 % of the modules (about 3,000 rows of DeepRTL; `data.val_fraction`). The periodic
evaluations use a fixed subset of `training.eval_rows` (512) rows, balanced over the DeepRTL categories, the same rows
every time; the final evaluation uses every validation row (`training.final_eval_full`). With several categories every
metric is also reported per category (`nll_bound_specs`, `acc_functional`, ...), from the same forward passes as the
overall value. `runs/<run>/data.json` lists the rows per category of both. `eval_rows: null` evaluates the first
`eval_max_batches` batches of all rows, as before.

**Curriculum** (`data.deeprtl.curriculum`, e.g. `["functional", "specs"]`): the categories are trained one after
another, each for `training.epochs` passes; with `data.deeprtl.replay` r every later stage also gets r × its size of
rows from earlier stages. One learning-rate schedule spans all stages; `metrics/train.csv` has the stage number;
a resume continues inside the same stage. A `training.max_steps` that would cut the curriculum stops (set it to
null), and so does resuming with another plan.

**Matching the baseline's loss tokens** (`training.match_arm_token_count`, default **off**; on in `legacy_extended.json`).
On the same batch LLaMA gets a loss on every target token, while LLaDA only gets one on the
tokens it masked in that draw (about half). With matching on, LLaDA's gradient accumulation is
scaled so that each update has, in expectation, as many loss tokens as the baseline's:

- **The factor** = E[baseline loss tokens] / E[LLaDA loss tokens] per micro-batch, estimated at
  start-up on `match_estimate_batches` (512) real training micro-batches, 8 noise draws each. It
  calls each objective's `loss_positions`, which for LLaDA runs the training noise process itself,
  so it needs no model and stays correct for any future masking or t-sampling scheme. It is about
  1.9–2.0 and is written to `runs/<run>/token_matching.json`.
- **`grad_accum = round(grad_accum_steps × factor)`**: 16 → about 31 by default. The number of
  optimizer steps, the LR schedule, `warmup_steps`, `log_every`, `eval_every` and `save_every`
  stay exactly those of the baseline.
- **Data and compute.** LLaDA therefore sees about `factor` times more sequences and passes over
  the data more often (with fresh masks each time), at about `factor` times the compute per step.
- **Scope.** Only LLaDA is affected; `--model llama` ignores the setting. Set it to `false` for
  the old behaviour (same batches as LLaMA). `quick_test.json` turns it off.

**Batch arithmetic.** One optimizer step = `micro_batch_size × grad_accum` sequences. The number of
steps is `min(max_steps, epochs × ⌈rows / micro_batch_size⌉ // grad_accum_steps)`, always computed
with the configured `grad_accum_steps`, so a matched LLaDA run makes as many updates as the
baseline and simply starts another epoch when it runs out of data (`epoch` then exceeds `epochs`).
Both values must be integers ≥ 1; 1 means no accumulation.

**Token budget** (`training.max_tokens_per_micro_batch`, default `null` = off). The rows of each step (the same
`micro_batch_size × grad_accum` rows) are packed into micro-batches whose padded size (rows × longest padded row)
stays within the budget, longest rows first (`mlops/data/batching.py`, `pack_by_tokens`; plan in
`mlops/training/curriculum.py`, `step_plan`). A micro-batch's loss is a mean over its rows, so each is weighted
by its rows / the step's rows: the step's gradient is the same as without a budget (up to floating-point order),
in fewer, fuller forward passes. Off, the loop is exactly the one before (golden vectors and exact resume are
unchanged). `python cli.py vram [config]` (`tools/vram_check.py`) measures the peak memory of one training
pass at growing budgets, for rows of `max_length` and of 256 tokens, and prints the largest budget that keeps
15 % of the GPU free (`--margin`); with `objective.complementary_masks` the measured pass is the doubled one.

`training.eval_max_tokens_per_micro_batch` (default `null`) does the same for the evaluations: the periodic and
final evaluation rows are packed by tokens instead of `micro_batch_size` rows. The same rows are evaluated and
the sums are exact, so the metrics are the same in expectation (the random evaluation masks fall differently,
so the numbers are not bit-identical to a run without it). Evaluation computes the full logits but no
backward pass; `python cli.py vram --eval` measures it.

**Metrics** are written to `runs/<run>/metrics/{train,eval,final_eval}.{jsonl,csv}`:

- **train:** `loss`, `acc` (accuracy on masked tokens), `mask_ratio`, `lr`, `grad_norm`, `tokens_per_s`, `max_mem_gb`,
  and the token counters `loss_tokens` (tokens with a loss per update: masked tokens for LLaDA, all targets for LLaMA),
  `loss_tokens_total`, `target_tokens_total`, plus `epoch` (fractional) and `elapsed_s`.
- **eval:** `nll_bound`, `ppl_bound = exp(nll_bound)` (an upper bound on perplexity, since a diffusion LM has no exact likelihood), `acc`, and `ce_t0..ce_t4` (cross-entropy at mask ratios 0–20 %, …, 80–100 %).

Eval rows also carry `loss_tokens_total`, `epoch` and `elapsed_s`. Evaluation runs at step 0 as a
baseline and uses fixed seeds.

**Plots.** `plot_metrics.py` draws loss, validation NLL, accuracy, LR, gradient norm, throughput
and loss tokens for one or more runs, and prints a summary table (best and final validation, loss
tokens, hours, accumulation):

```bash
python plot_metrics.py runs/llada-instruct-lora runs/llada-instruct-lora-llama3 --x tokens
python plot_metrics.py runs --x time --out plots/all.png      # every run; --x step|epoch|tokens|time
python plot_metrics.py runs/x --panels loss,val_nll --smooth 0.95 --html plots/x.html   # html needs plotly
```

**Live monitoring.** `training.wandb.enabled=true` also sends every metric to Weights & Biases
(`pip install wandb`, `wandb login` once); see `mlops/training/README.md`.

**Checkpoints** are saved as `checkpoints/step_*` (with optimizer state, for resuming), `best/`
(lowest validation NLL) and `final/`. Only trained weights are stored: the LoRA adapter, or the
unfrozen tensors.

**Which weights** embedding, the experiments and the PPA kernel use when none is given: the run's `final/`, else
`best/`, else they stop (`mlops/loading/weights.py`); a `checkpoints/step_*` folder is used only when passed with
`--checkpoint`. (From 31 October to 6 November 2026 `best/` came first and the experiments fell back to the newest
`step_*`; before that `embed` took `final/` first and the experiments `best/`.) Every output records them under
`weights` (in `meta.json`, `experiment.json` and the PPA kernel's `results.json`), next to the fingerprint:

| key | meaning |
|---|---|
| `weights` | `final`, `best`, `step_N`, another folder's name, `pre-trained` or `inference-only` |
| `checkpoint`, `weights_stamp` | the folder and the short id of its files |
| `model`, `hf_id`, `model_path` | the model, its Hugging Face id and the local copy, if any |
| `run` | the run's `name`, `step` and `epoch` of these weights, `val` (validation metric at that step; `final_eval` for `final/`), `grad_accum`, `token_factor` and `kept_rows_hash` (null where an older run lacks them) |
| `code`, `date` | the git commit (and whether tracked files had uncommitted changes) and when the output was written |

**Fine-tuning methods on one RTX 5090 (32 GB):**

| method | `finetune` settings | notes |
|---|---|---|
| LoRA (default) | `method: lora` | 16 GB of bf16 weights. Adapters on every linear inside the blocks, found structurally. LLaDA calls both the MLP output and the LM head `ff_out`, so a name list would also adapt the 126k-row head. |
| DoRA | `method: dora` | slightly better, slower |
| QLoRA | `quantization: 4bit` | ~5 GB of weights (NF4, double quantization) |
| partial full FT | `method: full`, `full.trainable_last_n_layers: 4` | unfreezes the top blocks only |
| full FT | `method: full` | needs ≥ 100 GB with AdamW; not for one 5090 |

## 5. Prompts

Both training data and embeddings use the same prompt style (`prompt_style`):

- **`auto`** (default) uses the model's **chat template** for instruct models and the **Alpaca** format for base models. Base LLMs have seen the Alpaca layout countless times, so it gives a clear task/answer structure.
- **`plain`** is the bare text.

A model can set its own meaning of `auto` in the registry: RTLCoder uses `plain`, the format it was
trained on.

Embedding prompts come from presets in `mlops/data/prompts.py` (`embedding.prompt.preset`). Any of
`head`, `tail` and `answer` can be overridden in the config. The default `ppa` preset, for a base
model, renders as:

~~~
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
You are an expert VLSI physical-design engineer who can estimate implementation results directly from RTL. Study this Verilog design:

```verilog
<CODE>
```

From the RTL above, infer what the design functionally does and predict its post-implementation
characteristics: area, power, critical-path timing, routing congestion and resource usage. Be as accurate as possible.

### Response:
Predicted post-implementation characteristics of this design:[MASK][MASK]…
~~~

The presets are `ppa` (default), `function`, `one_word` (PromptEOL-style), `code_only` (an
ablation with no instructions), `poem` (a control: "Write an inspiring poem about this module:", a
request unrelated to function or implementation - if it predicts PPA as well as `ppa`, the wording does
not matter), and two in the fine-tuning format (below): `deeprtl` and `deeprtl_boiler`.

**The fine-tuning format** (`deeprtl`, `deeprtl_boiler`). The input is exactly how a DeepRTL code →
description row looked in training: the instruction, a blank line and the code, without a fence. With
`deeprtl_boiler` the answer opens with the descriptions' usual first words, so the answer slots fall on
the content (57 % of DeepRTL's short descriptions start "The module \`NAME\` implements a"):

~~~
<chat header>Generate a simple yet accurate functional description for the given Verilog code.

module counter (...);
...
endmodule<end of turn><assistant header>The module `counter` implements[MASK][MASK]…
~~~

`counter` is the name of the chunk's first `module`. A chunk without a `module` header (the later
windows of a module too long for one chunk) gets "The module implements"; `meta.json` →
`openings_without_module` says how many.

**Raw code** (`embedding.raw_code = true`). Only `[BOS]` and the code: no chat wrapper, prompt or
answer slots, the input LLaDA saw in pre-training. The code tokens are pooled (`code_mean`, `code_max`,
`all_mean`, `last_token`, or with robust views `masked_mean`); the `embedding.prompt` settings are not used.
`last_token` on raw code is the usual decoder embedding: for a causal model the last code token is the
only one that has read the whole design.

## 6. Embeddings

`embedding/core/embedder.py` starts with a step-by-step explanation; here is the short version. The
model reads `[prompt] [code] [question] [answer opening]`, and we read its hidden states where the
answer goes:

- **LLaDA:** `k` `[MASK]` "answer slots" follow the answer opening (`num_answer_slots`, default 8). LLaDA is trained to make a mask's hidden state predict the token that belongs there, so the slots hold its answer in vector form. This is the diffusion counterpart of PromptEOL.
- **LLaMA:** the last input token, which has seen everything and predicts the first answer token. This is standard PromptEOL.

The two models see identical text up to that point.

With raw code there is no answer position: the code tokens are pooled. Reasoning written before the
read (`embedding.mode = "reason"`) and in-code comments (`embedding.comments`) were removed; old run
configs that leave them off still load, and old results made with them are not reused for anything else.

**Layers:** `[0.75]` by default, meaning one block at 75 % depth. The field accepts integers,
negative integers and fractions of depth, and several layers can be averaged or concatenated.
Intermediate layers usually transfer better than the last one.

**Pooling options:** `answer` (default), `code_mean`, `code_max`, `all_mean`, `last_token` (the last
non-padding token) and `masked_mean` (robust views only: the positions the view masked). When several are listed, their vectors are concatenated.

**Property fields** (`embedding.answer_fields`, off by default, LLaDA only). The answer becomes several
labelled fields, each with its own answer positions:

~~~
...design:
Function:[MASK]×k
Area:[MASK]×k
Power:[MASK]×k
Timing:[MASK]×k
Congestion:[MASK]×k
~~~

- **LLaDA only.** LLaDA fills all fields in one pass, and every field sees the others and the whole code. A causal model would have to read all labels in one pass with no values between them, which corrupts their states, so LLaMA does not support fields.
- **`pooling: "mean"`** averages all field answers into one vector of hidden size.
- **`pooling: "concat"`** averages each field separately and concatenates them in field order (5 × hidden size). This gives one sub-vector per property.
- The labels come from `names`.

**Robust vectors** (`embedding.robust`, off by default, LLaDA only). The input is embedded
`num_views` times. In each view a random fraction `mask_temperature` of the `maskable` part
is replaced by `[MASK]`:

- `maskable` is `prefix` (the instruction before the code), `code`, or `full` (all text except BOS and the answer slots).
- The views are averaged into one vector.
- `pool_over: "answer"` pools only the answer positions in each view.
- `pool_over: "masked_and_answer"` also includes the masked positions. With `concat` fields, their mean is appended as an extra block.
- The pooling `masked_mean` pools only the masked positions: the states the model is trained on, each predicting its hidden token from the rest. With raw code (`maskable: "code"`) this is LLaDA's own pre-training task.

LLaDA was trained to work from partially masked input, so this is principled test-time
augmentation. The masks are seeded, so results are reproducible. The cost is `num_views` forward
passes per chunk.

**Embedding experiment.** `python cli.py experiments no_reasoning [--model llada|llama|<name>] [--dataset inhouse|circuitnet]`, logic in
`embedding/pipelines/experiment.py` (the name is kept from when reasoning variants existed; the
`reasoning` and `comments` experiments were removed):

- 01–16: prompts, poolings, layers, property fields, robust vectors, answer + code mean.
- 17–21: raw code: code mean and max at 75 % depth, code mean at 50 %, robust views pooled over the masked positions (`masked_mean`) and over all code positions.
- 22–29: the fine-tuning format, each in two forms, `deeprtl_no_boiler_*` (no answer opening) and `deeprtl_boiler_*` ("The module \`<name>\` implements"): answer slots, code mean, robust masked + answer, robust masked only.
- 30: raw code read at its last token (`last_token`), the standard embedding of a causal model; it runs for both families.
- 31–32: the `poem` control prompt: answer slots, and code mean.
- `--variants` takes names, numbers and ranges (`--variants 17-32`).

The script:

1. **Find the weights:** that config's run, or the lowest-NLL run of the family in `runs/`; then `final/`, else `best/`, else stop (a `checkpoints/step_*` folder only with `--checkpoint`). With `--pretrained`, the config's model is used as is (no fine-tuning, nothing to train first), and results go to `embeddings/experiments/inhouse/<model>-pretrained/`; for example `python cli.py experiments no_reasoning llada_instruct.json --pretrained [--model llama]`.
2. **Load the model once** and run every job over all designs.
3. **Write** to `embeddings/experiments/inhouse/<run_name>/no_reasoning/` (a mid-training checkpoint given with
   `--checkpoint runs/<run>/checkpoints/step_000500`: `.../<run_name>/step_000500/no_reasoning/`, one folder per
   checkpoint of a sweep):
   - one folder per result;
   - an auto-generated `README.md` table (description, settings, dimensions, run time);
   - `experiment.json`;
   - `all_designs.npz` with `<result>__<mean|tokens|yosys>` (`/` in result names becomes `.`).

Variants a model family cannot run are marked as skipped. Finished jobs are skipped on a rerun, so
an interrupted experiment just continues, and rerunning after new variants were added computes only
those. Results written before a setting was added or removed (`embedding.raw_code`; the removed
`mode` / `reasoning` / `comments`) are still recognised as made with the same settings
(`designs.comparable_embedding`); results that really used reasoning or comments are not. The
`ppa_kernel` caches keep their keys too (`designs.cache_fingerprint`). Robust
variants cost `num_views` (8) forward passes per chunk.

**Choosing the model.** `--model llada` (default) is the config's model, `--model llama` its LLaMA
partner, and any other value a registry name, HF id or path (`--model rtlcoder`, `--model llada-1.5`).
Trained weights are only used when the run was trained on that model; otherwise the command stops
and asks for `--pretrained`. Inference-only models (RTLCoder) are always pre-trained. `model.path=...`
still points to local weights.

**Datasets.** `--dataset inhouse` (default) is RTL-Dataset (`--data-dir` = another folder of designs).
`--dataset circuitnet --data-dir <folder>` runs the same jobs on CircuitNet 3.0's designs, with PPA
labels. Inhouse results go to `embeddings/experiments/inhouse/<run>/no_reasoning/`. `--limit`, `--package-size` and `--dedup [--dedup-threshold
--dedup-keep]` work as in `cli.py embed --circuitnet`. Results go to
`embeddings/experiments/circuitnet[_dedup0.8]/<run>/no_reasoning/<result>/` as resumable packages (one
folder per result), and `all_designs.npz` holds `ids`, `labels`,
`label_names` and `<result>__<tokens|mean>` with rows sorted by id. An interrupted job resumes from
its last package.

```bash
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir /data/circuitNetv3 --dedup
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir /data/circuitNetv3 --pretrained --model llama
python cli.py experiments no_reasoning --model rtlcoder --dataset circuitnet --data-dir /data/circuitNetv3 --variants 17-32
```

## 7. `cli.py embed`: whole designs

For every design folder (cloned from
[RTL-Dataset](https://github.com/NZheludkov/RTL-Dataset/tree/main/designs) unless you pass
`--designs`), the script does the following:

1. **Read files.** It takes all `.v` files of `rtl/`, sorted, each preceded by `// file: <path>`. It skips `latch_map.v`, a Yosys techmap that is identical in every design, and byte-identical duplicates.
2. **Chunk by module.** The text is split into units: one `module … endmodule` plus the text before it (headers, includes, comments). Whole units are packed into chunks of at most `chunk_tokens` (1024) code tokens, so a module is never split while it fits. A unit that is too large on its own becomes windows that are all exactly `chunk_tokens` long. The windows are spread evenly with the smallest overlap that is at least `min_overlap_tokens`.
3. **Embed** each chunk with the `embedding` strategy.
4. **Aggregate** the chunks into a design vector in three ways, all saved:
   - `mean`: plain average.
   - `tokens`: weighted by token count.
   - `yosys`: weighted by synthesised logic (below).

**Yosys weights.** Yosys synthesises the design to generic gates (`synth -top`). Each module
contributes `instances × own cells`, spread over its source lines. A chunk's weight is the sum
over its lines, passed through `sqrt` and smoothed. Code that produces no hardware gets close to
zero weight, while small modules that are instantiated many times count as often as they appear
in silicon. If `yosys` is missing, the pip-installable `yowasp-yosys` is used instead. If
synthesis fails, the design falls back to `tokens` weighting and the error is recorded. Results
are cached in `cache/yosys/`.

With `--pretrained` (or `--checkpoint none`) the pre-trained model is embedded, LLaDA or, with
`--model llama`, its LLaMA partner; outputs then go to `embeddings/<model>-pretrained/` so they never
mix with a fine-tuned run's. This works for `--circuitnet` too, and `cli.py experiments` has the same flag.

**CircuitNet strategies.** `--circuitnet` uses the config's embedding strategy exactly like design
embedding: pick a preset (`embed_robust.json`, `embed_code_mean.json`, ...) and/or dotted overrides.
Each strategy writes to its own resumable folder, `embeddings/<run>/circuitnet/<config>[__<overrides>]/`
(e.g. `llada_instruct__layers=0.5`).

Outputs in `embeddings/<run_name>/<config name>/`:

- `design_embeddings.npz`: `names`, `mean`, `tokens`, `yosys`, `yosys_ok`.
- `chunk_embeddings.npz`: every chunk vector, with its design index, tokens, line range and Yosys weight.
- `meta.json`: per design, the files, top module, chunk counts, Yosys status and module contributions; `weights`: which
  weights made the vectors (see "Which weights" below).

## 8. The autoregressive partner (`mlops/encoders/causal_lm/`)

`python cli.py train|embed|experiment ... --model llama` takes
**the same config** as the LLaDA commands and changes only what has to change:

| | LLaDA | LLaMA baseline |
|---|---|---|
| model | `model.name` | its partner from `baseline.model` (`auto`: the registry partner - LLaDA Base / Instruct → Meta-Llama-3-8B / -Instruct; DiffuCoder / Dream-Coder Base / Instruct → Qwen2.5-Coder-7B / -Instruct) |
| objective | masked diffusion ELBO | next-token cross-entropy |
| target tokens, normalisation | `loss_scope`, per-sequence mean | identical |
| loss tokens per update | masked targets × matched accumulation (`match_arm_token_count`) | all targets |
| data, split, prompts, LoRA, optimizer, schedule, batch, steps | — | identical |
| answer vector | mean of `k` answer slots | last token |
| outputs | `runs/<run>/`, `embeddings/<run>/…` | `runs/<run>-llama3/` for LLaMA-3 partners, `runs/<run>-qwen2.5-coder-7b(-instruct)/` for Qwen (`baseline.run_suffix: auto`) |

The baseline's `nll`/`ppl` are exact, while LLaDA's are upper bounds, so the likelihood comparison
is conservative for LLaDA. LLaMA-3 (not 3.1) is used because 3.1 needs a newer `transformers`
than LLaDA's code supports.

### Dream-family diffusion models: DiffuCoder, Dream-Coder

`diffucoder-7b-base` / `-instruct` (apple/DiffuCoder-7B-*, Apple research licence) and `dream-coder-7b-base` /
`-instruct` (Dream-org/Dream-Coder-v0-*-7B, Apache 2.0) are Qwen2.5-Coder-7B turned into masked-diffusion models;
`dream-7b-base` (Dream-org/Dream-v0-Base-7B, Apache 2.0) is Qwen2.5-7B turned into one, the general-model control
with partner `qwen2.5-7b`.
**The Base pairs (Dream-Coder-7B-Base, the default, and DiffuCoder-7B-Base ↔ Qwen2.5-Coder-7B) are the exact
diffusion-vs-autoregressive comparison** - two independent conversions of one AR model;
the Instruct models were instruction-tuned on different data (DiffuCoder on OpenCoder SFT, Qwen with its own
SFT + RL). What differs from LLaDA, and how the code handles it (`mlops/loading/dream.py`, checked against
Dream's own SFT trainer):

- **Predictions sit one position early.** The network predicts token i at position i − 1 (kept from the AR
  model). A forward hook re-aligns the logits exactly as their trainer does, so the loss, evaluation and checks
  are the LLaDA code; position 0 is never a target. Hidden states are not shifted: answer slots and
  `masked_mean` read the state one position before each slot / masked token (`PoolContext.shift`).
- **Attention mask.** Their code passes the mask to attention as given, and copies of the code differ in how
  they convert it. We build the pairwise bool mask `[B, 1, T, T]` (real × real, plus each position seeing
  itself) and positions counted over the real tokens. Dream's layers always run SDPA, whatever
  `attn_implementation` says; its manual formula, which *adds* the mask (a bool mask would hide nothing), runs
  only when attention weights are requested, so the hook stops on `output_attentions` with a padded batch.
  Tests run both code variants; the padding probe at every load checks the real one.
- **Tokens.** `<|mask|>` (151666) is read from the tokenizer and checked against the model config. The
  tokenizer names a BOS (`<|beginoftext|>`, 151665) but sets `add_bos_token: false`, and the models were trained
  without it; the registry's `"bos": false` removes it on loading (also for an unregistered Dream model), so no
  row or embedding input starts with it; doctor's `bos` check measures both conventions. EOS = pad =
  `<|endoftext|>`.
- **End of a response.** Dream / Dream-Coder SFT appends EOS to the response, as our pipeline does.
  DiffuCoder-Instruct was tuned with Qwen's ChatML template (turns end with `<|im_end|>`) and its own filler
  `<|dlm_pad|>` (151667): the registry's `end_token` / `fill_token` make chat-style rows end with `<|im_end|>`
  and, with `pad_policy = "eos"`, pad with `<|dlm_pad|>`. The end token is checked against the chat template
  when the tokenizer loads; a mismatch stops.
- **Context.** The registry's `context` is the longest sequence a model was trained on (LLaDA 4096, Dream-7B
  2048, DiffuCoder 4096, Dream-Coder-Instruct 4000); training with a larger `data.max_length`, or any longer
  forward pass, stops with an error.
- **KV cache.** Dream-Coder's `config.json` says `use_cache: true`. Their code turns the cache off under
  gradient checkpointing in training; loading turns it off too, and `dream.prepare` stops if it is on.
- **Padding.** Dream's SFT trains with fixed-length sequences whose visible padding is a target; we hide
  padding and give it no loss (right for embeddings, different from their recipe; `pad_policy = "eos"`
  reproduces it).
- **Weighting.** Dream's SFT normalises by the number of masked tokens and uses 1/t or CART weights; we
  keep the ELBO estimate normalised per sequence, the same objective as for LLaDA.

The full analysis with the developers' code: [docs/Ru/7_dream_diffucoder.md](Ru/7_dream_diffucoder.md) (Russian).

### RTLCoder (inference only)

[RTLCoder](https://github.com/hkust-zhiyao/RTL-Coder) models are causal LMs already fine-tuned
for Verilog generation, so they run through the same `mlops/encoders/causal_lm/` code and every embed
command works with them. They are registered as **inference-only**: `train` refuses them, a
configured checkpoint is ignored, and experiments use their own weights without `--pretrained`.

| name | HF id | |
|---|---|---|
| `rtlcoder` (= `rtlcoder-deepseek`) | `ishorn5/RTLCoder-Deepseek-v1.1` | DeepSeek-Coder-6.7B base, the stronger one (default) |
| `rtlcoder-mistral` | `ishorn5/RTLCoder-v1.1` | Mistral-7B base |

Any preset works with `model.name=rtlcoder`; its embeddings then go to
`embeddings/RTLCoder-Deepseek-v1.1/<preset>/`, never into the preset's LLaDA run. Their `auto` prompt style is `plain`. Per-field and robust embeddings need
`[MASK]` and are skipped, as for LLaMA.

```bash
python cli.py embed rtlcoder.json                                   # preset: model.name=rtlcoder
python cli.py embed rtlcoder.json --circuitnet /data/circuitNetv3
python cli.py embed embed_one_word.json model.name=rtlcoder         # any preset's strategy with RTLCoder
python cli.py embed embed_one_word.json model.name=rtlcoder model.path=/data/RTLCoder-Deepseek-v1.1   # local weights
python cli.py experiments no_reasoning rtlcoder.json                 # -> embeddings/experiments/inhouse/RTLCoder-Deepseek-v1.1/
python cli.py experiments no_reasoning rtlcoder.json model.name=rtlcoder-mistral
python cli.py smoke rtlcoder.json                                   # embed + experiments, no training
```

## 9. Config reference

| key | default | meaning |
|---|---|---|
| `run_name`, `output_dir`, `embeddings_dir`, `seed` | `dream-coder-base-lora`, `runs`, `embeddings`, 42 | relative folders are inside the repo |
| `prompt_style` | `auto` | `auto` \| `alpaca` \| `chat` \| `plain`, for training and embedding |
| `model.name` | `dream-coder-7b-base` | registry name (`llada-8b-base/-instruct`, `llada-1.5`, `llada-moe-7b-a1b-base/-instruct`, `diffucoder-7b-base/-instruct`, `dream-coder-7b-base/-instruct`, `dream-7b-base`, `qwen2.5-7b`, `qwen2.5-coder-7b(-instruct)`, `llama-3-8b(-instruct)`, `rtlcoder`), HF id or path |
| `model.merge_lora` | `true` | inference: fold the LoRA adapter into the (bf16) weights, faster; `false` keeps it as a separate float32 path, exactly as trained |
| `model.check_checkpoint_base` | `true` | stop when a checkpoint was trained on another base model than the one loaded |
| `model.path` | `null` | local folder with `model.name`'s weights (config, tokenizer, safetensors); the registry settings of `model.name` still apply |
| `model.family` | `auto` | `diffusion` \| `autoregressive`; `auto` uses the registry or the name |
| `model.dtype`, `auto_class`, `mask_token_id`, `gradient_checkpointing` | `bfloat16`, `auto`, `auto`, `true` | |
| `model.prediction_shift` | `auto` | where a diffusion model predicts token i: 0 = at i (LLaDA), 1 = at i−1 (Dream family); `auto` = registry / architecture; must be set for unknown architectures (measured by `doctor --model`) |
| `model.require_contract` | `true` | refuse a model that has not passed `cli.py doctor --model` with these weights in this environment |
| `baseline.model`, `baseline.path`, `baseline.run_suffix` | `auto`, `null`, `auto` | baseline model, its local weights folder, and output suffix (`auto`: `-llama3`, or `-<partner>` for registry partners such as Qwen2.5-Coder) |
| `finetune.method`, `quantization` | `lora`, `none` | `lora` \| `dora` \| `full`; `none` \| `4bit` \| `8bit` |
| `finetune.lora.r/alpha/dropout/use_rslora/target_modules` | 32 / 64 / 0.05 / false / `auto` | |
| `finetune.full.trainable_last_n_layers`, `train_embeddings` | `null`, false | |
| `data.sources` | `["deeprtl"]` | see docs/DATASETS.md |
| `data.max_chars`, `max_length` | 6000, 2048 | text-level filter (shared by both models), then a token-level drop |
| `data.val_fraction`, `subsample`, `num_proc`, `cache_dir` | 0.02, null, 8, `cache` | |
| `data.split_by` | `similarity` | `similarity`: a random `val_fraction` of the modules is validation (all rows of a module on one side) and training modules with token 5-gram Jaccard ≥ `split_threshold` to any validation module are dropped; `module`: the same without that purge; `row`: the last rows after shuffling (the old default) |
| `data.split_threshold`, `split_min_tokens` | 0.8, 30 | `similarity` split: near-copy threshold; shorter modules are not searched for near-copies (exact copies still share a group) |
| `data.deeprtl.categories` | line_level 0, functional 1, specs 1 | share of each DeepRTL category's training rows to keep (0: not used at all, not even in validation); rows chosen by a hash of their text |
| `data.deeprtl.mix_share`, `curriculum`, `replay` | null, `mix`, 0 | target shares of the final mix instead of fractions; an order of categories trained one after another; share of earlier stages replayed in later ones. `data.deeprtl = null`: DeepRTL rows without categories |
| `data.cross_leak.targets`, `threshold`, `min_tokens` | `{"circuitnet": "data/circuitNetv3"}`, 0.8, 30 | remove training module groups that are near-copies of an evaluation design; a missing folder stops; `{}` turns it off |
| `data.length_filter_models` | `[]` | also drop rows too long for these models' tokenizers, so LLaDA and its baseline keep the same rows |
| `data.filters.min_chars/dedup/drop_testbenches/stdcell_keep_prob` | 0 / `normalized` / true / 0.1 | `min_chars` was 32 (it dropped most of DeepRTL's short line descriptions) |
| `objective.*` | see section 4 | `masking`, `t_sampling`, `eps` apply to LLaDA only |
| `training.lr/weight_decay/betas/optimizer` | 1e-4 / 0.01 / [0.9, 0.95] / `adamw` | `adamw_8bit`, `paged_adamw_8bit` also available |
| `training.schedule/warmup_steps/decay_fraction/min_lr_ratio` | `wsd` / 100 / 0.1 / 0.1 | |
| `training.micro_batch_size/grad_accum_steps/max_steps/epochs` | 2 / 16 / 3000 / 1 | integers ≥ 1; steps per section 4 |
| `training.max_tokens_per_micro_batch` | `null` | padded tokens per micro-batch (≥ 8); packs each step's rows, same gradient; `cli.py vram` finds a value |
| `training.eval_max_tokens_per_micro_batch` | `null` | the same for the evaluation rows; `cli.py vram --eval` finds a value |
| `training.match_arm_token_count/match_estimate_batches` | false / 512 | diffusion only: scale grad accumulation to the baseline's expected loss tokens |
| `training.log_every/eval_every/save_every/eval_at_start` | 10 / 250 / 500 / true | |
| `training.eval_rows/final_eval_full` | 512 / true | periodic evaluation on a fixed, category-balanced subset; final evaluation on every validation row (null / false: the old `eval_max_batches` batches) |
| `training.eval_max_batches/eval_mc_samples/final_eval_mc_samples` | 50 / 4 / 8 | Monte-Carlo samples are forward passes per batch (even with complementary eval masks) |
| `training.keep_last_checkpoints/resume/tensorboard/num_workers/max_grad_norm` | null / true / false / 2 / 1.0 | null keeps every checkpoint |
| `training.wandb.enabled/project/entity/mode/group/tags` | false / `llada-rtl` / null / `online` / null / [] | live monitoring with Weights & Biases (`wandb login` once); `offline` stores locally for `wandb sync` |
| `embedding.checkpoint` | `auto` | `auto` = this run's `final/` (else `best/`), the same weights as the experiments; a path; or `null` for the pre-trained model |
| `embedding.raw_code` | false | true: only `[BOS]` + code, no prompt or answer slots; pool `code_mean` / `code_max` / `all_mean` / `last_token` / `masked_mean` |
| `embedding.prompt.preset/head/tail/answer` | `ppa` / null… | `ppa` \| `function` \| `one_word` \| `code_only` \| `poem` \| `deeprtl` \| `deeprtl_boiler`; see section 5 |
| `embedding.num_answer_slots` | 8 | LLaDA's `[MASK]` answer slots |
| `embedding.layers/layer_aggregation/pooling/token_norm/normalize` | [0.75] / `mean` / [`answer`] / `none` / true | pooling: `answer` \| `code_mean` \| `code_max` \| `all_mean` \| `last_token` \| `masked_mean` |
| `embedding.answer_fields.enabled/names/pooling` | false / [Function, Area, Power, Timing, Congestion] / `mean` | `mean` \| `concat` |
| `embedding.robust.enabled/num_views/mask_temperature/maskable/pool_over` | false / 8 / 0.15 / `code` / `answer` | `prefix` \| `code` \| `full`; `answer` \| `masked_and_answer` |
| `embedding.max_tokens_per_batch` | 16384 | |
| `embedding.mode/reasoning/comments`, `experiments` | removed | accepted in old run configs while off (`mode: direct`, comments off); switched on they stop |
| `rtl.designs_dir/repo_url/exclude_files/dedupe_identical_files` | null / RTL-Dataset / [`latch_map.v`] / true | |
| `rtl.chunk_tokens/min_overlap_tokens/normalize_chunks/out_dir` | 1024 / 128 / true / `auto` | |
| `rtl.yosys.enabled/binary/metric/transform/smoothing/timeout_s/workers` | true / `auto` / `cells` / `sqrt` / 0.05 / 1800 / 4 | |

## References

- Nie et al., *Large Language Diffusion Models* (LLaDA), 2025; Zhu et al., *LLaDA 1.5* (VRPO), 2025.
- Wu et al., *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding*, 2025.
- Hu et al., *MiniCPM* (WSD schedule), 2024; Dettmers et al., *QLoRA*, 2023; Liu et al., *DoRA*, 2024.
- Jiang et al., *Scaling Sentence Embeddings with LLMs* (PromptEOL), 2023; BehnamGhader et al., *LLM2Vec*, 2024.
- Skean et al., *Layer by Layer: Uncovering Hidden Representations in Language Models*, 2025.
- Taori et al., *Stanford Alpaca*, 2023 (prompt format).
- Datasets: see [DATASETS.md](DATASETS.md).
