# training/ — the training loop

One loop for both model families. The loss comes from the family package (`mlops/encoders/diffusion_rtl/objective.py`
or `mlops/encoders/causal_lm/objective.py`), and everything else is shared.

| file | contents |
|---|---|
| `trainer.py` | `train(cfg)`: data, loop, evaluation, checkpointing, resume |
| `optim.py` | `build_optimizer` (AdamW / 8-bit AdamW, no decay on norms and biases), `lr_factor` (WSD / cosine / constant) |
| `metrics.py` | `MetricLogger`: every metric dict is appended to `.jsonl` and `.csv` (and TensorBoard / Weights & Biases) |
| [`docs/Ru/optimizer_and_schedules.md`](../../docs/Ru/optimizer_and_schedules.md) | why AdamW, weight decay (not on norms and biases), warmup and WSD / cosine / constant schedules, gradient clipping (Russian, with references) |
| `curriculum.py` | the passes of a run: one shuffled mix, or curriculum stages with replay; their batches; refuses a cut or changed curriculum |
| `validation.py` | the periodic (balanced subset) and final (all rows) validation plans; overall and per-category metrics |
| `token_matching.py` | `estimate_loss_token_factor`, `matched_grad_accum`: give LLaDA the baseline's expected loss tokens per update |

`plot_metrics.py` (repo root) plots and compares runs.

## Features

- **Same procedure for LLaDA and LLaMA**: data, batches, optimizer, schedule, steps and logging.
- **Warmup–Stable–Decay** learning-rate schedule (as for LLaDA); cosine and constant are also available.
- **Training mechanics:** gradient accumulation, clipping, bf16 autocast, length-grouped batches; logits only at the target positions, in chunks (`objective.loss_chunk_tokens`, checked once against the full logits); CUDA memory in expandable segments (set by `cli.py`).
- **Evaluation** at step 0 (the pre-trained baseline), every `eval_every` steps on a fixed subset of `eval_rows` (512) validation rows balanced over the categories, and at the end on every validation row. Metrics are overall and per category; diffusion draws come in complementary mask pairs. Evaluation uses fixed seeds, so values are comparable across steps.
- **Curriculum** (`data.deeprtl.curriculum`): stages one after another under one learning-rate schedule, optional replay of earlier stages, exact resume inside a stage.
- **Checkpoints:**
  - `checkpoints/step_*` include optimizer state; all are kept (`keep_last_checkpoints: null`), or the last N.
  - `best/` has the lowest validation NLL.
  - `final/` is saved at the end.
  - Only trained weights are stored.
- **Exact automatic resume** from the newest checkpoint: same batch, and the random-number states (diffusion masks, dropout) are restored, so an interrupted run ends exactly like an uninterrupted one. Token counters, elapsed time and the matched accumulation are restored too. Metric rows logged after that checkpoint are removed, so no step appears twice. The first logged row after resuming averages fewer steps.
- **Loss-token logging.** "Loss tokens" are the tokens that actually received a loss: the masked targets for LLaDA, all targets for LLaMA. Logged per update (`loss_tokens`) and cumulatively (`loss_tokens_total`, also on eval rows), so runs can be compared at equal tokens.
- **`match_arm_token_count`** (default off; on in `legacy_extended.json`; diffusion only). LLaDA's gradient accumulation is multiplied by the estimated factor E[LLaMA loss tokens] / E[LLaDA loss tokens] (about 2), so both get the same expected loss tokens per update with the same number of steps and the same LR schedule.
  - **The estimate is empirical and masking-agnostic.** It samples real training micro-batches and calls each objective's `loss_positions`, which for LLaDA runs the training noise process (`objective.corrupt`). A new masking or t-sampling scheme is therefore measured automatically.
  - It is saved to `token_matching.json`.

## Steps, batches and epochs

| quantity | formula (defaults) |
|---|---|
| sequences per update | `micro_batch_size × grad_accum` (2 × 16 = 32; matched LLaDA: 2 × ~31) |
| optimizer steps | `min(max_steps, epochs × ⌈rows / micro_batch_size⌉ // grad_accum_steps)` |
| epochs actually seen | `steps × grad_accum / ⌈rows / micro_batch_size⌉`; can exceed `epochs` for matched LLaDA |
| step-based settings | `warmup_steps`, `log_every`, `eval_every`, `save_every`, WSD decay: all in optimizer steps |

- **The step count uses the configured `grad_accum_steps`, never the matched one**, so LLaDA and LLaMA make the same number of updates.
- When the data runs out, the loader starts the next epoch, reshuffled.
- `micro_batch_size` and `grad_accum_steps` must be integers ≥ 1 (1 = no accumulation). 0 raises a clear error.
- Each micro-batch loss is divided by the accumulation, so an update averages its sequences.

## Outputs

```
runs/<run_name>/
  config.json                 resolved config
  token_matching.json         LLaDA with match_arm_token_count: factor, its std. error, matched grad_accum
  data.json                   rows trained / validated on (+ hash of the rows kept): compare with the baseline run
  metrics/train.{jsonl,csv}   step, loss, acc, (mask_ratio), lr, grad_norm, tokens_per_s, max_mem_gb,
                              loss_tokens, loss_tokens_total, target_tokens_total, epoch, elapsed_s
  metrics/eval.{jsonl,csv}    LLaDA: nll_bound, ppl_bound, acc, ce_t0..ce_t4   LLaMA: nll, ppl, acc
                              (+ loss_tokens_total, epoch, elapsed_s)
  metrics/final_eval.*        the same, with final_eval_mc_samples
  checkpoints/step_000500/    adapter or trainable.safetensors + training_state.pt
  best/  final/
```

## Examples

```bash
python cli.py train llada_instruct.json                        # LLaDA
python cli.py train llada_instruct.json --model llama          # LLaMA-3 baseline, same settings
python cli.py train quick_test.json                            # 40-step smoke test
python cli.py train llada_instruct.json training.match_arm_token_count=false   # same batches as LLaMA
python cli.py train llada_instruct.json training.micro_batch_size=1 training.grad_accum_steps=32   # less memory
python cli.py train llada_instruct.json training.schedule=cosine training.optimizer=adamw_8bit
```

Interrupt with Ctrl+C at any time; the same command resumes. To start over, use a new `run_name`
or delete `runs/<run_name>`.

From Python:

```python
from config import load_config
from mlops.training import train

run_dir = train(load_config("quick_test.json"))
```

Plot the curves (`plot_metrics.py` in the repo root):

```bash
python plot_metrics.py runs/llada-instruct-lora                       # -> runs/llada-instruct-lora/metrics.png
python plot_metrics.py runs/llada-instruct-lora runs/llada-instruct-lora-llama3 --x tokens   # at equal loss tokens
python plot_metrics.py runs --x time --panels loss,val_nll,loss_tokens --out plots/all.png
```

Panels: `loss`, `val_nll`, `val_acc`, `train_acc`, `lr`, `grad_norm`, `tokens_s`, `loss_tokens`,
`tokens_total`. Options: `--x step|epoch|tokens|time`, `--smooth` (EMA, 0 = off), `--log-y`,
`--out` (.png/.pdf/.svg), `--html` (interactive, needs plotly).

Live monitoring with Weights & Biases (`pip install wandb`, then `wandb login` once):

```bash
python cli.py train llada_instruct.json training.wandb.enabled=true
python cli.py train llada_instruct.json --model llama training.wandb.enabled=true training.wandb.group=instruct-lora
```

- Charts are `train/<metric>`, `eval/<metric>` and `final_eval/<metric>` against `trainer/step` (the optimizer step); `train/loss_tokens_total` and the other columns can be chosen as the x-axis in the web UI.
- The whole config (plus `family`) is stored with the W&B run.
- A resumed run continues the same W&B run (id in `metrics/wandb_run_id.txt`).
- Without credentials or with `training.wandb.mode=offline`, everything is stored in `metrics/wandb/`; upload later with `wandb sync runs/<run>/metrics/wandb/offline-run-*`.
- W&B problems never stop training; the local `.jsonl` / `.csv` files are always written.

Or by hand:

```python
import pandas as pd
ev = pd.read_csv("runs/llada-instruct-lora/metrics/eval.csv")
ev.plot(x="loss_tokens_total", y=["nll_bound", "acc"], subplots=True)
```

Compare LLaDA with the baseline. LLaDA's `nll_bound` is an upper bound, while LLaMA's `nll` is exact:

```python
a = pd.read_csv("runs/llada-instruct-lora/metrics/final_eval.csv")["nll_bound"].iloc[-1]
b = pd.read_csv("runs/llada-instruct-lora-llama3/metrics/final_eval.csv")["nll"].iloc[-1]
```
