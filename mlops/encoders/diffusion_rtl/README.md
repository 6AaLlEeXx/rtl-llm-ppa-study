# mlops/encoders/diffusion_rtl/ — LLaDA-specific code

Everything that only makes sense for masked-diffusion language models. `mlops/encoders/causal_lm/` has the same
interface for the autoregressive baseline.

| file | contents |
|---|---|
| `objective.py` | `compute_loss`, `evaluate`, `corrupt`, `loss_positions`, `forward_process`, `sample_t`, `PRIMARY_METRIC = "nll_bound"` |
| `readout.py` | `[MASK]` answer slots (used by `embedding/core/embedder.py`) |

## Features

- **Training objective.** The masked-diffusion ELBO (LLaDA Eq. 3/5), reported per target token.
  - `loss_scope`: `full` (prompt and code are also targets) or `response` (LLaDA SFT).
  - Variance reduction: `masking: exact` (mask exactly `⌈tL⌉` tokens, Eq. 6) and `t_sampling: stratified`. Both are unbiased.
  - `corrupt` is the single place where training noise is drawn. `loss_positions` returns the masked tokens of one draw, and the trainer uses it to match the baseline's loss-token count (`training.match_arm_token_count`). A new masking scheme added to `corrupt` / `forward_process` is matched automatically.
- **Evaluation:**
  - `nll_bound` and `ppl_bound`, upper bounds on NLL and perplexity, from the low-variance estimator with fixed seeds;
  - `acc` on masked tokens;
  - `ce_t0..ce_t4`, the loss per mask-ratio bucket.
- **Readout.** `k` `[MASK]` answer slots after the answer opening (none with `embedding.raw_code`).
  - With property fields, `k` slots follow each label (`Function:`, `Area:`, …). All fields are filled in one pass and see each other and the whole code.
- **Robust vectors** (capability `masking`). The input can be partly replaced by `[MASK]` and the views averaged, because LLaDA was trained on exactly such inputs; `masked_mean` pools the masked positions themselves.

(The reverse-diffusion sampler, `sampler.py`, served only the removed reasoning and in-code comment
features and was removed with them.)

## Examples

```bash
python cli.py train llada_instruct.json
python cli.py embed embed_robust.json
python cli.py experiments no_reasoning           # 32 variants, 62 designs, best run
```

Loss and evaluation on a batch (`batch` from `data.Collator`):

```python
from mlops.encoders.diffusion_rtl import objective

ocfg = cfg["objective"]                                  # loss_scope, masking, t_sampling, eps
loss, stats = objective.compute_loss(lm.model, batch, ocfg, lm.mask_id)   # stats: acc, mask_ratio, tokens, loss_tokens
objective.loss_positions(batch, ocfg, lm.mask_id).sum()                    # masked tokens in one draw (no model)
metrics = objective.evaluate(lm.model, [batch], ocfg, lm.mask_id, mc_samples=16)
# {'nll_bound': ..., 'ppl_bound': ..., 'acc': ..., 'ce_t0': ..., ...}
```

The forward (noising) process on its own:

```python
import torch
t = objective.sample_t(batch_size=4, eps=1e-3, stratified=True, device="cpu")
noisy, masked, weight = objective.forward_process(batch["input_ids"], batch["maskable"], t, lm.mask_id, "exact")
```
