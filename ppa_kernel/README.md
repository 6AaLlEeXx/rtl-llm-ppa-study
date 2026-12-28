# ppa_kernel/ — eNTK kernel ridge regression for PPA prediction

Predicts implementation results of RTL designs with kernel ridge regression on gradient features of a
linear probe over our LLM embeddings (Malladi et al., ICML 2023). Full description:
[docs/PPA_KERNEL.md](../docs/PPA_KERNEL.md); the idea and maths in Russian: [docs/Ru/6_ppa_kernel.md](../docs/Ru/6_ppa_kernel.md).

## Layout

The data flows top to bottom; every sub-folder has its own README.

```
mlops/configs/default.json   every setting with its default
pipeline.py            python -m ppa_kernel.pipeline   (arguments -> run/runner.KernelRun)
sweep.py               python -m ppa_kernel.sweep      (every combination of given values)

inputs/       what a run reads        config, CircuitNet + folds, seen / clean from the leakage run, targets
gradients/    the model and its       differentiable embeddings, linear probe, the new LoRA ("ntk"),
              gradients               per-design gradients of every output
features/     gradient -> features    transforms (identity / sign / sign_threshold), row layout, bit-plane packing
kernels/      features -> kernels     LoRA part per block (exact), probe part in closed form, the four variants
regression/   kernels -> predictions  KRR (exact / Nystrom / CG), metrics
run/          the pipeline itself     cached stages, folds, KRR per fold, result files, progress, provenance
```

| stage | computed in | cached as |
|---|---|---|
| embeddings | `run/stages.EmbeddingsStage` (`gradients/diff_embed.py`) | `cache/embeddings/<key>/embeddings.npz` |
| probe per fold | `run/stages.ProbeStage` (`gradients/linear_probe.py`) | `cache/probe/<key>/probe.npz` |
| gradient features | `run/stages.GradsStage` (`gradients/raw_grad.py`, `features/`) | `cache/grads/<key>/seed_<s>/shard_<j>/` |
| kernels per fold | `run/stages.KernelsStage` (`kernels/`) | `cache/kernels/<key>/*.npy` |
| results | `run/evaluate.py`, `run/report.py` (`regression/`) | `<config>[__overrides]/results.json` ... |

## Features

- **Gradients of probe + new LoRA.** The new LoRA (rank `ntk.lora_r`, B = 0, A seeded) sits on top of the
  trained adapter, only in blocks up to the read layer; only B carries features. Probe gradients are closed-form.
- **Thresholded sign features** by default (`ntk.keep` of every piece), stored as two bit-planes
  (2 bits per entry); the per-block kernels are exact integers.
- **Leakage-safe evaluation.** Validation folds contain clean designs only (no group member in the
  fine-tuning data); standardisation, probe, features and KRR are fitted per fold without them.
- **No tuning inside the pipeline**; `sweep.py` tries values and reports the whole grid.
- **Every stage cached by fingerprint and code version, and resumable**; a KRR-only change reuses the stored kernels.
- **Four variants per run:** `probe`, `probe_ntk`, `lora_ntk`, `entk`, with PCC, Spearman, R², MAE, MAPE per
  target, per fold, fold mean ± std and pooled.

## Commands

```bash
python tools/leakage.py "/data/circuitNetv3" llada_instruct.json --dedup        # once: seen / clean groups
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json \
    dataset.data_dir=/data/circuitNetv3 dataset.leakage_dir=embeddings/leakage/circuitNetv3__llada_instruct
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json --model llama     # same, LLaMA partner
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json --pretrained      # no fine-tuning
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json dataset.limit=200 # a quick pilot on 200 groups
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json ntk.backward_batch=4   # less GPU memory
python -m ppa_kernel.sweep ppa_kernel/configs/default.json krr.lambda_rel=[1e-3,1e-2,1e-1]
```

Results: `<embeddings_dir>/ppa_kernel/<run>/<config>[__overrides]/` with `results.json` (including the code
commit and library versions), `results.csv`, `predictions.csv`, `run.json`; caches in
`<embeddings_dir>/ppa_kernel/<run>/cache/`.

## Conventions (keep them when changing the code)

- **Stage versions.** A cache key covers the settings, not the code. When a change makes a stage compute
  something else, bump its entry in `STAGE_VERSIONS` (`run/stages.py`) and rerun the golden test with
  `--update-golden`; changed golden numbers without a bumped version fail the test.
- **Execution settings stay out of cache keys**: `ntk.gradient_checkpointing`, `ntk.backward_batch`,
  `ntk.shard_designs`, `kernel.device`, `kernel.tile_columns` change time and memory, not results.
- **Errors.** A wrong setting raises `ValueError` listing every problem; wrong inputs on disk stop with
  `SystemExit` and the fix; a broken internal invariant raises `RuntimeError`. Nothing falls back silently.
- **Locks.** A folder being computed holds `.lock`; a second process stops instead of writing into it.
- **Registries.** Transforms (`features/transforms.py`), variants (`kernels/variants.py`), KRR methods and
  target transforms define the allowed config values; add a new one there, not in the config check.
- **Old import paths** (`ppa_kernel.raw_grad`, `ppa_kernel.config`, ...) keep working (`__init__.py`).

## Example (library use)

```python
from ppa_kernel.inputs.config import load_kernel_config
from ppa_kernel.gradients.raw_grad import RawGrad
from ppa_kernel.gradients.linear_probe import LinearProbeTrainer
from ppa_kernel.regression import KRR
from mlops.loading import load_model

setup = load_kernel_config("ppa_kernel/configs/default.json")
lm = load_model(setup.cfg, training=False, checkpoint_dir=str(setup.checkpoint))
rg = RawGrad(setup.kcfg, setup.cfg, lm); rg.set_seed(0)
probe, E = LinearProbeTrainer(rg.diff, lam=1.0).fit(train_texts, Y_train_standardised)
K_ab = rg.pair_kernel(text_a, text_b, probe)          # [d, d] eNTK block of one pair
model = KRR("exact", lambda_rel=1e-2).fit(K_train, residual_train)
```
