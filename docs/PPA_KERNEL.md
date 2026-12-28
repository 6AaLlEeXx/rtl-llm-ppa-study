# `ppa_kernel/`: eNTK kernel ridge regression for PPA prediction

`ppa_kernel/` predicts implementation results (area, power, timing) of RTL designs with kernel ridge
regression (KRR) on gradient features of a linear probe placed on our LLM embeddings. It follows
Malladi et al., *A Kernel-Based View of Language Model Fine-Tuning* (ICML 2023, arXiv:2210.05643).

Everything lives in the folder; nothing outside it changes. It reuses `mlops/loading/` (models, adapters,
weights), `embedding/core/` (the embedding layout and readers), `embedding/pipelines/circuitnet.py`
(CircuitNet index and dedup) and `embedding/rtl/` (chunking).

Short Russian overview of the idea and the maths: [docs/Ru/6_ppa_kernel.md](Ru/6_ppa_kernel.md).

## 1. What is computed

For a design x with embedding e(x) ∈ R^D (any *differentiable* embedding strategy, section 4):

```
z(x) = (e(x) − μ) / σ                       standardisation, μ and σ from the training designs
f(x) = W z(x) + b,  W ∈ R^{d×D}             linear probe, one output per target (d targets)
θ    = (W, b) + B                            B: a new LoRA (rank r) with B = 0, A random (seeded)
```

The new LoRA is attached **on top of** the trained adapter, which stays a separate, frozen PEFT
adapter (not merged into the bf16 weights). With B = 0 the network is unchanged, and ∇_A f = 0, so
only B carries gradient features. B is placed only in the blocks up to the deepest read layer; the
blocks above it would have zero gradient.

The kernel compares two (design, output) pairs:

```
K((x,k),(x',l)) = ⟨ T(∇_θ f_k(x)), T(∇_θ f_l(x')) ⟩
```

`T` is the feature transform (section 6), applied separately to each parameter matrix ("piece"):
every LoRA B matrix, the probe weight W (for output k, its row k: the only row ∇_W f_k fills) and the
probe bias b. Default: **thresholded sign** — keep the largest 10 % of |g| of each piece, take their
sign, set the rest to 0.

KRR predicts the residual of the probe (paper, Appendix A.3):

```
ŷ(x) = f₀(x) + K(x, X_train) α,        (K_train + λ I) α = y_train − f₀(X_train)
```

where f₀ is the trained probe. "Probe only" is therefore the natural baseline, and the eNTK is the
linearisation of probe + LoRA around the trained probe.

### Why the kernel splits into pieces exactly

Stack all trainable parameters into one vector θ = [θ₁; …; θ_M] (one piece per matrix). The gradient
splits the same way, and so does the transformed gradient, because T acts on each piece separately:

```
K = Σ_m ⟨ T_m(∇_{θ_m} f_k(x)), T_m(∇_{θ_m} f_l(x')) ⟩
```

An inner product of two vectors is the sum over any grouping of their coordinates, so the sum of the
per-piece (and per-block) kernels is the full kernel, with no approximation.

- **Probe piece.** ∇_W f_k = z(x) placed in row k of W, ∇_b f_k = the unit vector e_k. Different
  outputs touch different rows, so the probe kernel is δ_kl (⟨T(z), T(z′)⟩ + 1): it is computed
  analytically from the embeddings, without a backward pass.
- **LoRA pieces.** ∇_B f_k = J(x)ᵀ w_k, where J is how the embedding changes with B and w_k is row k of
  the (standardisation-scaled) probe. One backward pass per output.
- **Weighting.** Multiplying a piece's kernel by c ≥ 0 equals scaling its features by √c (a separate
  learning rate for that piece), and a non-negative sum of positive semi-definite kernels is positive
  semi-definite. The plain sum of all pieces (`kernel.layer_weighting: "none"`, `krr.normalize_parts:
  false`, `krr.part_weights: [1, 1]`) is exactly the eNTK of the transformed features. The defaults scale
  the probe and the LoRA part to unit mean diagonal first (otherwise, with sign features, the ~D probe
  entries vanish next to the millions of LoRA entries); that is a deliberate re-weighting of the eNTK.
- **Seeds.** Averaging the LoRA kernels of S seeds equals the kernel of all seeds' features
  concatenated, divided by S.
- **Scale.** The sign transforms are invariant to positive rescaling of a gradient, so `lora_alpha`
  only matters for the `identity` transform.

### What comes from the paper and what is ours

- **From the paper.** `identity` is the SGD eNTK (Def. 3.4). `sign` is the symmetric SignGD kernel
  ⟨sign ∇f(x), sign ∇f(x′)⟩ (Def. 4.4), which the paper uses for Adam-trained fine-tuning. Fitting the
  residual of the starting model (f₀ + Kα) and the relative ridge grid follow Appendix A.3. Outputs
  treated as separate rows of one (N·d)×(N·d) kernel follow "Solving Multi-Class Tasks". Starting
  from the linear-probe solution is the paper's setting for standard fine-tuning (footnote 2).
- **Theory vs practice.** The kernel the paper *derives* for SignGD is the asymmetric
  ⟨∇f(x), sign ∇f(x′)⟩ (Thm. 4.3); the symmetric one is what it also evaluates, with little difference
  in its results. The asymmetric kernel needs the He et al. solver and is not implemented.
- **LoRA.** ∇_B f = s · (∂f/∂W) Aᵀ for each adapted matrix (s = α/r; checked by a test), a random
  projection of the full-weight gradient. Thm. 7.2 shows that the LoRA *SGD* kernel approximates the
  full-weight eNTK; for the sign transforms this is a heuristic, not a theorem.
- **Ours.** The threshold (`sign_threshold`) is our sparsification of the sign kernel (storage and
  noise); `keep: 1` gives the paper's sign kernel exactly. The part weights and per-block normalisation
  are optional re-weightings.
- **A limitation.** Our model is a new linear head on a frozen representation, i.e. the paper's
  *standard* fine-tuning setting, where it finds the eNTK further from fine-tuning than in prompt-based
  fine-tuning (its Fig. 1). Our embeddings come from a prompted readout (the answer slots of the `ppa`
  prompt), but the head is new. Whether fine-tuning probe + LoRA actually follows this kernel is an
  empirical question (a later check: fine-tune and compare).

## 2. Data protocol (deduplicated CircuitNet 3.0)

| set | designs | role |
|---|---|---|
| all groups (one representative each) | 1,247 | embeddings and gradient features |
| seen groups | 572 | always in the training part of every fold |
| clean groups | 675 | split into folds; each fold's validation set is clean only |

1. **Groups.** CircuitNet is deduplicated with the same code as `embed --circuitnet --dedup`: token
   5-gram Jaccard ≥ `dataset.dedup` (0.8), connected components, the best-written copy kept
   (`dedup_keep: "structure"`), labels = group means.
2. **Seen / clean.** A group is *seen* when any member matches the DeepRTL fine-tuning data at
   similarity ≥ 0.8; that comes from the leakage tool (`python tools/leakage.py <CircuitNet> <base
   config> --dedup`), whose `dedup.csv` lists the group of every one of the 2,004 designs and
   `group_leaked`. The pipeline maps each representative to its group **by membership**, never by
   "kept" ids, and stops if:
   - the leakage run has other groups, another dedup threshold, or another match threshold than
     `dataset.leakage_threshold` (0.8);
   - its config (recorded by name) selects other training texts than the base config (`data.sources`,
     `max_chars`, `subsample`, `filters`, `seed`);
   - a design is missing from it;
   - it was computed against other training sources than the base config's `data.sources`.
3. **Folds.** Clean designs are shuffled with `validation.seed` and split into `validation.folds`
   folds. Fold k validates on its clean share; its training part is all seen designs plus the other
   clean designs.
4. **Every fitted object is per fold** and never sees that fold's validation designs: target
   standardisation, embedding standardisation (μ, σ), the probe, and KRR. Because the LoRA features
   depend on the probe's weights, gradient features are computed per fold (one forward per design,
   then `folds × d` backward passes sharing it).
5. **`--pretrained`** uses the same split, so fine-tuned and pre-trained results are on identical
   designs.
6. **`dataset.limit: N`** keeps N groups chosen with `validation.seed` (a quick pilot); default: all.

No hyperparameter is tuned inside the pipeline: every value comes from the config. `sweep.py`
(section 10) tries several values.

## 3. Files

The folder is split by what each part does; every sub-folder has a README.

| path | contents |
|---|---|
| `README.md` | folder guide: layout, commands, outputs, conventions |
| `mlops/configs/default.json` | every setting with its default |
| `pipeline.py` | `python -m ppa_kernel.pipeline`: arguments, then `run/runner.KernelRun` |
| `sweep.py` | `python -m ppa_kernel.sweep`: every combination of given values, reusing cached stages |
| **`inputs/`** | what a run reads |
| `inputs/config.py` | `load_kernel_config`: the kernel config (+ base config, `--model`, `--pretrained`); key and value checks |
| `inputs/dataset.py` | `CircuitNetData`: groups, folds |
| `inputs/leakage.py` | seen / clean by group membership from `tools/leakage.py --dedup`; every mismatch stops |
| `inputs/targets.py` | target providers (`ppa` labels, registered custom targets), transforms, `TargetTable` |
| **`gradients/`** | the differentiable model and its gradients |
| `gradients/diff_embed.py` | `DiffEmbedder`: differentiable chunk and design vectors of the supported strategies; `check_supported` |
| `gradients/linear_probe.py` | `LinearProbe` (μ, σ, W, b), `fit_probe` (closed-form ridge), `LinearProbeTrainer` (embed + fit) |
| `gradients/ntk_lora.py` | `NtkLora`: the new LoRA (B = 0, seeded A) on top of the trained adapter |
| `gradients/raw_grad.py` | `RawGrad`: per-design gradient features of every output with respect to the new LoRA B, for one or several probes; `pair_kernel` for one pair of sequences |
| **`features/`** | `transforms.py`: the registry of `identity`, `sign`, `sign_threshold`; `layout.py`: row order, piece layout, bit-plane packing |
| **`kernels/`** | `rows.py`: memory-mapped stored rows, exact float32; `lora.py`: per-block kernels; `probe.py`: closed-form probe kernel; `variants.py`: the four variants |
| **`regression/`** | `krr.py`: exact (Cholesky), Nyström, conjugate gradients, λ relative to ‖K‖_op; `metrics.py`: PCC, Spearman, R², MAE, MAPE |
| **`run/`** | `store.py`: caches, atomic writes, locks, shards; `stages.py`: the cached stages and `STAGE_VERSIONS`; `folds.py`; `evaluate.py`: KRR per fold and variant; `report.py`: result files; `progress.py`; `provenance.py`; `runner.py`: `KernelRun` |

The modules used to sit directly in `ppa_kernel/`; the old import paths (`ppa_kernel.raw_grad`,
`ppa_kernel.config`, `ppa_kernel.transforms`, ...) still work and give the same module objects.

## 4. Differentiable embedders (`gradients/diff_embed.py`)

The vectors are exactly those of `embedding/core/Embedder` (same layout, reader, pooling and
normalisation; a test checks the match), but the forward pass keeps its autograd graph.

| setting | supported |
|---|---|
| every prompt preset (incl. `deeprtl`, `deeprtl_boiler`), `raw_code` | yes |
| poolings `answer`, `code_mean`, `code_max`, `all_mean`, `last_token` | yes |
| answer fields (`mean`, `concat`) | yes (LLaDA only, as everywhere) |
| `layers`, `layer_aggregation`, `token_norm`, `normalize` | yes |
| multi-chunk designs | yes: chunk vectors combined as in `cli.py embed` (`rtl.normalize_chunks`, token-weighted mean, normalised) |
| `robust.enabled`, `masked_mean` | no (random multi-view averaging) |

Unsupported settings stop with the list of supported ones.

**Multi-chunk gradients.** The design vector depends on all chunk vectors. The pipeline first
computes ∂f/∂v_c for every chunk vector v_c from the stored (no-grad) vectors, then runs each chunk
once with a graph and backpropagates v_c with those vectors (vector-Jacobian products). The raw
gradients are summed over chunks **before** the transform, because sign is nonlinear. Each recomputed
chunk vector is checked against the stored one.

The folds × d vectors of a chunk are backpropagated together, `ntk.backward_batch` at a time
(`torch.autograd.grad(..., is_grads_batched=True)`; `null` = all at once, the default). With activation
checkpointing each backward pass recomputes the forward, so one pass instead of folds × d saves most of
the gradient time (3.5× on the toy model). The gradients are the same (bit-identical on CPU; a test checks
groupings 1, 3 and all). The cost is memory: roughly 5–8 GB more on LLaDA-8B with 1,024-token chunks and 20
vectors. On out-of-memory the run stops and names the setting; `ntk.backward_batch: 1` is one vector per pass.
`ntk.gradient_checkpointing`, `ntk.backward_batch`, `ntk.shard_designs`, `kernel.device` and
`kernel.tile_columns` change time and memory only, so they are not part of any cache key.

## 5. Models and weights

`--model llada|llama|<name>`, `--pretrained` and `--checkpoint` mean what they mean for
`cli.py experiments` (`mlops/loading/weights.py`):

- a trained run: `final/`, else `best/` (a `step_*` folder only with `--checkpoint`); the new LoRA goes on top of its adapter (or on top of a full
  fine-tune's weights);
- `--pretrained` or an inference-only model (RTLCoder): the new LoRA goes on the base model. The
  model is never trained; the LoRA only defines the gradients.

The model is loaded for gradients, not for training: eval mode (no dropout), `lora_dropout = 0`,
`requires_grad` only on the new B (float32), activation checkpointing on (`ntk.gradient_checkpointing`).
The trained adapter stays unmerged, so these embeddings follow the float32 adapter path exactly
(they differ from `cli.py embed`'s merged bf16 vectors by about 1e-2).

## 6. Feature transforms and storage (`features/`, `run/store.py`)

| `ntk.transform` | features per piece | stored as |
|---|---|---|
| `sign_threshold` (default) | top `ntk.keep` (0.1) of \|g\| kept as ±1, rest 0 | two bit-planes ("+1", "−1"), 2 bits per entry |
| `sign` | sign(g) | two bit-planes |
| `identity` | g (the plain SGD eNTK) | float32 |

The threshold is chosen per piece and per design, so every design has the same number of kept
entries in a piece. Bit-planes are packed with `numpy.packbits`; every piece starts on a byte boundary,
so a block's bytes can be read on their own.

Size for LLaDA-8B, read layer 24, r = 4 (24 blocks × 4 × 45,056 B entries per output ≈ 4.3 M):
about 1.1 MB per (design, output), 5.4 GB for 1,247 designs × 4 targets per fold.
Shards are folders of `.npy` files (one per fold and bit-plane), memory-mapped when kernels are
computed, so a fold never has to fit in RAM. `ntk.keep_features: false` (default) deletes the features
once every fold's kernels are stored; they are recomputed automatically if a later run needs them.

## 7. Kernels (`kernels/`)

Rows are (design, output) pairs: row = design × d + k, designs in id order (N·d ≈ 5,000).

- **Per block**, the ternary features are unpacked tile by tile into ±1/0 float32 matrices and
  multiplied: every entry is an integer (agreements − disagreements among the kept entries, at most
  ~180 k per block), and float32 represents integers exactly up to 2²⁴, so the kernel is exact
  (TF32 is switched off for this product).
- Stored per fold: `lora.npy` (Σ blocks), `lora_blocknorm.npy` (Σ blocks after scaling each block to
  unit mean diagonal over the fold's training rows), `probe.npy`, and `block_*.npy` with `kernel.save_blocks: true`.
- Seeds are averaged. With `krr.method: "nystrom"` only the columns of the landmark rows are computed
  (N × m instead of N × N).

## 8. KRR (`regression/krr.py`, `run/evaluate.py`)

```
K = w_p · K̂_probe + w_l · K̂_lora        each part scaled to unit mean diagonal over the training rows
                                         (krr.normalize_parts; false = no scaling, the exact eNTK sum)
λ = krr.lambda_rel × ‖K_train‖_op        relative, as in the paper (default 1e-2)
```

- `krr.method: "exact"`: (K_train + λI) α = r by Cholesky in float64.
- `"nystrom"`: m landmark training rows (`krr.nystrom_m`, `krr.seed`); β = (K_mtK_tm + λK_mm)⁻¹ K_mt r,
  predictions K_xm β.
- `"cg"`: conjugate gradients on the exact system with a diagonal preconditioner (`cg_tol`,
  `cg_max_iter`).
- `kernel.layer_weighting`: `"none"` (the exact eNTK sum) or `"normalize"` (`lora_blocknorm`).
- `ntk.outputs`: `"full"` (outputs inform each other through the shared LoRA) or `"per_output"`
  (cross-output entries of the LoRA kernel set to 0).

Targets are transformed (section 9) and standardised with the training part's mean and std; KRR fits
the standardised residuals of the probe.

## 9. Targets (`inputs/targets.py`)

- `targets.kind: "ppa"`: any of CircuitNet's labels `power_total`, `wns`, `tns`, `max_at`,
  `n_endpoints`, `n_cells`, with `targets.transforms` per name: `log10` (values must be > 0), `signed_log`
  (sign(y)·log10(1+|y|)), `none`. Designs with a missing value in a chosen target are dropped
  (`targets.drop_missing: true`); their ids are printed and written to `results.json`. With
  `drop_missing: false` they stop the run.
- `targets.kind: "custom"`: names registered with `@register_target("name")` in `inputs/targets.py`; each
  provider gets the design entries and returns one value per design.

Metrics are reported on the original scale (inverse transform) and, for PCC and R², also on the
transformed scale.

## 10. Commands

```bash
python tools/leakage.py "/data/circuitNetv3" llada_instruct.json --dedup        # once: seen / clean groups
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json \
    dataset.data_dir=/data/circuitNetv3 dataset.leakage_dir=embeddings/leakage/circuitNetv3__llada_instruct
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json --model llama            # LLaMA partner run
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json --pretrained             # no fine-tuning
python -m ppa_kernel.pipeline ppa_kernel/configs/default.json --model rtlcoder ntk.lora_r=8
```

Overrides are dotted keys of the kernel config. `embedding.*` keys are merged into the base config's
embedding section; any other base-config setting goes through `base.overrides`, e.g.
`'base.overrides=["model.path=/models/llada"]'`.

**Sweeps.** `sweep.py` runs every combination of the given lists as ordinary pipeline runs:

```bash
python -m ppa_kernel.sweep ppa_kernel/configs/default.json \
    krr.lambda_rel=[1e-4,1e-3,1e-2,1e-1] 'krr.part_weights=[[1,1],[1,3],[0,1]]'
```

- An argument is a grid when its value is a list, or a list of lists for a setting that is itself a
  list (`part_weights`). Other arguments and flags pass through.
- Stage caches are keyed by fingerprint, so a combination recomputes only what its values change:
  `krr.*`, `kernel.layer_weighting` and `ntk.outputs` reuse the stored kernels (seconds); `probe.lambda`,
  `ntk.lora_*`, `ntk.transform`, `ntk.keep` or `embedding.*` need new gradients (GPU hours).
- The sweep first prints every combination with the stages it will compute, and starts combinations
  that need new gradients only with `--yes`.
- Output: `<out>/sweeps/<name>/sweep.csv` (one row per combination × variant × target, all metrics) and
  each run's normal result folder. An interrupted sweep resumes.
- Picking the best row by its validation score makes that score optimistic; for a paper, fix the
  setting beforehand or report the whole grid.

## 11. Outputs and caching

```
<embeddings_dir>/ppa_kernel/<run>/                 <run> = trained run name, or <model>-pretrained
  cache/<stage>/<fingerprint>/                     split, embeddings, probes, grads, kernels
  <kernel config name>[__<overrides>]/
    results.json      settings, data summary (n, seen, clean, dropped), provenance, per fold and pooled metrics
    results.csv       one row per variant × target × scope (fold mean, fold std, pooled)
    predictions.csv   per validation design and target: fold, true value, prediction of every variant
    run.json          the fingerprint of every stage used
```

Every stage is cached under a fingerprint of everything it depends on (model and weights stamp,
embedding settings, design list and leakage file, probe, LoRA settings, transform) and of its **code
version** (`STAGE_VERSIONS` in `run/stages.py`). A rerun reuses finished stages, an interrupted gradient
stage resumes from its last shard, and a result folder made with other stage fingerprints is recomputed
rather than mixed.

- **Code versions.** A fingerprint covers settings, not code. When a change makes a stage compute something
  else, its version is bumped, so old caches are not reused with new code. The golden test records the
  versions with the toy results: changed numbers without a bumped version fail it.
- **Provenance.** `results.json` and every stage's `done.json` record the git commit, whether tracked
  files had uncommitted changes, and the Python / torch / transformers / peft / numpy versions.
- **Locks.** A folder being computed holds a `.lock` (process, host, start time). A second process
  that wants the same folder stops with that information instead of interleaving writes; a lock left
  by a process that no longer runs on the same host is taken over.
- **Messages.** Before the first backward pass the gradient stage prints the size of the features
  (rows × bytes, total, a warning if the disk has less free space) and the number of backward passes, then
  progress with an estimate of the time left. A run ends with a table of pooled PCC / R² / MAPE per target
  and variant.

**Variants** in every run: `probe` (f₀ only), `probe_ntk` (K_probe only; with the `identity` transform this is
ridge regression on [z, 1]), `lora_ntk` (K_lora only),
`entk` (both, `krr.part_weights`).

**Metrics** per target: PCC, Spearman, R², MAE, MAPE (`|y − ŷ| / max(|y|, metrics.mape_eps)`), on the
original scale; PCC and R² on the transformed scale. Reported per fold, as mean ± std over folds, and
pooled over all validation predictions.

## 12. Safeguards against silent errors

- Unsupported embedding settings, unknown config keys and wrong value types stop the run.
- The leakage file must match the dedup groups, threshold and design list, and the training sources.
- Validation designs are checked to be clean and absent from every fitted object of their fold.
- The new LoRA's B is checked to be exactly zero before gradients are taken, and only B requires
  gradients.
- The trained adapter's base model is checked as in `load_model`; weights come from `final/`, else
  `best/`; `results.json` records them under `settings.weights`.
- Recomputed chunk vectors must match the stored embeddings.
- A gradient piece that is all zero for every design (e.g. a block above the read layer) stops the run.
- Every cache carries its fingerprint and code version; results made with other stage fingerprints are not reused.
- Two processes cannot compute the same cache or result folder at once (locks).
- Errors follow one convention: a wrong **setting** raises `ValueError` listing every problem; wrong
  **inputs on disk** (missing folders, a mismatched leakage run, missing target values) stop with
  `SystemExit` and the fix; a broken **internal invariant** (stale cached embeddings, non-zero B,
  non-finite gradients) raises `RuntimeError`.

## 13. Tests (`tests/ppa/`, toy models, CPU)

`test_ppa_math.py` (no model), `test_ppa_gradients.py`, `test_ppa_data.py`, `test_ppa_pipeline.py`; shared
helpers and fixtures in `ppa_helpers.py`.


- First principles: a small gradient step on (x′, l) changes f_k(x) by −η·K((x,k),(x′,l)) with an error
  that shrinks with η (the definition of the eNTK, probe and LoRA parts together); ∇_B f = s·(∂f/∂W)Aᵀ.
- The cached kernels equal the kernel computed directly for every pair of designs, and the predictions equal
  a closed-form KRR on them; `normalize_parts: false` gives exactly K_probe + K_lora.
- Golden toy results with the stage versions (`tests/golden/ppa_kernel.json`, pre-trained toy model).
- `ntk.backward_batch` 1, 3 and all give identical gradients; stale stored embeddings and a non-zero B stop.
- Locks, provenance, the old module paths, missing target values (dropped or stop), the documented
  variant combinations, design-major rows, config choices equal to the registries.

- `DiffEmbedder` matches `Embedder` for every supported setting; each unsupported setting raises.
- The new LoRA with B = 0 leaves outputs unchanged; ∇_A = 0; ∇_B matches finite differences; blocks
  above the read layer get no adapter.
- The analytic probe kernel equals the kernel of the explicit probe gradients.
- Features change when the trained adapter changes (the new LoRA sits on top of it).
- Transforms: sign, threshold counts, pack/unpack round trip; the packed kernel equals the dense dot
  product; the sum of block kernels equals the kernel of the concatenated features exactly.
- Multi-chunk gradients equal the gradient of the combined design vector.
- KRR equals the closed form; Nyström with all rows as landmarks equals exact; CG converges to exact.
- Split: validation clean only, seen designs never in validation, groups joined by membership; leakage
  mismatches stop.
- End to end on the toy CircuitNet fixture; an interrupted run resumes to identical results; a changed
  setting recomputes only the stages it affects; a KRR-only sweep reuses the stored kernels.
