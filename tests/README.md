# tests/ — does the code still do what the method says?

```bash
pip install pytest
python -m pytest tests            # ~1-2 minutes on CPU, offline, never touches runs/ or embeddings/
python -m pytest tests -x -q      # stop at the first failure
```

Run the suite in both environments: with `requirements.txt` (transformers 4.38.2, LLaDA) the Dream tests are
skipped; with `requirements-dream.txt` (4.53.0) everything runs. The golden vectors must be identical in both.

Everything runs on tiny models committed in `fixtures/` (a 4-block, 32-dim LLaMA-architecture model
standing in for LLaDA, the same for the causal LM, a toy tokenizer; a toy Dream model running the real
Dream code in two variants, and a Qwen2-architecture partner), five small designs, a toy
DeepRTL-format dataset and a CircuitNet-shaped folder. Test configs set `model.require_contract: false`
(random weights cannot pass the model checks) and extend `legacy_extended.json` (the golden runs). Nothing is downloaded; CUDA is hidden so the
numbers are the same on every machine.

| file | what it guards |
|---|---|
| `test_config.py` | every preset loads; typos and wrong types stop; old run configs with the removed reasoning / comments sections (off) load, switched on they stop; overrides, inheritance, the LLaMA partner, the model registry |
| `test_layout.py` | the model input: code tokens are exactly the chunk, answer slots where they belong, raw code is BOS + code, the DeepRTL format is the training format with the module name in its opening, the exact prompt text (`golden/prompts.json`) |
| `test_embedding.py` | vectors of every embedding variant (`golden/embeddings.npz`), batch independence, determinism, `masked_mean` reads only masked positions, diffusion-only features stop on a causal LM, raw code with an answer pooling / fields / a prompt stops |
| `test_weights.py` | adapters really apply and reload exactly; LoRA / DoRA / full restore; an adapter of another base model, a run without weights, an inference-only model in training and a wrong [MASK] id all stop |
| `test_training.py` | an interrupted run resumes to exactly the same weights and losses; resuming with other settings stops; the loss's target tokens; the LLaMA baseline run |
| `test_data.py` | train / validation disjoint, deduplication, testbench and standard-cell filters, the split depends only on data and seed |
| `test_prepare.py` | DeepRTL categories and sampling, leak removal against CircuitNet, the purged similarity split (no near-copy of a validation module in training), the report, and that old configs keep their caches and resume checks |
| `test_curriculum_eval.py` | complementary masks (exact partition, both members unbiased for the same bound), curriculum stages in order with exact resume inside a stage and refusal of cut / changed plans, the balanced periodic validation subset, the full final validation, per-category metrics for both families, keeping every checkpoint |
| `test_dream.py` | Dream-family models on a toy model running the real Dream code (both code variants): logits re-aligned as in Dream's trainer, padding invisible with the pairwise mask (left / right), eager attention refused, bidirectional attention, position 0 never a target, answer slots read one position earlier, train / reload / embed with a Qwen-style partner, contradicting shift / [MASK] id stop, the model checks and the refusal of unchecked models. Needs transformers ≥ 4.46 (`requirements-dream.txt`), skipped otherwise |
| `test_pipelines.py` | `embed` (design vectors = documented combinations of their own chunks, output folders), CircuitNet (labels, resume, dedup with mean labels), experiments (reuse only matching results; results made before `raw_code` existed or while reasoning / comments existed are reused), leakage (config data and a Resyn27k-format `--reference` file, bad rows stop), simple features |
| `test_rtl.py` | module-aware chunking, code similarity, near-duplicate groups |
| `test_safeguards.py` | inputs that used to "work" but give something else now stop (model ignoring the attention mask, broken data sources, stale caches, typo'd names, too-long inputs, failed variants) and provenance is recorded |
| `ppa/` | eNTK kernels (`ppa_kernel/`), helpers in `ppa/ppa_helpers.py`. `test_ppa_math.py`: the closed-form probe kernel, exact packed ternary kernels per block, design-major rows, KRR solvers, the documented variants, config choices = registries. `test_ppa_gradients.py`: the kernel predicts the first-order change of the model (linearisation), LoRA-B gradients are s·(∂f/∂W)Aᵀ, differentiable embeddings equal the Embedder's, the new LoRA (B = 0, no grad in A, finite differences in B, only below the read layer), multi-chunk VJPs, `ntk.backward_batch` changes nothing, stale embeddings stop. `test_ppa_data.py`: config checks, seen designs never in validation, leakage mismatches stop, missing targets. `test_ppa_pipeline.py`: cached kernels and predictions recomputed independently, resume / stage reuse / sweeps, locks, provenance, old import paths, golden toy results with stage versions (`golden/ppa_kernel.json`) |
| `test_compat.py` | moved code keeps its old names: `data` / `training` / `loading` / `encoders` import the same modules as `mlops.*`, pickles from before the move load, presets by name and by their old `configs/...` path, `extends` of a preset from a config outside `mlops/configs/` |
| `test_cli.py` | commands, old command names, `--help`, `--list`, flag errors |

## Golden files

`golden/embeddings.npz` and `golden/prompts.json` were recorded from the code as it was before the
refactors of `embedding/core/` (and checked bit-identical against it). When reasoning and in-code
comments were removed, their entries were dropped and the raw-code / DeepRTL-format variants added;
every remaining vector and prompt stayed bit-identical. A change that is *meant* to change prompts or
vectors must say so in its commit and regenerate them:

```bash
python -m pytest tests/test_layout.py tests/test_embedding.py --update-golden
```

Vectors are compared with a small tolerance (another CPU may differ in the last bits);
`GOLDEN_EXACT=1 python -m pytest tests/test_embedding.py` requires them bit-identical.

`fixtures/make_fixtures.py` rebuilds the toy models and data; that changes the random weights, so the
golden files must be regenerated after it.
