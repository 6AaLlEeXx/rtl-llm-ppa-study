# ppa_kernel/run/ — running the pipeline

| file | contents |
|---|---|
| `runner.py` | `KernelRun`: data, targets, folds, the stages; `plan` / `needs_model` without loading the model; `run` |
| `stages.py` | `EmbeddingsStage`, `ProbeStage`, `GradsStage`, `KernelsStage`: same shape (spec → cache folder, `plan`, `get` computes what is missing under a lock); `STAGE_VERSIONS`; `Embeddings`, `FoldProbe` |
| `folds.py` | `Fold`: train / validation designs, their kernel rows, Nyström landmarks (training rows only) |
| `evaluate.py` | KRR of the probe's residual for every fold and variant, metrics per fold, mean / std, pooled |
| `evaluate_per_target.py` | Independent per-target KRR (`--per-target`), kernel centering (`--center-kernel`), LOO/CV lambda grid (`--tune-lambda`), per-target diagnostics |
| `report.py` | `results.json`, `results.csv`, `predictions.csv`, `run.json`; the summary table printed at the end |
| `store.py` | `Stage` (cache folder keyed by the spec's fingerprint, complete once `done.json` exists), atomic writes, `folder_lock`, `ShardManifest` |
| `progress.py` | size and cost of the gradient features before they are computed; progress with time left |
| `provenance.py` | git commit, uncommitted changes, library versions (in `results.json` and every `done.json`) |

**When a stage computes something else after a code change, bump its `STAGE_VERSIONS` entry** (and record
the golden numbers again with `--update-golden`), so caches made by the old code are not reused.
