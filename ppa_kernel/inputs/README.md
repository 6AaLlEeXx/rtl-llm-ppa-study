# ppa_kernel/inputs/ — what a run reads

| file | contents |
|---|---|
| `config.py` | `load_kernel_config` → `KernelSetup` (kernel config, resolved base config, weights, result folder). Every key, choice and range is checked; `--model` / `--pretrained` / `--checkpoint` as in `cli.py experiments` |
| `dataset.py` | `CircuitNetData`: deduplicated CircuitNet 3.0 (one representative per group, labels = group means), seen flags, `folds` (validation clean only), `fingerprint` |
| `leakage.py` | `join_leakage`: seen / clean from `tools/leakage.py --dedup` by **group membership**; any disagreement with the run (dedup or match threshold, training sources, data settings, groups, missing designs) stops |
| `targets.py` | `ppa` labels or `@register_target` custom targets, transforms `log10` / `signed_log` / `none`, `prepare_targets` → `TargetTable` (missing values dropped or stop) |

Nothing here loads a model; everything is cheap and recomputed on every run.
