# encoders/ — the representations being compared

| folder | what it is | used by |
|---|---|---|
| [`diffusion_rtl/`](diffusion_rtl/README.md) | LLaDA-specific code: masked-diffusion loss and evaluation, `[MASK]` answer slots | training and embedding, through `mlops.loading.family_package("diffusion")` |
| [`causal_lm/`](causal_lm/README.md) | any causal LM (the LLaMA-3 baseline, RTLCoder) with the same interface: next-token loss, last-token answer | the same, `family_package("autoregressive")` |
| [`simple_features/`](simple_features/README.md) | non-neural baselines: keyword counts, LSA-style token features, hardware / MasterRTL-style SOG features | `cli.py experiments --simple`, `cli.py features` |

The shared code (`mlops/loading/`, `mlops/data/`, `mlops/training/`, `embedding/`) never names a model family: it asks
`mlops.loading.family_package(family)` for `mlops.encoders.diffusion_rtl` or `mlops.encoders.causal_lm`. The simple features
do not use a language model at all.

**Adding a model family:** a package with `objective.py` and `readout.py`. The readout's functions and its
`CAPABILITIES` (`masking`, `fields`) are listed in `embedding/core/family.py`
(`Readout`); they receive the configuration's `Layout`, never the `Embedder`.
