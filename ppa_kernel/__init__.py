"""eNTK kernel ridge regression for PPA prediction (docs/PPA_KERNEL.md; overview in Russian: docs/Ru/6_ppa_kernel.md).

    inputs/      config, dataset + folds, seen / clean split, targets
    gradients/   differentiable embeddings, linear probe, the new LoRA, per-design gradients
    features/    transforms (identity / sign / sign_threshold), row layout and bit-plane packing
    kernels/     LoRA kernels per block, closed-form probe kernel, the four variants
    regression/  kernel ridge regression, metrics
    run/         cached stages, KRR per fold, result files, progress, provenance
    pipeline.py  python -m ppa_kernel.pipeline        sweep.py  python -m ppa_kernel.sweep

The modules used to sit directly in this folder; their old import paths (``ppa_kernel.raw_grad``,
``ppa_kernel.config``, ...) still work and give the same module objects as the new ones (``compat.redirect_old_modules``).
"""
from __future__ import annotations

from compat import redirect_old_modules

redirect_old_modules(__name__, {                 # old module name -> where it lives now
    "config": "inputs.config",
    "data": "inputs.dataset",
    "targets": "inputs.targets",
    "diff_embed": "gradients.diff_embed",
    "linear_probe_trainer": "gradients.linear_probe",
    "raw_grad": "gradients.raw_grad",
    "transforms": "features",
    "krr": "regression.krr",
    "metrics": "regression.metrics",
    "store": "run.store",
})
