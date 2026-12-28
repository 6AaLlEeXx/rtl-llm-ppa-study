"""The ppa_kernel pipeline: dataset -> embeddings -> probes -> gradient features -> kernels -> KRR -> results.

    python -m ppa_kernel.pipeline [kernel config] [key=value ...] [--model llada|llama|<name>] [--pretrained]

Stages (each cached under ``<out_root>/cache/<stage>/<fingerprint>/``, see run/store.py):

1. **data**: deduplicated CircuitNet, seen / clean groups from the leakage run, folds (inputs/dataset.py),
   targets (inputs/targets.py). Cheap, recomputed every time.
2. **embeddings**: every representative's chunk vectors and design vector, no gradients (gradients/diff_embed.py).
3. **probe** per fold: target standardisation and a ridge probe fitted on the fold's training designs.
4. **grads**: for every LoRA seed and every design, one forward per chunk and folds x d backward passes;
   transformed features stored in shards (gradients/raw_grad.py, features/). Resumes from its manifest.
5. **kernels** per fold: LoRA kernels per block from the features, the closed-form probe kernel (kernels/).
   With ``ntk.keep_features: false`` the features are deleted once every fold's kernels are stored.
6. **results**: KRR for the variants ``probe`` (the probe alone), ``probe_ntk`` (probe-gradient kernel),
   ``lora_ntk`` (LoRA-gradient kernel) and ``entk`` (both) on every fold;
   metrics per fold, their mean / std, and pooled over all validation designs (run/evaluate.py, run/report.py).

Nothing is tuned: every value comes from the config (``sweep.py`` tries several).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .inputs.config import load_kernel_config
from .kernels.variants import VARIANTS  # noqa: F401  (part of this module's interface)
from .regression.metrics import METRICS  # noqa: F401
from .run.runner import KernelRun


def add_model_arguments(ap: argparse.ArgumentParser) -> None:
    """The arguments shared by ``pipeline`` and ``sweep``: config, overrides and which model / weights."""
    ap.add_argument("config", nargs="?", default=None, help="kernel config (default ppa_kernel/configs/default.json)")
    ap.add_argument("overrides", nargs="*", help="dotted overrides of the kernel config, e.g. krr.lambda_rel=0.1")
    ap.add_argument("--model", default="llada", help="llada (the base config's model), llama (its partner) or a name / HF id / path")
    ap.add_argument("--pretrained", action="store_true", help="the pre-trained model, no fine-tuning")
    ap.add_argument("--checkpoint", help="trained weights folder instead of the automatic choice")


def add_eval_arguments(ap: argparse.ArgumentParser) -> None:
    """Optional independent per-target KRR flags shared by ``pipeline``, ``sweep`` and ``evaluate_per_target``."""
    ap.add_argument("--per-target", action="store_true",
                    help="solve an independent KRR system per target instead of one coupled [N*d, N*d] system")
    ap.add_argument("--tune-lambda", action="store_true",
                    help="select lambda_rel per target from --lambda-grid via LOO (exact) / CV (implies --per-target)")
    ap.add_argument("--lambda-grid", default=None,
                    help="comma-separated floats or JSON list of candidate lambda_rel values (implies --tune-lambda)")
    ap.add_argument("--center-kernel", action="store_true",
                    help="center training kernel H K H and val-to-train kernel relative to train (implies --per-target)")


def parse_known(ap: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    """Parse; a first positional ``key=value`` is an override, not a config file."""
    args = ap.parse_intermixed_args(argv)
    if args.config and "=" in args.config:
        args.overrides.insert(0, args.config)
        args.config = None
    return args


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(prog="python -m ppa_kernel.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(ap)
    add_eval_arguments(ap)
    ap.add_argument("--force", action="store_true", help="recompute the results even if they exist")
    args = parse_known(ap, argv)
    return args, args.overrides


def main(argv: list[str] | None = None) -> Path:
    import sys
    from .run.evaluate_per_target import parse_lambda_grid
    args, overrides = parse_args(sys.argv[1:] if argv is None else argv)
    grid = parse_lambda_grid(args.lambda_grid)
    setup = load_kernel_config(
        args.config, overrides, args.model, args.pretrained, args.checkpoint,
        per_target=args.per_target, tune_lambda=args.tune_lambda,
        center_kernel=args.center_kernel, lambda_grid=grid,
    )
    return KernelRun(setup).run(force=args.force)


if __name__ == "__main__":
    main()
