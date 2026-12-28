"""Try several settings: every combination of the given lists is one ordinary pipeline run.

    python -m ppa_kernel.sweep [kernel config] krr.lambda_rel=[1e-4,1e-3,1e-2] 'krr.part_weights=[[1,1],[0,1]]' \
        [other overrides] [--model ...] [--pretrained] [--name NAME] [--yes]

* A ``key=value`` argument is a grid when its value is a JSON list - for a setting that is itself a list
  (e.g. ``krr.part_weights``, ``ntk.lora_seeds``) when it is a list of lists. Anything else is passed to
  every run unchanged.
* Stage caches are keyed by fingerprint, so a combination recomputes only the stages its values change:
  ``krr.*``, ``kernel.layer_weighting`` and ``ntk.outputs`` reuse the stored kernels; ``probe.*``,
  ``ntk.lora_*``, ``ntk.transform``, ``ntk.keep`` or ``embedding.*`` need new gradient features (GPU time).
* Before running, every combination is listed with the stages it will compute; combinations that need the
  model (new embeddings or gradients) run only with ``--yes``.
* ``<out_root>/sweeps/<name>/sweep.csv``: one row per combination x variant x target with all metrics
  (fold mean and pooled). Finished combinations are skipped on a rerun.

Choosing the best row by its validation score makes that score optimistic: for a paper, fix the setting
beforehand or report the whole grid.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

from .inputs.config import DEFAULT_KERNEL_CONFIG, load_kernel_config
from .kernels.variants import VARIANTS
from .pipeline import add_eval_arguments, add_model_arguments, parse_known
from .regression.metrics import METRICS
from .run.evaluate_per_target import parse_lambda_grid
from .run.runner import KernelRun
from .run.store import fingerprint


def _default_value(dotted: str):
    """The default of a dotted setting (None if there is no such setting)."""
    node = json.loads(DEFAULT_KERNEL_CONFIG.read_text())
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return None
        node = node[p]
    return node


def split_grid(overrides: list[str]) -> tuple[list[tuple[str, list]], list[str]]:
    """``([(key, values)], fixed overrides)`` from ``key=value`` arguments (see the module docstring)."""
    grid, fixed = [], []
    for o in overrides:
        key, sep, raw = o.partition("=")
        if not sep:
            raise SystemExit(f"{o!r}: arguments must look like key=value")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            fixed.append(o)
            continue
        is_list_setting = isinstance(_default_value(key), list)
        if isinstance(value, list) and (not is_list_setting or (value and all(isinstance(v, list) for v in value))):
            if not value:
                raise SystemExit(f"{key}: an empty list of values")
            grid.append((key, value))
        else:
            fixed.append(o)
    return grid, fixed


def combinations(grid: list[tuple[str, list]]) -> list[list[str]]:
    """Overrides of every combination, in grid order."""
    if not grid:
        return [[]]
    keys = [k for k, _ in grid]
    return [[f"{k}={json.dumps(v)}" for k, v in zip(keys, combo)] for combo in itertools.product(*[v for _, v in grid])]


def _print_plan(runs: list, grid: list, yes: bool) -> None:
    """List every combination with the stages it computes; stop if some need the model and ``--yes`` is missing."""
    heavy = []
    print(f"[sweep] {len(runs)} combinations of {[k for k, _ in grid]}")
    for combo, run in runs:
        todo = [stage for stage, cached in run.plan() if not cached]
        if run.needs_model():
            heavy.append(combo)
        print(f"  {' '.join(combo) or '(no grid)':60s} computes: {', '.join(todo) or 'nothing (cached)'}")
    if heavy and not yes:
        raise SystemExit(f"[sweep] {len(heavy)} combinations need the model (new embeddings or gradient features); "
                         "rerun with --yes to run them")


def _rows(combo: list[str], result: Path) -> list[dict]:
    """sweep.csv rows of one finished run: one per variant x target x scope (fold mean, pooled)."""
    summary = json.loads((result / "results.json").read_text())["summary"]
    return [{**dict(o.split("=", 1) for o in combo), "variant": v, "target": target, "scope": scope,
             **{m: s[scope][m] for m in METRICS}, "result": str(result)}
            for v in VARIANTS for target, s in summary[v].items() for scope in ("mean", "pooled")]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m ppa_kernel.sweep", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(ap)
    add_eval_arguments(ap)
    ap.add_argument("--name", help="sweep folder name (default: a hash of the grid)")
    ap.add_argument("--yes", action="store_true", help="also run combinations that need the model (embeddings / gradients)")
    args = parse_known(ap, sys.argv[1:] if argv is None else argv)
    grid, fixed = split_grid(args.overrides)
    lgrid = parse_lambda_grid(args.lambda_grid)
    runs = [(combo, KernelRun(load_kernel_config(
        args.config, fixed + combo, args.model, args.pretrained, args.checkpoint,
        per_target=args.per_target, tune_lambda=args.tune_lambda,
        center_kernel=args.center_kernel, lambda_grid=lgrid,
    ), verbose=False)) for combo in combinations(grid)]
    _print_plan(runs, grid, args.yes)
    fp_spec = {"grid": grid, "fixed": fixed, "model": args.model, "pretrained": args.pretrained}
    if args.per_target or args.tune_lambda or args.center_kernel or lgrid is not None:
        fp_spec["per_target"] = {"per_target": args.per_target, "tune_lambda": args.tune_lambda,
                                 "center_kernel": args.center_kernel, "lambda_grid": lgrid}
    name = args.name or fingerprint(fp_spec)[:10]
    out = runs[0][1].s.out_root / "sweeps" / name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for combo, run in runs:
        run.verbose = True
        result = run.run()
        run.release()                                  # free the model before the next combination loads its own
        rows += _rows(combo, result)
        _write_csv(out / "sweep.csv", rows)            # after every run: a partial sweep is still readable
    (out / "README.md").write_text("Rows chosen by their validation score are optimistic; report the whole grid "
                                   "or fix the setting beforehand.\n")
    print(f"[sweep] {len(runs)} runs -> {out / 'sweep.csv'}")
    return out


if __name__ == "__main__":
    main()
