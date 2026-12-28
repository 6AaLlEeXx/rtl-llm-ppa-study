"""Writing a run's results, and the short table printed at the end.

    results.json      settings (with the weights record), data counts, provenance (code commit, library versions),
                      per-fold results, summary
    results.csv       variant x target x scope (mean / std / pooled) -> every metric
    predictions.csv   every validation prediction of every variant, original scale
    run.json          the results spec (what decides reuse) and the keys of the stages used
"""
from __future__ import annotations

import csv

import numpy as np

from mlops.loading.weights import weights_summary

from ..kernels import VARIANTS
from ..regression.metrics import METRICS
from .evaluate import Evaluation
from .provenance import provenance
from .store import save_json


def write_results(run, ev: Evaluation) -> None:
    """The four files above in ``run.s.result_dir``."""
    out = run.s.result_dir
    out.mkdir(parents=True, exist_ok=True)
    names = run.targets.names
    settings = {"kernel_config": run.k, "base_run": run.cfg["run_name"], "model": run.cfg["model"]["name"],
                "checkpoint": str(run.s.checkpoint) if run.s.checkpoint else "pre-trained (no fine-tuning)",
                "overrides": run.s.overrides, "weights": weights_summary(run.cfg, run.s.checkpoint)}
    if getattr(run.s, "per_target", False):
        settings["per_target"] = {
            "enabled": True,
            "tune_lambda": bool(run.s.tune_lambda),
            "center_kernel": bool(run.s.center_kernel),
            "lambda_grid": list(run.s.lambda_grid) if run.s.lambda_grid is not None else None,
        }
    save_json(out / "results.json", {
        "settings": settings,
        "data": {"n": run.N, "seen": run.data.n_seen, "clean": run.N - run.data.n_seen, "dropped": run.targets.dropped,
                 "root": str(run.data.root), "leakage_dir": str(run.data.leakage_dir)},
        "provenance": provenance(),
        "folds": ev.folds, "summary": ev.summary})
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "target", "scope", *METRICS])
        for v in VARIANTS:
            for n in names:
                for scope in ("mean", "std", "pooled"):
                    w.writerow([v, n, scope, *[f"{ev.summary[v][n][scope][m]:.6g}" for m in METRICS]])
    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "fold", "target", "true", *VARIANTS])
        base = ev.pooled[VARIANTS[0]]
        Ycat = np.concatenate(base["Y"])
        Pcat = {v: np.concatenate(ev.pooled[v]["P"]) for v in VARIANTS}
        for i, (did, fo) in enumerate(zip(base["ids"], base["fold"])):
            for j, n in enumerate(names):
                w.writerow([did, fo, n, f"{Ycat[i, j]:.6g}", *[f"{Pcat[v][i, j]:.6g}" for v in VARIANTS]])
    save_json(out / "run.json", {"spec": run.result_spec, "stages": run.stage_keys()})


def summary_table(summary: dict, names: list[str]) -> str:
    """Pooled PCC / R^2 / MAPE of every target and variant, as aligned text lines."""
    lines = [f"{'target':14s} {'variant':10s} {'PCC':>7s} {'R2':>7s} {'MAPE %':>9s}"]
    for n in names:
        for v in VARIANTS:
            p = summary[v][n]["pooled"]
            lines.append(f"{n:14s} {v:10s} {p['pcc']:7.3f} {p['r2']:7.3f} {p['mape']:9.2f}")
    return "\n".join(lines)
