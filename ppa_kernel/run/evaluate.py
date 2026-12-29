"""The results stage: KRR for every fold and variant, metrics per fold, their mean / std, and pooled.

KRR predicts the **residual** of the fold's probe (Malladi et al., App. A.3): with f0 the probe's outputs on
the standardised target scale,

    y_hat(x) = f0(x) + K(x, X_train) alpha,     (K_train + lambda I) alpha = y_train - f0(X_train)

(Nystrom: the landmark columns instead of all training columns). The ``probe`` variant is f0 alone.
Predictions are taken back to the original scale (standardisation, then the target transform) for the
metrics; ``*_t`` metrics are on the transformed scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..inputs import targets as T
from ..kernels import VARIANTS, FoldKernels, KernelSettings, variant_kernel
from ..regression.krr import KRR
from ..regression.metrics import METRICS, all_metrics


@dataclass
class Evaluation:
    """Everything the report writes.

    Attributes:
        folds: per fold: sizes, validation ids and, per variant, lambda and metrics per target.
        summary: per variant and target: ``mean`` / ``std`` over folds and ``pooled`` metrics.
        pooled: per variant: all validation predictions (``Y``, ``P``, ``Yt``, ``Pt`` [n, d] lists per fold,
            ``ids``, ``fold``), in fold order.
    """
    folds: list
    summary: dict
    pooled: dict


def krr_residual(Kv: np.ndarray, resid: np.ndarray, fold, krr_cfg: dict) -> tuple[np.ndarray, float]:
    """``(predicted residual of the validation rows [n_val * d], lambda)`` for one fold's variant kernel."""
    r = krr_cfg
    tr, va = fold.train_rows, fold.val_rows
    model = KRR(r["method"], r["lambda_rel"], r["cg_tol"], r["cg_max_iter"])
    if r["method"] == "nystrom":                                   # the kernel's columns are the landmarks
        model.fit(Kv[tr], resid[tr], K_mm=Kv[fold.columns])
        return model.predict(Kv[va]), model.lam
    model.fit(Kv[np.ix_(tr, tr)], resid[tr])
    return model.predict(Kv[np.ix_(va, tr)]), model.lam


def evaluate(run, emb, probes: list, kernels: list[FoldKernels]) -> Evaluation:
    """KRR and metrics for every fold and variant of ``run`` (see the module docstring)."""
    names, eps = run.targets.names, run.k["metrics"]["mape_eps"]
    Y, Yt, kinds, d = run.targets.Y, run.targets.Yt, run.targets.kinds, run.d
    settings = KernelSettings.from_config(run.k, d)
    folds_out = []
    pooled = {v: {"Y": [], "P": [], "Yt": [], "Pt": [], "ids": [], "fold": []} for v in VARIANTS}
    for fold, pr, K in zip(run.folds, probes, kernels):
        val = fold.val
        f0 = pr.probe.numpy_outputs(emb.E)                          # [N, d], standardised scale
        resid = (pr.standardize(Yt) - f0).ravel()
        cols = fold.kernel_columns(run.N * d)
        entry = {"fold": fold.index, "n_train": int(len(fold.train)), "n_val": int(len(val)),
                 "val_ids": [run.ids[i] for i in val], "variants": {}}
        for v in VARIANTS:
            pred, lam = f0[val].copy(), None
            if v != "probe":
                Kv = variant_kernel(K, v, settings, fold.train_rows, cols)
                r, lam = krr_residual(Kv, resid, fold, run.k["krr"])
                pred = pred + r.reshape(len(val), d)
            Pt = pr.unstandardize(pred)
            P = T.inverse(Pt, kinds)
            entry["variants"][v] = {"lambda": lam, "targets": {
                n: all_metrics(Y[val, j], P[:, j], Yt[val, j], Pt[:, j], eps) for j, n in enumerate(names)}}
            for key, arr in (("Y", Y[val]), ("P", P), ("Yt", Yt[val]), ("Pt", Pt)):
                pooled[v][key].append(arr)
            pooled[v]["ids"] += [run.ids[i] for i in val]
            pooled[v]["fold"] += [fold.index] * len(val)
        folds_out.append(entry)
    return Evaluation(folds_out, summarize(folds_out, pooled, names, eps), pooled)


def summarize(folds_out: list, pooled: dict, names: list[str], eps: float) -> dict:
    """Per variant and target: fold ``mean`` / ``std`` (NaN folds ignored) and metrics of all predictions pooled."""
    summary = {}
    for v in VARIANTS:
        cat = {key: np.concatenate(pooled[v][key]) for key in ("Y", "P", "Yt", "Pt")}
        summary[v] = {}
        for j, n in enumerate(names):
            per = [fo["variants"][v]["targets"][n] for fo in folds_out]
            summary[v][n] = {"mean": {m: float(np.nanmean([p[m] for p in per])) for m in METRICS},
                             "std": {m: float(np.nanstd([p[m] for p in per])) for m in METRICS},
                             "pooled": all_metrics(cat["Y"][:, j], cat["P"][:, j], cat["Yt"][:, j], cat["Pt"][:, j], eps)}
    return summary
