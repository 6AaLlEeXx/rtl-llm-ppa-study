"""Independent per-target KRR evaluation, optional kernel centering, and per-target lambda tuning.

Unlike ``evaluate.py`` (which stacks all ``d`` targets into one ``[N*d, N*d]`` system with a shared
``lambda``), ``evaluate_per_target`` slices each target ``j in 0..d-1`` independently so noisy targets do
not leak through cross-blocks or inflate a shared operator norm. Supports both ``exact``/``cg`` and
``nystrom`` (via ``output_of(fold.columns, d) == j``), optional training-kernel centering ``H K H``, and
optional per-target ``lambda_rel`` selection (closed-form Leave-One-Out CV for ``exact``; internal CV split
for ``nystrom`` / ``cg``).

Can also be invoked directly as a standalone runner::

    python -m ppa_kernel.run.evaluate_per_target [kernel config] [key=value ...] [--tune-lambda] [--center-kernel]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from ..features.layout import output_of
from ..inputs import targets as T
from ..kernels import VARIANTS, FoldKernels, KernelSettings
from ..kernels.variants import VARIANT_KERNELS
from ..regression.krr import KRR, op_norm
from ..regression.metrics import all_metrics
from .evaluate import Evaluation, summarize

DEFAULT_LAMBDA_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def parse_lambda_grid(raw: str | list | tuple | None) -> tuple[float, ...] | None:
    """Parse ``--lambda-grid`` (comma-separated floats or JSON list) into a validated tuple."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("lambda_grid must not be empty")
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError(f"lambda_grid JSON must be a list, got {parsed!r}")
            vals = parsed
        else:
            vals = [float(part.strip()) for part in text.split(",") if part.strip()]
    else:
        vals = list(raw)
    if not vals:
        raise ValueError("lambda_grid must contain at least one value")
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"lambda_grid entries must be numbers, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"lambda_grid entries must be finite numbers >= 0, got {v!r}")
        out.append(fv)
    return tuple(out)


def center_exact(K_tt: np.ndarray, K_vt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center training kernel ``H K_tt H`` and validation-to-train kernel ``K_vt`` relative to train."""
    K_tt = np.asarray(K_tt, dtype=np.float64)
    K_vt = np.asarray(K_vt, dtype=np.float64)
    row_mean_tr = K_tt.mean(axis=1, keepdims=True)
    col_mean_tr = K_tt.mean(axis=0, keepdims=True)
    grand_mean = float(K_tt.mean())
    K_tt_c = K_tt - row_mean_tr - col_mean_tr + grand_mean
    K_tt_c = 0.5 * (K_tt_c + K_tt_c.T)
    K_vt_c = K_vt - K_vt.mean(axis=1, keepdims=True) - col_mean_tr + grand_mean
    return K_tt_c, K_vt_c


def center_nystrom(K_nm: np.ndarray, K_mm: np.ndarray,
                   K_vm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center Nystrom blocks around the landmark feature mean so landmark/train/val stay consistent."""
    K_nm = np.asarray(K_nm, dtype=np.float64)
    K_mm = np.asarray(K_mm, dtype=np.float64)
    K_vm = np.asarray(K_vm, dtype=np.float64)
    col_mean_m = K_mm.mean(axis=0, keepdims=True)
    row_mean_m = K_mm.mean(axis=1, keepdims=True)
    grand_mean_m = float(K_mm.mean())
    K_mm_c = K_mm - row_mean_m - col_mean_m + grand_mean_m
    K_mm_c = 0.5 * (K_mm_c + K_mm_c.T)
    K_nm_c = K_nm - K_nm.mean(axis=1, keepdims=True) - col_mean_m + grand_mean_m
    K_vm_c = K_vm - K_vm.mean(axis=1, keepdims=True) - col_mean_m + grand_mean_m
    return K_nm_c, K_mm_c, K_vm_c


def select_lambda_loo(K_tt: np.ndarray, y: np.ndarray,
                      grid: tuple[float, ...] | list[float],
                      *, center: bool = False) -> tuple[float, float, float, np.ndarray]:
    """Closed-form Leave-One-Out selection of ``lambda_rel`` via one eigendecomposition of ``K_tt``.

    When ``center=True``, ``K_tt`` must be the *uncentered* training kernel: LOO is evaluated for the
    augmented system ``(K + lam I) alpha + b 1 = y, 1^T alpha = 0``, which equals re-centering inside
    every LOO fold and avoids the global-centering leakage where ``loo_err -> 0`` as ``lam -> 0``.

    Returns:
        ``(best_lambda_rel, best_lambda, op_norm_val, alpha)``.
    """
    if not grid:
        raise ValueError("lambda_grid must not be empty")
    K_sym = 0.5 * (np.asarray(K_tt, dtype=np.float64) + np.asarray(K_tt, dtype=np.float64).T)
    y = np.asarray(y, dtype=np.float64)
    if center:
        K_c, _ = center_exact(K_sym, K_sym[:1])
        norm = op_norm(K_c)
    else:
        norm = 0.0
    evals, Q = np.linalg.eigh(K_sym)
    evals = np.maximum(evals, 0.0)
    if not center:
        norm = float(evals[-1]) if evals.size else 0.0
    if norm <= 0.0 or len(y) < 2:
        return float(grid[0]), 0.0, 0.0, np.zeros(len(y), dtype=np.float64)

    Qty = Q.T @ y
    Q2 = Q * Q
    Qt1 = Q.T @ np.ones(len(y), dtype=np.float64) if center else None
    mean_eig = max(float(evals.mean()), 1e-30)
    best_mse = float("inf")
    best = None
    for rel in grid:
        rel_f = float(rel)
        lam = rel_f * norm
        lam_eff = lam if lam > 0.0 else 1e-10 * mean_eig
        inv_eig = 1.0 / (evals + lam_eff)
        if center:
            assert Qt1 is not None
            c1 = inv_eig * Qt1
            cy = inv_eig * Qty
            u = Q @ c1
            v = Q @ cy
            s = max(float(Qt1 @ c1), 1e-30)
            alpha = v - (float(Qt1 @ cy) / s) * u
            inv_diag = np.maximum((Q2 @ inv_eig) - (u * u) / s, 1e-30)
        else:
            alpha = Q @ (inv_eig * Qty)
            inv_diag = np.maximum(Q2 @ inv_eig, 1e-30)
        loo_err = alpha / inv_diag
        mse = float(np.mean(loo_err * loo_err))
        if mse < best_mse:
            best_mse = mse
            best = (rel_f, lam, norm, alpha)
    assert best is not None
    return best


def select_lambda_cv(method: str, grid: tuple[float, ...] | list[float], seed: int, cg_tol: float,
                     cg_max_iter: int, y: np.ndarray, *, K_tt: np.ndarray | None = None,
                     K_nm: np.ndarray | None = None, K_mm: np.ndarray | None = None,
                     center: bool = False) -> float:
    """Internal K-fold CV selection of ``lambda_rel`` for ``cg`` or ``nystrom``."""
    if not grid:
        raise ValueError("lambda_grid must not be empty")
    n = len(y)
    if n < 2:
        return float(grid[0])
    n_splits = min(5, n)
    perm = np.random.default_rng(seed).permutation(n)
    parts = [np.sort(p) for p in np.array_split(perm, n_splits)]
    splits = [(np.setdiff1d(np.arange(n), val, assume_unique=True), val) for val in parts]

    best_mse = float("inf")
    best_rel = None
    last_err = None
    for rel in grid:
        rel_f = float(rel)
        sq_errs = []
        failed = False
        for itr, iva in splits:
            try:
                model = KRR(method, rel_f, cg_tol, cg_max_iter)
                if method == "nystrom":
                    model.fit(K_nm[itr], y[itr], K_mm=K_mm)
                    pred = model.predict(K_nm[iva])
                else:
                    K_tr = K_tt[np.ix_(itr, itr)]
                    K_va = K_tt[np.ix_(iva, itr)]
                    if center:
                        K_tr, K_va = center_exact(K_tr, K_va)
                    model.fit(K_tr, y[itr])
                    pred = model.predict(K_va)
                sq_errs.append(float(np.sum((y[iva] - pred) ** 2)))
            except ValueError as err:
                last_err = err
                failed = True
                break
        if failed:
            continue
        mse = sum(sq_errs) / n
        if mse < best_mse:
            best_mse = mse
            best_rel = rel_f
    if best_rel is None:
        raise last_err if last_err is not None else ValueError("all lambda candidates failed")
    return best_rel


def _slice_blocks(mat: np.ndarray, diag: np.ndarray, tr_j: np.ndarray, va_j: np.ndarray,
                  col_pos_j: np.ndarray | None, lm_rows_j: np.ndarray | None,
                  normalize: bool) -> tuple[np.ndarray, ...]:
    """Slice exact or Nystrom blocks of one kernel matrix for target ``j`` and optionally normalize."""
    scale = max(float(diag[tr_j].mean()), 1e-30) if normalize else 1.0
    if col_pos_j is None:
        return (
            np.asarray(mat[np.ix_(tr_j, tr_j)], dtype=np.float64) / scale,
            np.asarray(mat[np.ix_(va_j, tr_j)], dtype=np.float64) / scale,
        )
    return (
        np.asarray(mat[np.ix_(tr_j, col_pos_j)], dtype=np.float64) / scale,
        np.asarray(mat[np.ix_(lm_rows_j, col_pos_j)], dtype=np.float64) / scale,
        np.asarray(mat[np.ix_(va_j, col_pos_j)], dtype=np.float64) / scale,
    )


def target_kernel_blocks(K: FoldKernels, variant_name: str, settings: KernelSettings, fold,
                         target_idx: int) -> tuple[np.ndarray, ...] | None:
    """Return ``(K_tt, K_vt)`` for exact/cg or ``(K_nm, K_mm, K_vm)`` for nystrom on target ``target_idx``.

    Returns ``None`` only if Nystrom has zero landmark columns belonging to ``target_idx``.
    """
    d = settings.d
    tr_j = fold.train * d + target_idx
    va_j = fold.val * d + target_idx
    if fold.columns is None:
        col_pos_j, lm_rows_j = None, None
    else:
        col_pos_j = np.flatnonzero(output_of(fold.columns, d) == target_idx)
        if len(col_pos_j) == 0:
            return None
        lm_rows_j = fold.columns[col_pos_j]

    norm = settings.normalize_parts
    if variant_name == "probe_ntk":
        return _slice_blocks(K.probe, K.diag_probe, tr_j, va_j, col_pos_j, lm_rows_j, norm)
    kl_src, dl_src = (K.lora_blocknorm, K.diag_blocknorm) if settings.layer_weighting == "normalize" else (K.lora, K.diag)
    if variant_name == "lora_ntk":
        return _slice_blocks(kl_src, dl_src, tr_j, va_j, col_pos_j, lm_rows_j, norm)

    kp_blks = _slice_blocks(K.probe, K.diag_probe, tr_j, va_j, col_pos_j, lm_rows_j, norm)
    kl_blks = _slice_blocks(kl_src, dl_src, tr_j, va_j, col_pos_j, lm_rows_j, norm)
    fn = VARIANT_KERNELS[variant_name]
    return tuple(fn(kp, kl, settings.part_weights) for kp, kl in zip(kp_blks, kl_blks))


def krr_residual_target(blocks: tuple[np.ndarray, ...] | None, y_train: np.ndarray, n_val: int,
                        krr_cfg: dict, *, tune_lambda: bool = False,
                        lambda_grid: tuple[float, ...] | None = None,
                        center: bool = False) -> tuple[np.ndarray, float, float, float]:
    """Fit single-target KRR residual predictor; returns ``(pred_val, lam, op_norm_val, lambda_rel)``."""
    r = krr_cfg
    method = r["method"]
    default_rel = float(r["lambda_rel"])
    if blocks is None:
        return np.zeros(n_val, dtype=np.float64), 0.0, 0.0, default_rel
    grid = tuple(lambda_grid) if lambda_grid is not None else DEFAULT_LAMBDA_GRID
    y_train = np.asarray(y_train, dtype=np.float64)

    if method == "nystrom":
        K_nm, K_mm, K_vm = blocks
        if center:
            K_nm, K_mm, K_vm = center_nystrom(K_nm, K_mm, K_vm)
        mm_norm = op_norm(K_mm)
        est_norm = float(mm_norm * K_nm.shape[0] / K_mm.shape[0]) if mm_norm > 0 else 0.0
        chosen_rel = (select_lambda_cv("nystrom", grid, r["seed"], r["cg_tol"], r["cg_max_iter"],
                                       y_train, K_nm=K_nm, K_mm=K_mm, center=False)
                      if tune_lambda else default_rel)
        model = KRR("nystrom", chosen_rel, r["cg_tol"], r["cg_max_iter"]).fit(K_nm, y_train, K_mm=K_mm)
        return model.predict(K_vm), float(model.lam), est_norm, chosen_rel

    K_tt, K_vt = blocks
    if method == "exact" and tune_lambda:
        chosen_rel, lam, norm_val, alpha = select_lambda_loo(K_tt, y_train, grid, center=center)
        if center:
            _, K_vt_c = center_exact(K_tt, K_vt)
            return float(y_train.mean()) + np.asarray(K_vt_c, dtype=np.float64) @ alpha, float(lam), float(norm_val), chosen_rel
        return np.asarray(K_vt, dtype=np.float64) @ alpha, float(lam), float(norm_val), chosen_rel

    if tune_lambda:
        chosen_rel = select_lambda_cv("cg", grid, r["seed"], r["cg_tol"], r["cg_max_iter"],
                                      y_train, K_tt=K_tt, center=center)
    else:
        chosen_rel = default_rel
    y_mean = float(y_train.mean()) if center else 0.0
    if center:
        K_tt, K_vt = center_exact(K_tt, K_vt)
    y_fit = y_train - y_mean if center else y_train
    norm_val = op_norm(0.5 * (K_tt + K_tt.T))
    model = KRR(method, chosen_rel, r["cg_tol"], r["cg_max_iter"]).fit(K_tt, y_fit)
    return y_mean + model.predict(K_vt), float(model.lam), float(norm_val), chosen_rel


def _relative_norm(r_j: np.ndarray, f0_j: np.ndarray) -> float | None:
    """``||r_j|| / ||f0_j||``, or None when ``||f0_j|| == 0`` (safe for JSON)."""
    denom = float(np.linalg.norm(f0_j))
    if denom <= 0.0:
        return None
    return float(np.linalg.norm(r_j) / denom)


def evaluate_per_target(run, emb, probes: list, kernels: list[FoldKernels], *, tune_lambda: bool = False,
                        lambda_grid: tuple[float, ...] | list[float] | None = None,
                        center: bool = False) -> Evaluation:
    """Independent per-target KRR over folds and variants, with per-target diagnostics."""
    names, eps = run.targets.names, run.k["metrics"]["mape_eps"]
    Y, Yt, kinds, d = run.targets.Y, run.targets.Yt, run.targets.kinds, run.d
    settings = KernelSettings.from_config(run.k, d)
    grid = parse_lambda_grid(lambda_grid) if lambda_grid is not None else (DEFAULT_LAMBDA_GRID if tune_lambda else None)
    folds_out = []
    pooled = {v: {"Y": [], "P": [], "Yt": [], "Pt": [], "ids": [], "fold": []} for v in VARIANTS}
    rel_norms = {v: [[] for _ in range(d)] for v in VARIANT_KERNELS}

    for fold, pr, K in zip(run.folds, probes, kernels):
        val = fold.val
        f0 = pr.probe.numpy_outputs(emb.E)                              # [N, d], standardised scale
        resid = pr.standardize(Yt) - f0                                 # [N, d]
        entry = {"fold": fold.index, "n_train": int(len(fold.train)), "n_val": int(len(val)),
                 "val_ids": [run.ids[i] for i in val], "variants": {}}
        for v in VARIANTS:
            pred = f0[val].copy()
            v_info: dict = {}
            if v == "probe":
                v_info["lambda"] = None
            else:
                lams, lam_rels, op_norms, corr_norms = {}, {}, {}, {}
                for j, name in enumerate(names):
                    blocks = target_kernel_blocks(K, v, settings, fold, j)
                    r_j, lam_j, norm_j, rel_j = krr_residual_target(
                        blocks, resid[fold.train, j], len(val), run.k["krr"],
                        tune_lambda=tune_lambda, lambda_grid=grid, center=center,
                    )
                    pred[:, j] += r_j
                    lams[name] = lam_j
                    lam_rels[name] = rel_j
                    op_norms[name] = norm_j
                    rn = _relative_norm(r_j, f0[val, j])
                    corr_norms[name] = rn
                    if rn is not None:
                        rel_norms[v][j].append(rn)
                v_info["lambda"] = lams
                v_info["lambda_rel"] = lam_rels
                v_info["op_norm"] = op_norms
                v_info["correction_rel_norm"] = corr_norms
            Pt = pr.unstandardize(pred)
            P = T.inverse(Pt, kinds)
            v_info["targets"] = {
                n: all_metrics(Y[val, j], P[:, j], Yt[val, j], Pt[:, j], eps) for j, n in enumerate(names)
            }
            entry["variants"][v] = v_info
            for key, arr in (("Y", Y[val]), ("P", P), ("Yt", Yt[val]), ("Pt", Pt)):
                pooled[v][key].append(arr)
            pooled[v]["ids"] += [run.ids[i] for i in val]
            pooled[v]["fold"] += [fold.index] * len(val)
        folds_out.append(entry)

    if hasattr(run, "log"):
        diag_parts = []
        for v in VARIANT_KERNELS:
            means = [f"{n}={np.mean(rel_norms[v][j]):.3f}" if rel_norms[v][j] else f"{n}=n/a"
                     for j, n in enumerate(names)]
            diag_parts.append(f"{v}({', '.join(means)})")
        run.log("per-target mean ||r_j||/||f0_val||: " + " | ".join(diag_parts))
    return Evaluation(folds_out, summarize(folds_out, pooled, names, eps), pooled)


def main(argv: list[str] | None = None):
    """Standalone CLI entry point for per-target KRR evaluation (reuses cached stages)."""
    from ..inputs.config import load_kernel_config
    from ..pipeline import add_eval_arguments, add_model_arguments, parse_known
    from .runner import KernelRun

    ap = argparse.ArgumentParser(prog="python -m ppa_kernel.run.evaluate_per_target", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(ap)
    add_eval_arguments(ap)
    ap.add_argument("--force", action="store_true", help="recompute the results even if they exist")
    args = parse_known(ap, sys.argv[1:] if argv is None else argv)
    grid = parse_lambda_grid(args.lambda_grid)
    setup = load_kernel_config(
        args.config, args.overrides, args.model, args.pretrained, args.checkpoint,
        per_target=True, tune_lambda=bool(args.tune_lambda or grid is not None),
        center_kernel=args.center_kernel, lambda_grid=grid,
    )
    return KernelRun(setup).run(force=args.force)


if __name__ == "__main__":
    main()
