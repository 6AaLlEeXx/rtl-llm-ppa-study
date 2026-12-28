"""Tests for independent per-target KRR evaluation, kernel centering, and per-target lambda tuning."""
from __future__ import annotations

import csv
import json

import numpy as np

from ppa_helpers import cache_dirs, kc, toy_targets  # noqa: F401  (fixtures)


def test_select_lambda_loo_matches_naive():
    """Closed-form LOO MSE in select_lambda_loo matches explicit n-fold leave-one-out KRR."""
    from ppa_kernel.run.evaluate_per_target import select_lambda_loo

    rng = np.random.default_rng(7)
    n = 14
    Phi = rng.standard_normal((n, 6))
    K = Phi @ Phi.T
    y = Phi[:, 0] * 2.0 - Phi[:, 1] + 0.1 * rng.standard_normal(n)
    grid = (1e-5, 1e-3, 1e-2, 1e-1, 1.0)

    best_rel, best_lam, norm_val, alpha = select_lambda_loo(K, y, grid)
    evals = np.linalg.eigvalsh(K)
    np.testing.assert_allclose(norm_val, evals[-1], rtol=1e-10)
    np.testing.assert_allclose((K + best_lam * np.eye(n)) @ alpha, y, rtol=1e-8, atol=1e-8)

    naive_mses = []
    for rel in grid:
        lam = rel * evals[-1]
        errs = []
        for i in range(n):
            keep = [idx for idx in range(n) if idx != i]
            K_sub = K[np.ix_(keep, keep)]
            a_sub = np.linalg.solve(K_sub + lam * np.eye(n - 1), y[keep])
            pred_i = float(K[i, keep] @ a_sub)
            errs.append((y[i] - pred_i) ** 2)
        naive_mses.append(float(np.mean(errs)))
    expected_best = grid[int(np.argmin(naive_mses))]
    assert best_rel == expected_best


def test_kernel_centering_matches_explicit_feature_centering():
    """center_exact and center_nystrom match explicit feature centering in RKHS."""
    from ppa_kernel.run.evaluate_per_target import center_exact, center_nystrom

    rng = np.random.default_rng(3)
    Phi_tr = rng.standard_normal((12, 7)) + 3.0
    Phi_va = rng.standard_normal((5, 7)) + 3.0
    K_tt = Phi_tr @ Phi_tr.T
    K_vt = Phi_va @ Phi_tr.T

    K_tt_c, K_vt_c = center_exact(K_tt, K_vt)
    mu = Phi_tr.mean(0, keepdims=True)
    Phi_tr_c, Phi_va_c = Phi_tr - mu, Phi_va - mu
    np.testing.assert_allclose(K_tt_c, Phi_tr_c @ Phi_tr_c.T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K_vt_c, Phi_va_c @ Phi_tr_c.T, rtol=1e-10, atol=1e-10)

    # Nystrom centered around landmark subset (and equal to center_exact when all train are landmarks)
    lm_idx = np.array([0, 3, 5, 8, 10])
    Phi_m = Phi_tr[lm_idx]
    K_nm_c, K_mm_c, K_vm_c = center_nystrom(Phi_tr @ Phi_m.T, Phi_m @ Phi_m.T, Phi_va @ Phi_m.T)
    mu_m = Phi_m.mean(0, keepdims=True)
    np.testing.assert_allclose(K_nm_c, (Phi_tr - mu_m) @ (Phi_m - mu_m).T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K_mm_c, (Phi_m - mu_m) @ (Phi_m - mu_m).T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K_vm_c, (Phi_va - mu_m) @ (Phi_m - mu_m).T, rtol=1e-10, atol=1e-10)

    K_nn_c, K_mm_full_c, K_vn_c = center_nystrom(K_tt, K_tt, K_vt)
    np.testing.assert_allclose(K_nn_c, K_tt_c, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K_mm_full_c, K_tt_c, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(K_vn_c, K_vt_c, rtol=1e-10, atol=1e-10)


def test_per_target_isolates_noisy_target_and_uses_own_op_norm():
    """Coupled cross-blocks or high-norm second target must not pollute target 0 under evaluate_per_target."""
    from ppa_kernel.gradients.linear_probe import LinearProbe
    from ppa_kernel.kernels.variants import FoldKernels
    from ppa_kernel.run.evaluate_per_target import evaluate_per_target
    from ppa_kernel.run.folds import Fold
    from ppa_kernel.run.stages import Embeddings, FoldProbe

    class DummyRun:
        def __init__(self, Y):
            self.N, self.d = Y.shape
            self.ids = [f"d{i}" for i in range(self.N)]
            self.folds = [Fold(0, np.arange(8), np.arange(8, 12), self.d, None)]
            self.k = {
                "metrics": {"mape_eps": 1e-9},
                "kernel": {"layer_weighting": "none"},
                "ntk": {"outputs": "full"},
                "krr": {"method": "exact", "lambda_rel": 0.01, "part_weights": [1, 1],
                        "normalize_parts": False, "nystrom_m": 100, "cg_tol": 1e-8, "cg_max_iter": 500, "seed": 0},
            }

            class Tgt:
                names = ["clean_t", "noisy_t"]
                kinds = ["none", "none"]

                def __init__(self, arr):
                    self.Y = arr
                    self.Yt = arr

            self.targets = Tgt(Y)
            self.logs = []

        def log(self, msg):
            self.logs.append(msg)

    rng = np.random.default_rng(11)
    N, D, d = 12, 5, 2
    E = rng.standard_normal((N, D))
    probe = LinearProbe(np.zeros(D), np.ones(D), rng.standard_normal((d, D)), np.ones(d))
    fp = FoldProbe(probe, np.zeros(d), np.ones(d))
    emb = Embeddings([f"d{i}" for i in range(N)], E, E, np.arange(N), np.ones(N))

    # Build a block-structured PSD kernel where output 1 has 100x larger norm AND nonzero cross-blocks
    F_rows = np.zeros((N * d, 10))
    F0 = rng.standard_normal((N, 10))
    F1 = 100.0 * rng.standard_normal((N, 10))
    F_rows[0::2] = F0
    F_rows[1::2] = F1
    K_lora_a = F_rows @ F_rows.T
    K_probe_a = np.kron(E @ E.T + 1.0, np.eye(d))

    # Perturb output 1 features by 10x and alter target 1 values arbitrarily -> target 0 must stay identical
    F_rows_b = F_rows.copy()
    F_rows_b[1::2] *= 10.0
    K_lora_b = F_rows_b @ F_rows_b.T

    Y_a = rng.standard_normal((N, d)) + 5.0
    Y_b = Y_a.copy()
    Y_b[:, 1] = rng.standard_normal(N) * 500.0

    ka = FoldKernels(K_lora_a, K_lora_a, np.diag(K_lora_a), np.diag(K_lora_a), K_probe_a, np.diag(K_probe_a))
    kb = FoldKernels(K_lora_b, K_lora_b, np.diag(K_lora_b), np.diag(K_lora_b), K_probe_a, np.diag(K_probe_a))

    ev_a = evaluate_per_target(DummyRun(Y_a), emb, [fp], [ka], tune_lambda=True, center=True)
    ev_b = evaluate_per_target(DummyRun(Y_b), emb, [fp], [kb], tune_lambda=True, center=True)

    np.testing.assert_allclose(ev_a.pooled["entk"]["P"][0][:, 0], ev_b.pooled["entk"]["P"][0][:, 0], rtol=1e-12)
    np.testing.assert_allclose(ev_a.pooled["lora_ntk"]["P"][0][:, 0], ev_b.pooled["lora_ntk"]["P"][0][:, 0], rtol=1e-12)
    va_lora = ev_a.folds[0]["variants"]["lora_ntk"]
    assert va_lora["op_norm"]["noisy_t"] > 100.0 * va_lora["op_norm"]["clean_t"]
    assert va_lora["correction_rel_norm"]["clean_t"] > 0.0


def test_per_target_pipeline_cli_and_solvers(kc):
    """pipeline --per-target and evaluate_per_target CLI reuse cached stages, keep original results, and run exact/nystrom/cg."""
    from ppa_kernel.pipeline import main as pipeline_main
    from ppa_kernel.run.evaluate_per_target import main as per_target_main

    path, _ = kc
    orig_out = pipeline_main([path])
    root = orig_out.parent
    orig_json = (orig_out / "results.json").read_text()
    before = {s: cache_dirs(root, s) for s in ("embeddings", "probe", "grads", "kernels")}

    pt_out = pipeline_main([path, "--per-target", "--tune-lambda", "--center-kernel"])
    assert pt_out != orig_out and pt_out.name.endswith("__per_target__tune_lambda__center_kernel")
    assert (orig_out / "results.json").read_text() == orig_json
    assert {s: cache_dirs(root, s) for s in before} == before          # reused all cached stages

    pt_res = json.loads((pt_out / "results.json").read_text())
    assert pt_res["settings"]["per_target"]["enabled"] is True
    assert pt_res["settings"]["per_target"]["tune_lambda"] is True
    assert pt_res["settings"]["per_target"]["center_kernel"] is True
    for fold in pt_res["folds"]:
        assert fold["variants"]["probe"]["lambda"] is None
        for v in ("probe_ntk", "lora_ntk", "entk"):
            info = fold["variants"][v]
            assert set(info["lambda"]) == {"toy_a", "toy_b"}
            assert set(info["lambda_rel"]) == {"toy_a", "toy_b"}
            assert set(info["op_norm"]) == {"toy_a", "toy_b"}
            assert set(info["correction_rel_norm"]) == {"toy_a", "toy_b"}

    csv_rows = list(csv.DictReader((pt_out / "results.csv").open()))
    assert len(csv_rows) == 4 * 2 * 3

    # Standalone module invocation detects results_done and lands in the same folder
    again = per_target_main([path, "--tune-lambda", "--center-kernel"])
    assert again == pt_out

    # CG and Nystrom per-target + tuning + centering
    cg_out = per_target_main([path, 'krr.method="cg"', "--tune-lambda", "--center-kernel"])
    cg_res = json.loads((cg_out / "results.json").read_text())
    assert all(np.isfinite(cg_res["summary"]["entk"][t]["pooled"]["mae"]) for t in ("toy_a", "toy_b"))

    ny_out = per_target_main([path, 'krr.method="nystrom"', "krr.nystrom_m=6", "--tune-lambda", "--center-kernel"])
    ny_res = json.loads((ny_out / "results.json").read_text())
    assert all(np.isfinite(ny_res["summary"]["entk"][t]["pooled"]["mae"]) for t in ("toy_a", "toy_b"))

    # Custom lambda_grid + sweep compatibility
    from ppa_kernel.sweep import main as sweep_main
    grid_out = per_target_main([path, "--lambda-grid", "1e-4,1e-2,1.0", "--center-kernel"])
    assert "lambda_grid=0.0001,0.01,1" in grid_out.name
    sw_out = sweep_main([path, "krr.part_weights=[[1,1],[0,1]]", "--per-target", "--tune-lambda", "--name", "pt_sw"])
    sw_rows = list(csv.DictReader((sw_out / "sweep.csv").open()))
    assert len(sw_rows) == 2 * 4 * 2 * 2


def test_select_lambda_loo_centered_matches_naive_and_avoids_leakage():
    """Centered LOO matches explicit re-centered LOO and does not collapse to 1e-8 on zero-mean noise."""
    from ppa_kernel.run.evaluate_per_target import center_exact, select_lambda_loo

    rng = np.random.default_rng(19)
    n = 16
    Phi = rng.standard_normal((n, 8)) + 1.5
    K = Phi @ Phi.T
    y = Phi[:, 0] * 1.5 - Phi[:, 2] + 0.4 * rng.standard_normal(n) + 3.0
    grid = (1e-8, 1e-5, 1e-3, 1e-1, 1.0, 10.0, 100.0)

    best_rel, best_lam, norm_val, alpha = select_lambda_loo(K, y, grid, center=True)
    K_c, _ = center_exact(K, K[:1])
    np.testing.assert_allclose(norm_val, np.linalg.eigvalsh(K_c)[-1], rtol=1e-8)
    np.testing.assert_allclose(alpha.sum(), 0.0, atol=1e-8)
    np.testing.assert_allclose((K_c + best_lam * np.eye(n)) @ alpha, y - y.mean(), rtol=1e-7, atol=1e-7)

    naive_mses = []
    for rel in grid:
        lam = rel * norm_val
        errs = []
        for i in range(n):
            keep = [idx for idx in range(n) if idx != i]
            K_sub_c, K_i_c = center_exact(K[np.ix_(keep, keep)], K[np.ix_([i], keep)])
            y_sub = y[keep]
            ym = y_sub.mean()
            a_sub = np.linalg.solve(K_sub_c + lam * np.eye(n - 1), y_sub - ym)
            pred_i = ym + float((K_i_c @ a_sub).item())
            errs.append((y[i] - pred_i) ** 2)
        naive_mses.append(float(np.mean(errs)))
    assert best_rel == grid[int(np.argmin(naive_mses))]

    # Zero-mean noise (as from a linear probe with bias): global-centered K_c leaks y_i = -sum_{j!=i} y_j
    # and tricks uncentered LOO into picking 1e-8, while center=True avoids that collapse.
    Phi_full = rng.standard_normal((32, 32))
    K_full = Phi_full @ Phi_full.T
    y_noise = rng.standard_normal(32)
    y_noise -= y_noise.mean()
    K_full_c, _ = center_exact(K_full, K_full[:1])
    leaky_rel, _, _, _ = select_lambda_loo(K_full_c, y_noise, grid, center=False)
    fixed_rel, _, _, _ = select_lambda_loo(K_full, y_noise, grid, center=True)
    assert leaky_rel == 1e-8
    assert fixed_rel >= 1.0
