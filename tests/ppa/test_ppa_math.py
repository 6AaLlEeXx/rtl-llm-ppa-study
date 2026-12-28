"""ppa_kernel maths without a model: transforms, packed features, kernels, KRR (docs/PPA_KERNEL.md, sections 1-3).

What must hold: the closed-form probe kernel equals the kernel of explicit probe gradients; thresholded sign
features keep exactly the largest entries; packing round-trips; the packed ternary kernel is exact integers
and splits exactly by block; Nystrom columns are columns of the full kernel; the KRR solvers agree with the
closed form; the variants combine the parts as documented; the config's choices are the registries' keys.
"""
from __future__ import annotations

import numpy as np
import torch


def test_probe_kernel_is_the_kernel_of_probe_gradients():
    from ppa_kernel.features import transform_piece
    from ppa_kernel.gradients.linear_probe import LinearProbe
    from ppa_kernel.kernels import probe_kernel
    rng = np.random.default_rng(0)
    d, D, N = 3, 10, 4
    probe = LinearProbe(np.zeros(D), np.ones(D), rng.standard_normal((d, D)), np.zeros(d))
    Z = rng.standard_normal((N, D))
    for kind, keep in (("sign_threshold", 0.2), ("sign", 1.0), ("identity", 1.0)):
        feats = []
        for z in Z:
            for k in range(d):
                gw, gb = torch.autograd.grad(probe(torch.tensor(z, dtype=torch.float32))[k], [probe.W, probe.b])
                assert not torch.cat([gw[:k], gw[k + 1:]]).any()                # only row k is filled
                rows = [transform_piece(gw[r], kind, keep).double() if r == k else torch.zeros(D, dtype=torch.float64)
                        for r in range(d)]
                feats.append(torch.cat(rows + [transform_piece(gb, kind, keep).double()]))
        F = torch.stack(feats).numpy()
        K, diag = probe_kernel(Z, d, kind, keep, None)
        np.testing.assert_allclose(K, F @ F.T, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(diag, np.diag(F @ F.T), rtol=1e-6, atol=1e-6)


def test_ternary_features_and_exact_block_kernels():
    from ppa_kernel.features import PieceLayout, kept_count, pack_ternary, transform_piece, unpack_ternary
    from ppa_kernel.kernels import RowStore, lora_kernels
    rng = np.random.default_rng(0)
    g = torch.tensor(rng.standard_normal((7, 3)), dtype=torch.float32)
    t = transform_piece(g, "sign_threshold", 0.25)
    assert int((t != 0).sum()) == kept_count(21, 0.25) == 6
    top = torch.topk(g.flatten().abs(), 6).indices
    assert torch.equal(t[top], torch.sign(g.flatten()[top]).to(torch.int8))
    p, m = pack_ternary(t.numpy())
    assert np.array_equal(unpack_ternary(p, m, 21), t.numpy())

    sizes, blocks = [13, 8, 21, 5], [0, 0, 1, 2]
    layout = PieceLayout([f"p{i}" for i in range(4)], sizes, blocks, ternary=True)
    assert layout.block_range(0) == (0, 2 + 1) and layout.width == 2 + 1 + 3 + 1     # byte-aligned pieces
    rows_t = [[transform_piece(torch.tensor(rng.standard_normal(s)), "sign_threshold", 0.4) for s in sizes]
              for _ in range(6)]
    packed = [layout.row(r) for r in rows_t]
    store = RowStore.from_arrays(True, plus=np.stack([a for a, _ in packed]), minus=np.stack([b for _, b in packed]))
    dense = np.stack([torch.cat(r).numpy().astype(np.float64) for r in rows_t])
    K = lora_kernels(store, layout, None, torch.device("cpu"), 8, save_blocks=True)
    assert np.array_equal(K["lora"], dense @ dense.T)                                     # exact integers
    assert np.array_equal(sum(K[f"block_{b}"].astype(np.float64) for b in (0, 1, 2)), K["lora"])
    cols = np.array([1, 4])
    Kc = lora_kernels(store, layout, cols, torch.device("cpu"), 16, save_blocks=False)
    assert np.array_equal(Kc["lora"], K["lora"][:, cols]) and np.array_equal(Kc["diag"], np.diag(K["lora"]))


def test_rows_are_design_major():
    from ppa_kernel.features import output_of, rows_of
    assert rows_of([0, 2], 3).tolist() == [0, 1, 2, 6, 7, 8]
    assert output_of(rows_of([0, 2], 3), 3).tolist() == [0, 1, 2, 0, 1, 2]


def test_krr_solvers():
    from ppa_kernel.regression import KRR, op_norm
    rng = np.random.default_rng(0)
    Phi, y = rng.standard_normal((30, 8)), rng.standard_normal(30)
    K = Phi @ Phi.T

    assert abs(op_norm(K) - np.linalg.eigvalsh(K)[-1]) < 1e-6 * np.linalg.eigvalsh(K)[-1]
    exact = KRR("exact", 0.05).fit(K[:20, :20], y[:20])
    ref = K[20:, :20] @ np.linalg.solve(K[:20, :20] + 0.05 * np.linalg.eigvalsh(K[:20, :20])[-1] * np.eye(20), y[:20])
    np.testing.assert_allclose(exact.predict(K[20:, :20]), ref, rtol=1e-6, atol=1e-8)
    cg = KRR("cg", 0.05, cg_tol=1e-12, cg_max_iter=500).fit(K[:20, :20], y[:20])
    np.testing.assert_allclose(cg.predict(K[20:, :20]), ref, rtol=1e-5, atol=1e-7)
    ny = KRR("nystrom", 0.05).fit(K[:20, :20], y[:20], K_mm=K[:20, :20])            # all rows as landmarks
    np.testing.assert_allclose(ny.predict(K[20:, :20]), ref, rtol=1e-4, atol=1e-6)
    feats = KRR("exact", 0.05).fit_features(Phi[:20], y[:20])
    np.testing.assert_allclose(feats.predict_features(Phi[20:]), ref, rtol=1e-6, atol=1e-8)
    assert np.all(KRR("exact", 0.1).fit(np.zeros((4, 4)), np.ones(4)).predict(np.zeros((2, 4))) == 0)


def test_variants_combine_the_parts_as_documented():
    from ppa_kernel.kernels import VARIANTS, FoldKernels, KernelSettings, variant_kernel
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((6, 3)), rng.standard_normal((6, 3))
    K = FoldKernels(lora=A @ A.T, lora_blocknorm=2 * A @ A.T, diag=np.diag(A @ A.T), diag_blocknorm=2 * np.diag(A @ A.T),
                    probe=B @ B.T, diag_probe=np.diag(B @ B.T))
    tr, cols = np.arange(4), np.arange(6)
    assert VARIANTS == ("probe", "probe_ntk", "lora_ntk", "entk")
    raw = KernelSettings("none", False, False, (0.5, 2.0), d=2)
    assert np.array_equal(variant_kernel(K, "entk", raw, tr, cols), 0.5 * K.probe + 2.0 * K.lora)
    norm = KernelSettings("none", False, True, (1, 1), d=2)
    Kl = variant_kernel(K, "lora_ntk", norm, tr, cols)
    assert abs(np.diag(Kl)[tr].mean() - 1) < 1e-12                         # unit mean diagonal over training rows
    per = KernelSettings("normalize", True, False, (1, 1), d=2)
    Kl = variant_kernel(K, "lora_ntk", per, tr, cols)
    assert np.all(Kl[0::2, 1::2] == 0) and np.array_equal(Kl[0::2, 0::2], K.lora_blocknorm[0::2, 0::2])


def test_config_choices_are_the_registries():
    from ppa_kernel.features import TRANSFORMS
    from ppa_kernel.inputs.config import CHOICES, TARGET_TRANSFORMS
    from ppa_kernel.inputs.targets import FORWARD, INVERSE
    from ppa_kernel.regression import KRR
    assert CHOICES["ntk.transform"] == set(TRANSFORMS) and CHOICES["krr.method"] == set(KRR.METHODS)
    assert TARGET_TRANSFORMS == set(FORWARD) == set(INVERSE)
    y = np.array([[0.5, -3.0, 2.0]])
    for kind in FORWARD:
        v = np.abs(y) if kind == "log10" else y
        np.testing.assert_allclose(INVERSE[kind](FORWARD[kind](v)), v)            # every transform inverts
