"""ppa_kernel gradients on the toy model: the eNTK features are gradients of the documented model.

What must hold: the differentiable embeddings equal the Embedder's; the new LoRA changes nothing (B = 0),
sits only below the read layer, has no gradient in A and matches finite differences in B; the per-chunk
VJP route equals the gradient of the combined vector; features follow the trained adapter; the kernel is the
first-order change of the model (the definition of the eNTK); LoRA-B gradients are s * (df/dW) A^T.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ppa_helpers import CN, kc, loaded, raw_grad, toy_text  # noqa: F401  (fixtures)


@pytest.mark.parametrize("overrides", [
    [],
    ['embedding.pooling=["code_mean","code_max"]', "embedding.layers=[0.5,1.0]", 'embedding.layer_aggregation="concat"'],
    ["embedding.answer_fields.enabled=true", 'embedding.answer_fields.pooling="concat"', 'embedding.token_norm="layernorm"'],
    ['embedding.pooling=["all_mean"]', "embedding.normalize=false"],
])
def test_diff_embed_equals_embedder(trained_run, overrides):
    from config import load_config
    from embedding import Embedder
    from embedding.pipelines.designs import combine_chunks, unit_rows
    from mlops.loading import load_model
    from ppa_kernel.gradients.diff_embed import DiffEmbedder
    path, run = trained_run
    cfg = load_config(path, overrides + ["model.merge_lora=false"])
    lm = load_model(cfg, training=False, checkpoint_dir=str(run / "best"))
    diff, emb = DiffEmbedder(cfg, lm), Embedder(cfg, loaded=lm)
    chunks = diff.chunks(toy_text(0))
    ref = emb.embed_code_ids(chunks)
    ours = np.stack([diff.chunk_vector(c).detach().numpy() for c in chunks])
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-6)
    ntok = np.array([len(c) for c in chunks], dtype=float)
    e = diff.design_vector(torch.tensor(ours), ntok).numpy()
    np.testing.assert_allclose(e, combine_chunks(unit_rows(ours), ntok)[1], rtol=1e-5, atol=1e-6)


def test_new_lora_changes_nothing_and_sits_below_the_read_layer(raw_grad):
    rg, texts, embs, _, lm = raw_grad
    after = rg.diff.embed(texts[0])
    assert np.array_equal(after[1], embs[0][1])                     # B = 0: identical vectors
    assert set(rg.lora.blocks) == {0, 1}                             # layer 0.5 of 4 blocks -> blocks 0, 1
    names = [n for n, _ in lm.model.named_modules() if ".ntk" in n or n.endswith("ntk")]
    assert names and all(".layers.0." in n or ".layers.1." in n for n in names)
    assert all(not p.requires_grad for n, p in lm.model.named_parameters() if ".lora_B.ntk." not in n)


def test_lora_gradients(raw_grad):
    rg, texts, embs, probe, _ = raw_grad
    chunks = rg.diff.chunks(texts[0])
    grads = rg.design_grads(chunks, embs[0][1], embs[0][2], [probe])[0]          # [output][piece]
    assert all(any(g.abs().sum() > 0 for g in out) for out in grads)

    def f(k):
        with torch.no_grad():
            vecs = torch.stack([rg.diff.chunk_vector(c) for c in chunks])
            return float(probe(rg.diff.design_vector(vecs, embs[0][2]))[k])
    m, (i, j), h = 3, (1, 0), 1e-2                                     # finite differences in one B entry
    B = rg.params[m]
    for k in range(2):
        with torch.no_grad():
            B[i, j] += h
        up = f(k)
        with torch.no_grad():
            B[i, j] -= 2 * h
        down = f(k)
        with torch.no_grad():
            B[i, j] += h
        assert abs((up - down) / (2 * h) - float(grads[k][m][i, j])) <= 1e-2 * max(1e-3, abs(float(grads[k][m][i, j])))
    with torch.no_grad():
        B[i, j] = 0.0
    for a in rg.lora._a:                                               # grad_A = 0 while B = 0
        a.requires_grad_(True)
    v = rg.diff.chunk_vector(chunks[0])
    ga = torch.autograd.grad(probe(rg.diff.design_vector(v[None], embs[0][2][:1]))[0], rg.lora._a, allow_unused=True)
    assert all(g is None or float(g.abs().max()) == 0 for g in ga)
    for a in rg.lora._a:
        a.requires_grad_(False)


def test_stale_embeddings_and_nonzero_b_stop(raw_grad):
    rg, texts, embs, probe, _ = raw_grad
    chunks = rg.diff.chunks(texts[1])
    with pytest.raises(RuntimeError, match="differs from the stored embedding"):
        rg.design_grads(chunks, embs[1][1] + 0.1, embs[1][2], [probe])
    with torch.no_grad():
        rg.params[0][0, 0] = 1.0
    with pytest.raises(RuntimeError, match="B is not zero"):
        rg.design_grads(chunks, embs[1][1], embs[1][2], [probe])


def test_multi_chunk_gradients(kc):
    """A design split into chunks: the VJP route equals the gradient of the combined vector."""
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    path, _ = kc
    setup = load_kernel_config(path, ["ntk.gradient_checkpointing=true",
                                      'base.overrides=["rtl.chunk_tokens=48", "rtl.min_overlap_tokens=8"]'])
    rg = RawGrad(setup.kcfg, setup.cfg, loaded(setup))
    rg.set_seed(1)
    text = toy_text(1)
    e, vecs, ntok = rg.diff.embed(text)
    chunks = rg.diff.chunks(text)
    assert len(chunks) > 1
    probe = fit_probe(np.stack([e, -e, e + 0.1]), np.array([[1.0], [0.0], [0.5]]), 0.1)
    ours = rg.design_grads(chunks, vecs, ntok, [probe])[0][0]
    with torch.enable_grad():
        out = probe(rg.diff.design_vector(torch.stack([rg.diff.chunk_vector(c) for c in chunks]), ntok))[0]
        ref = torch.autograd.grad(out, rg.params)
    for a, b in zip(ours, ref):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-7)


def test_backward_batch_changes_nothing(kc):
    """ntk.backward_batch only groups the backward passes: one at a time, groups of 3 (with a remainder) and all
    at once give identical gradients; a bad value stops."""
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config, read_kernel_config
    path, _ = kc
    with pytest.raises(ValueError, match="backward_batch"):
        read_kernel_config(path, ["ntk.backward_batch=0"])
    setup = load_kernel_config(path, ['base.overrides=["rtl.chunk_tokens=48", "rtl.min_overlap_tokens=8"]'])
    rg = RawGrad(setup.kcfg, setup.cfg, loaded(setup))
    rg.set_seed(4)
    text = toy_text(1)
    e, vecs, ntok = rg.diff.embed(text)
    rng = np.random.default_rng(0)
    probes = [fit_probe(np.stack([e, -e, e + 0.1]), rng.standard_normal((3, 2)), 0.1) for _ in range(2)]   # 4 pairs
    out = {}
    for batch in (1, 3, None):
        rg.backward_batch = batch
        out[batch] = torch.cat([g.flatten() for per in rg.design_grads(rg.diff.chunks(text), vecs, ntok, probes)
                                for o in per for g in o])
    assert torch.equal(out[1], out[3]) and torch.equal(out[1], out[None])


def test_features_follow_the_trained_adapter(kc):
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    path, _ = kc
    text = toy_text(2)
    out = []
    for pre in (False, True):
        setup = load_kernel_config(path, ["embedding.layers=[0.5]"], pretrained=pre)
        rg = RawGrad(setup.kcfg, setup.cfg, loaded(setup))
        rg.set_seed(0)
        e, vecs, ntok = rg.diff.embed(text)
        probe = fit_probe(np.stack([np.ones_like(e), -np.ones_like(e)]), np.array([[1.0], [-1.0]]), 1.0)
        out.append(torch.cat([g.flatten() for g in rg.design_grads(rg.diff.chunks(text), vecs, ntok, [probe])[0][0]]))
    assert not torch.allclose(out[0], out[1])


def test_entk_is_the_first_order_change_of_the_model(kc):
    """A gradient step on (x', l) changes f_k(x) by -eta * K((x,k),(x',l)) up to O(eta^2): the definition of the
    eNTK, here with the probe and the LoRA part together (identity transform)."""
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    path, _ = kc
    setup = load_kernel_config(path, ['ntk.transform="identity"', "ntk.keep=1.0", "ntk.gradient_checkpointing=false"])
    rg = RawGrad(setup.kcfg, setup.cfg, loaded(setup))
    rg.set_seed(3)
    texts = [toy_text(0), toy_text(1)]
    embs = [rg.diff.embed(t) for t in texts]
    probe = fit_probe(np.stack([embs[0][0], embs[1][0], 0.5 * embs[0][0] + 0.1]),
                      np.random.default_rng(0).standard_normal((3, 2)), 0.3)

    def f(i):
        with torch.no_grad():
            v = torch.stack([rg.diff.chunk_vector(c) for c in rg.diff.chunks(texts[i])])
            return probe(rg.diff.design_vector(v, embs[i][2])).double().numpy()
    K = rg.pair_kernel(texts[0], texts[1], probe)
    g = rg.design_grads(rg.diff.chunks(texts[1]), embs[1][1], embs[1][2], [probe])[0][0]      # output l = 0
    probe.zero_grad()
    probe(torch.tensor(embs[1][0]))[0].backward()
    base, errors = f(0), []
    for eta in (4e-4, 1e-4):
        with torch.no_grad():
            for p, gp in zip(rg.params, g):
                p -= eta * gp
            probe.W -= eta * probe.W.grad
            probe.b -= eta * probe.b.grad
        change = f(0) - base
        with torch.no_grad():
            for p in rg.params:
                p.zero_()
            probe.W += eta * probe.W.grad
            probe.b += eta * probe.b.grad
        errors.append(np.abs(change + eta * K[:, 0]).max() / np.abs(eta * K[:, 0]).max())
    assert errors[1] < 5e-3 and errors[1] < errors[0] / 2          # first order: the error shrinks with eta


def test_lora_b_gradient_is_a_projection_of_the_weight_gradient(kc):
    """grad_B f = s * (df/dW) A^T for every adapted matrix (W + s B A x with B = 0): the structure behind
    the paper's Thm. 7.2."""
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.ntk_lora import ADAPTER
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    path, _ = kc
    setup = load_kernel_config(path, ["ntk.gradient_checkpointing=false"])
    lm = loaded(setup)
    rg = RawGrad(setup.kcfg, setup.cfg, lm)
    rg.set_seed(0)
    text = toy_text(2)
    e, vecs, ntok = rg.diff.embed(text)
    probe = fit_probe(np.stack([e, -e]), np.array([[1.0], [-1.0]]), 1.0)
    modules = dict(lm.model.named_modules())
    for m in (0, len(rg.params) // 2, len(rg.params) - 1):
        mod = modules[rg.lora.pieces[m][0].rsplit(".lora_B", 1)[0]]
        W, A, s = mod.base_layer.weight, mod.lora_A[ADAPTER].weight, mod.scaling[ADAPTER]
        W.requires_grad_(True)
        with torch.enable_grad():
            v = torch.stack([rg.diff.chunk_vector(c) for c in rg.diff.chunks(text)])
            gW, gB = torch.autograd.grad(probe(rg.diff.design_vector(v, ntok))[0], [W, rg.params[m]])
        W.requires_grad_(False)
        torch.testing.assert_close(gB, s * gW @ A.T, rtol=1e-4, atol=1e-6 * float(gB.abs().max()))


def test_all_mean_pooling_propagates_to_raw_grad_and_dream(kc, tmp_path):
    """embedding.pooling=["all_mean"] flows through KernelSetup -> DiffEmbedder -> RawGrad Jacobian."""
    import json
    from conftest import FIX, base_config
    from ppa_kernel.gradients.linear_probe import fit_probe
    from ppa_kernel.gradients.raw_grad import RawGrad
    from ppa_kernel.inputs.config import load_kernel_config
    from ppa_helpers import CN, kernel_config, write_leakage

    path, _ = kc
    text = toy_text(0)

    grads_by_pool = {}
    for pool in ("answer", "all_mean"):
        setup = load_kernel_config(path, [f'embedding.pooling=["{pool}"]', "ntk.gradient_checkpointing=false"])
        assert setup.cfg["embedding"]["pooling"] == [pool]
        lm = loaded(setup)
        rg = RawGrad(setup.kcfg, setup.cfg, lm)
        assert rg.diff.emb.ecfg["pooling"] == [pool]
        rg.set_seed(0)
        e, vecs, ntok = rg.diff.embed(text)
        probe = fit_probe(np.stack([e, -e, e + 0.1]), np.array([[1.0], [-1.0], [0.5]]), 1.0)
        g = rg.design_grads(rg.diff.chunks(text), vecs, ntok, [probe])[0][0]
        grads_by_pool[pool] = torch.cat([x.flatten() for x in g])
    assert not torch.allclose(grads_by_pool["answer"], grads_by_pool["all_mean"])

    # Also verify on Dream (shift=1) toy model with finite-difference check
    base = base_config(tmp_path)
    base["model"] = {"name": str(FIX / "toy" / "dream"), "family": "diffusion", "dtype": "float32",
                     "require_contract": False}
    base["baseline"] = {"model": str(FIX / "toy" / "qwen")}
    base["prompt_style"] = "chat"
    base_path = tmp_path / "dream_base.json"
    base_path.write_text(json.dumps(base))
    leak = write_leakage(tmp_path / "dream_leak", tmp_path / "cache", config="dream_base")
    (tmp_path / "dream_pk").mkdir(parents=True, exist_ok=True)
    dream_kc = kernel_config(tmp_path / "dream_pk", str(base_path), leak)
    setup_d = load_kernel_config(dream_kc, ['embedding.pooling=["all_mean"]', "ntk.gradient_checkpointing=false"],
                                 pretrained=True)
    assert setup_d.cfg["embedding"]["pooling"] == ["all_mean"]
    rg_d = RawGrad(setup_d.kcfg, setup_d.cfg, loaded(setup_d))
    rg_d.set_seed(2)
    chunks = rg_d.diff.chunks(text)
    e, vecs, ntok = rg_d.diff.embed(text)
    probe_d = fit_probe(np.stack([e, -e, e + 0.1]), np.array([[1.0], [-1.0], [0.5]]), 1.0)
    g_d = rg_d.design_grads(chunks, vecs, ntok, [probe_d])[0][0]
    m, (i, j), h = len(rg_d.params) // 2, (0, 0), 1e-2
    B = rg_d.params[m]
    with torch.no_grad():
        B[i, j] += h
        up = float(probe_d(rg_d.diff.design_vector(torch.stack([rg_d.diff.chunk_vector(c) for c in chunks]), ntok))[0])
        B[i, j] -= 2 * h
        down = float(probe_d(rg_d.diff.design_vector(torch.stack([rg_d.diff.chunk_vector(c) for c in chunks]), ntok))[0])
        B[i, j] += h
    assert abs((up - down) / (2 * h) - float(g_d[m][i, j])) <= 1e-2 * max(1e-3, abs(float(g_d[m][i, j])))
