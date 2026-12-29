"""Steps 2-3 of an embedding: vectors of every variant, compared with golden vectors.

What must hold: every variant gives the recorded vectors (tests/golden/embeddings.npz; a change to
them must be deliberate); a chunk's vector does not depend on what else is in its batch; the same
input gives the same vector twice; variants a model family cannot run, and settings that would give a
meaningless vector (raw code with an answer pooling, ``masked_mean`` without robust views), stop with a
clear error.

The golden vectors were recorded on CPU; another CPU may differ in the last bits, hence the tolerance.
Set ``GOLDEN_EXACT=1`` to require bit-identical vectors (for refactors on the machine that recorded them).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from config import load_config
from embedding import Embedder
from mlops.loading import load_model

from conftest import CAUSAL, FIX, GOLDEN

CODES = [(FIX / "designs" / d).joinpath(f).read_text() for d, f in
         [("counter", "rtl/counter.v"), ("fifo", "rtl/fifo.v"), ("alu", "rtl/alu.v"), ("uart_tx", "rtl/uart_tx.v")]]
CAUSAL_MODEL = [f"model.name={CAUSAL}", "model.family=autoregressive"]

RAW = ["embedding.raw_code=true", 'embedding.pooling=["code_mean"]']
VARIANTS = {   # name -> (overrides, causal)
    "default": ([], False),
    "pool_layers": (['embedding.pooling=["answer","code_mean","code_max","all_mean"]', "embedding.layers=[0.25,0.5,1.0]",
                     'embedding.layer_aggregation="concat"'], False),
    "layernorm": (['embedding.token_norm="layernorm"', "embedding.layers=[0.5,0.75]"], False),
    "function_prompt": (['embedding.prompt.preset="function"'], False),
    "code_only": (['embedding.prompt.preset="code_only"', 'embedding.pooling=["code_mean"]'], False),
    "no_normalize": (["embedding.normalize=false"], False),
    "fields_mean": (["embedding.answer_fields.enabled=true"], False),
    "fields_concat": (["embedding.answer_fields.enabled=true", 'embedding.answer_fields.pooling="concat"'], False),
    "robust": (["embedding.robust.enabled=true", "embedding.robust.num_views=3"], False),
    "robust_masked_full": (["embedding.robust.enabled=true", "embedding.robust.num_views=2",
                            'embedding.robust.pool_over="masked_and_answer"', 'embedding.robust.maskable="full"'], False),
    "causal": ([], True),
    "causal_pools": (['embedding.pooling=["answer","code_mean","all_mean"]', "embedding.layers=[0.5,1.0]"], True),
    # added with raw code and the fine-tuning (DeepRTL) format; the variants above are unchanged
    "raw_code": (RAW, False),
    "raw_code_max_all": (["embedding.raw_code=true", 'embedding.pooling=["code_max","all_mean"]'], False),
    "raw_robust_masked_mean": (["embedding.raw_code=true", 'embedding.pooling=["masked_mean"]',
                                "embedding.robust.enabled=true", "embedding.robust.num_views=3"], False),
    "deeprtl": (['embedding.prompt.preset="deeprtl"'], False),
    "deeprtl_boiler": (['embedding.prompt.preset="deeprtl_boiler"'], False),
    "deeprtl_boiler_robust": (['embedding.prompt.preset="deeprtl_boiler"', "embedding.robust.enabled=true",
                               "embedding.robust.num_views=2", 'embedding.robust.pool_over="masked_and_answer"'], False),
    "causal_raw_code": (RAW, True),
    "raw_last_token": (["embedding.raw_code=true", 'embedding.pooling=["last_token"]'], False),
    "causal_raw_last_token": (["embedding.raw_code=true", 'embedding.pooling=["last_token"]'], True),
    "poem": (['embedding.prompt.preset="poem"'], False),
    "causal_poem": (['embedding.prompt.preset="poem"'], True),
    "causal_deeprtl_boiler": (['embedding.prompt.preset="deeprtl_boiler"'], True),
}


@pytest.fixture(scope="module")
def models(session_cfg):
    path = session_cfg[0]
    return {False: load_model(load_config(path), checkpoint_dir=None),
            True: load_model(load_config(path, CAUSAL_MODEL), checkpoint_dir=None)}


def embedder(path, models, overrides, causal):
    return Embedder(load_config(path, list(overrides) + (CAUSAL_MODEL if causal else [])), loaded=models[causal])


def test_golden_vectors(session_cfg, models, update_golden):
    got, stats = {}, {}
    for name, (ov, causal) in VARIANTS.items():
        emb = embedder(session_cfg[0], models, ov, causal)
        out = emb.embed_code_ids_multi([emb._ids(c) for c in CODES])
        assert list(out) == emb.output_names()
        for k, v in out.items():
            assert v.shape[0] == len(CODES) and np.isfinite(v).all()
            got[f"{name}|{k}"] = v
        stats[name] = {"chunks": emb.stats.chunks, "openings_without_module": emb.stats.openings_without_module}
    path_v, path_s = GOLDEN / "embeddings.npz", GOLDEN / "embedding_stats.json"
    if update_golden:
        np.savez(path_v, **got)
        path_s.write_text(json.dumps(stats, indent=1))
    ref = np.load(path_v)
    assert sorted(ref.files) == sorted(got), "the set of variants / outputs changed"
    for k in ref.files:
        if os.environ.get("GOLDEN_EXACT"):
            assert np.array_equal(ref[k], got[k]), k
        else:
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-4, atol=1e-5, err_msg=k)
    assert stats == json.loads(path_s.read_text())


@pytest.mark.parametrize("variant", ["default", "robust", "fields_concat", "causal", "raw_code", "raw_robust_masked_mean",
                                     "deeprtl_boiler", "causal_deeprtl_boiler", "causal_raw_last_token"])
def test_vector_does_not_depend_on_the_batch(session_cfg, models, variant):
    """A design gets the same vector alone or together with others (e.g. with --only)."""
    ov, causal = VARIANTS[variant]
    emb = embedder(session_cfg[0], models, ov, causal)
    alone = emb.embed_code_ids([emb._ids(CODES[1])])
    emb2 = embedder(session_cfg[0], models, ov, causal)
    together = emb2.embed_code_ids([emb2._ids(c) for c in CODES])
    np.testing.assert_allclose(alone[0], together[1], atol=2e-5)


def test_same_input_same_vector(session_cfg, models):
    emb = embedder(session_cfg[0], models, VARIANTS["robust"][0], False)
    a = emb.embed_texts(CODES[:2])
    b = emb.embed_texts(CODES[:2])
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)          # embedding.normalize


def test_embed_texts_equals_embed_code_ids(session_cfg, models):
    emb = embedder(session_cfg[0], models, [], False)
    np.testing.assert_array_equal(emb.embed_texts(CODES[:2]), emb.embed_code_ids([emb._ids(c) for c in CODES[:2]]))


@pytest.mark.parametrize("overrides, message", [
    (["embedding.robust.enabled=true"], "robust vectors"),
    (["embedding.answer_fields.enabled=true"], "property fields"),
    (RAW + ["embedding.robust.enabled=true"], "robust vectors"),
])
def test_diffusion_only_features_stop_on_a_causal_lm(session_cfg, models, overrides, message):
    with pytest.raises(ValueError, match=message):
        embedder(session_cfg[0], models, overrides, True)


@pytest.mark.parametrize("overrides, message", [
    (["embedding.raw_code=true"], "no answer to pool"),                         # default pooling: answer
    (["embedding.raw_code=true", 'embedding.pooling=["code_mean","answer"]'], "no answer to pool"),
    (RAW + ["embedding.answer_fields.enabled=true"], "no property fields"),
    (RAW + ["embedding.robust.enabled=true", 'embedding.robust.maskable="prefix"'], "mask nothing"),
    (RAW + ['embedding.prompt.answer="Area:"'], "uses no prompt"),
    (['embedding.pooling=["masked_mean"]'], "robust.enabled=true"),
])
def test_contradictory_settings_stop(session_cfg, models, overrides, message):
    with pytest.raises(ValueError, match=message):
        embedder(session_cfg[0], models, overrides, False)


def test_raw_code_ignores_the_prompt_preset(session_cfg, models):
    """raw_code reads BOS + code whatever preset / style the config names (the preset is not used)."""
    a = embedder(session_cfg[0], models, RAW, False).embed_texts(CODES[:2])
    b = embedder(session_cfg[0], models, RAW + ['embedding.prompt.preset="function"', 'prompt_style="chat"'],
                 False).embed_texts(CODES[:2])
    np.testing.assert_array_equal(a, b)


def test_masked_mean_reads_only_masked_positions(session_cfg, models):
    """With every code token masked, masked_mean equals code_mean of the same (fully masked) view."""
    full = ["embedding.raw_code=true", "embedding.robust.enabled=true", "embedding.robust.num_views=1",
            "embedding.robust.mask_temperature=1.01"]
    m = embedder(session_cfg[0], models, full + ['embedding.pooling=["masked_mean"]'], False).embed_texts(CODES[:2])
    c = embedder(session_cfg[0], models, full + ['embedding.pooling=["code_mean"]'], False).embed_texts(CODES[:2])
    np.testing.assert_allclose(m, c, atol=1e-6)


def test_old_core_module_paths_still_import():
    """embedding/core was split into input/ and reading/; the old module paths give the same modules."""
    import importlib
    for old, new in (("roles", "input.roles"), ("layout", "input.layout"),
                     ("hidden", "reading.hidden"), ("pooling", "reading.pooling"), ("outputs", "reading.outputs")):
        assert importlib.import_module(f"embedding.core.{old}") is importlib.import_module(f"embedding.core.{new}")
    from embedding.core.reading import Reader, RobustReader  # noqa: F401


def test_last_token_is_the_last_real_position():
    """last_token takes each row's last non-padding position, with padding on the right or the left."""
    import torch
    from embedding.core.input.roles import CODE, PAD, PROMPT
    from embedding.core.reading.pooling import pool
    h = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    roles = torch.tensor([[PROMPT, CODE, CODE, PAD, PAD], [PAD, PROMPT, CODE, CODE, CODE]])
    out = pool(h, roles, "last_token")
    assert torch.equal(out[0], h[0, 2]) and torch.equal(out[1], h[1, 4])


def test_causal_raw_last_token_is_the_whole_code_read(session_cfg, models):
    """With raw code the read position is the last code token (nothing follows it), and its vector depends
    on the whole code: cutting the code's end changes it."""
    emb = embedder(session_cfg[0], models, ["embedding.raw_code=true", 'embedding.pooling=["last_token"]',
                                            "embedding.normalize=false"], True)
    ids = emb._ids(CODES[0])
    a = emb.embed_code_ids([ids])[0]
    lay_ids, _ = emb.build(ids)
    assert lay_ids[-1] == ids[-1]                                  # the read position is the last code token
    cut = emb.embed_code_ids([ids[:-5]])[0]
    assert not np.allclose(a, cut)                                 # and it does depend on the whole code
