"""Training with the new defaults: complementary masks, curriculum stages, the balanced periodic validation
subset with per-category metrics, the full final validation, and keeping every checkpoint.

What must hold: complementary masks split the targets exactly and both estimates are unbiased for the same
bound; a curriculum trains its stages in order, resumes exactly inside a stage and refuses to be cut or
changed; per-category metrics and the overall one come from the same forward passes.
"""
from __future__ import annotations

import csv
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file

from mlops.encoders.diffusion_rtl import objective as dobj
from test_prepare import write_deeprtl

NEW = {"objective": {"loss_scope": "response", "complementary_masks": False, "eval_masks": "complementary"},
       "training": {"match_arm_token_count": False, "eval_rows": 512, "final_eval_full": True,
                    "keep_last_checkpoints": None, "eval_mc_samples": 2, "final_eval_mc_samples": 2}}


def deeprtl_cfg(toy_cfg, **extra) -> str:
    """The toy config on DeepRTL-format data with the new training defaults (+ ``extra`` sections merged)."""
    path, tmp = toy_cfg
    write_deeprtl(tmp / "deeprtl.jsonl", n=40)
    cfg = json.loads(open(path).read())
    cfg["data"].update({"sources": [{"registry": "deeprtl", "path": str(tmp / "deeprtl.jsonl")}], "split_by": "similarity",
                        "val_fraction": 0.25, "filters": {"min_chars": 0},
                        "deeprtl": {"categories": {"line_level": 0.0, "functional": 1.0, "specs": 1.0}}})
    for sec, vals in NEW.items():
        cfg[sec] = {**cfg.get(sec, {}), **vals}
    for sec, vals in extra.items():
        if isinstance(vals, dict):
            cfg[sec] = {**cfg.get(sec, {}), **vals}
            if sec == "data" and "deeprtl" in vals:
                cfg["data"]["deeprtl"] = {**{"categories": {"line_level": 0.0}}, **vals["deeprtl"]}
        else:
            cfg[sec] = vals
    out = tmp / "arena.json"
    out.write_text(json.dumps(cfg, indent=1))
    return str(out)


def rows(run, name):
    with open(run / f"metrics/{name}.csv") as f:
        return list(csv.DictReader(f))


# complementary masks
@pytest.mark.parametrize("masking", ["exact", "bernoulli"])
def test_complementary_masks_partition_the_targets(masking):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 50, (64, 30), generator=g)
    maskable = torch.rand(64, 30, generator=g) < 0.7
    t = torch.rand(64, generator=g) * 0.98 + 0.01
    (_, a, wa), (_, b, wb) = dobj.complementary_pair(ids, maskable, t, 1, masking, g)
    assert not (a & b).any() and torch.equal(a | b, maskable)                   # every target exactly once


@pytest.mark.parametrize("masking", ["exact", "bernoulli"])
def test_complementary_estimates_are_unbiased(masking):
    """With a synthetic loss whose bound is known in closed form, both members of the pair (and the old
    independent estimator) average to the bound."""
    L, n = 12, 200_000
    a = torch.linspace(0.5, 2.0, L)                                    # per-token loss scale
    exact = (a.sum() / L * sum(1 + l / L for l in range(1, L + 1))).item()  # sum_l f(l)/l, f(l) = l/L*A*(1+l/L)
    g = torch.Generator().manual_seed(1)
    ids, maskable = torch.zeros(n, L, dtype=torch.long), torch.ones(n, L, dtype=torch.bool)
    eps = 1e-3 if masking == "bernoulli" else 0.0
    t = eps + (1 - 2 * eps) * torch.rand(n, generator=g)
    est = []
    for _, m, w in dobj.complementary_pair(ids, maskable, t, 1, masking, g):
        ratio = m.float().mean(1, keepdim=True)
        est.append((m * a * (1 + ratio) * w).sum(1).mean().item())
    for e in est:
        assert abs(e - exact) / exact < 0.02, (est, exact)


def test_training_with_complementary_masks_uses_both_copies():
    from conftest import DIFFUSION
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(DIFFUSION)                 # the loss mechanics only
    ids = torch.randint(5, 100, (3, 20))
    maskable = torch.zeros(3, 20, dtype=torch.bool)
    maskable[:, 8:] = True
    batch = {"input_ids": ids, "maskable": maskable, "attention_mask": None}
    ocfg = {"masking": "exact", "t_sampling": "stratified", "eps": 1e-3, "complementary_masks": True}
    loss, stats = dobj.compute_loss(model, batch, ocfg, 3, torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and stats["tokens"] == 36 and stats["loss_tokens"] == 36   # each target once
    with pytest.raises(ValueError, match="even number"):
        dobj.evaluate(model, [batch], {**ocfg, "eval_masks": "complementary"}, 3, mc_samples=3)


# curriculum
def test_curriculum_plan_and_replay():
    from mlops.training import curriculum
    cats = ["specs"] * 10 + ["functional"] * 20
    cfg = {"seed": 0, "training": {"epochs": 1},
           "data": {"deeprtl": {"categories": {"line_level": 0.0}, "curriculum": ["functional", "specs"], "replay": 0.5}}}
    p = curriculum.plan(cfg, cats)
    assert [x["stage"] for x in p] == ["functional", "specs"]
    assert set(p[0]["rows"]) == set(range(10, 30))
    replayed = set(p[1]["rows"]) - set(range(10))
    assert len(p[1]["rows"]) == 15 and replayed <= set(range(10, 30))         # 0.5 x 10 rows of stage 1
    with pytest.raises(SystemExit, match="belong to no stage"):
        curriculum.plan(cfg, cats + ["other"])
    with pytest.raises(SystemExit, match="stops the curriculum"):
        curriculum.total_steps(p, 30, 2, 2, max_steps=3)
    assert curriculum.total_steps(p, 30, 2, 2, max_steps=None) == (10 + 8) // 2
    assert curriculum.fingerprint(curriculum.plan({**cfg, "data": {"deeprtl": None}}, cats)) == "mix"


def test_curriculum_run_trains_stages_in_order_and_resumes_exactly(toy_cfg, cli):
    path = deeprtl_cfg(toy_cfg, data={"deeprtl": {"curriculum": ["specs", "functional"]}},
                       training={"max_steps": None, "eval_every": 1000, "save_every": 3, "log_every": 1,
                                 "micro_batch_size": 8, "grad_accum_steps": 2})
    tmp = toy_cfg[1]
    cli("train", path, "run_name=cur")
    run = tmp / "runs/cur"
    stages = [int(r["stage"]) for r in rows(run, "train")]
    assert stages == sorted(stages) and set(stages) == {0, 1}                 # specs first, then functional
    data = json.loads((run / "data.json").read_text())
    assert [c["stage"] for c in data["curriculum"]] == ["specs", "functional"]
    # interrupted inside the run: resumes at the same stage and batch, same result
    shutil.copytree(run, tmp / "runs/cur2")
    ckpts = sorted((tmp / "runs/cur2/checkpoints").glob("step_*"))
    for later in ckpts[1:] + [tmp / "runs/cur2/final", tmp / "runs/cur2/best"]:
        shutil.rmtree(later, ignore_errors=True)
    cli("train", path, "run_name=cur2")
    a = load_file(str(run / "final/adapter_model.safetensors"))
    b = load_file(str(tmp / "runs/cur2/final/adapter_model.safetensors"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    # another plan on resume stops: epochs may change for a mix, but they reorder a curriculum's passes
    shutil.rmtree(tmp / "runs/cur2/final")
    with pytest.raises(SystemExit, match="another data plan"):
        cli("train", path, "run_name=cur2", "training.epochs=2")
    with pytest.raises(SystemExit, match="other settings"):
        cli("train", path, "run_name=cur2", "data.deeprtl.replay=0.3")


# validation
def test_balanced_periodic_subset_full_final_eval_and_per_category_metrics(toy_cfg, cli):
    path = deeprtl_cfg(toy_cfg, training={"eval_rows": 8, "max_steps": 2, "eval_every": 1, "save_every": 1})
    tmp = toy_cfg[1]
    cli("train", path, "run_name=ev")
    run = tmp / "runs/ev"
    info = json.loads((run / "data.json").read_text())["evaluation_rows"]
    assert info["periodic"] == {"functional": 4, "specs": 4}                  # balanced: 8 rows, 4 per category
    assert info["final"] == info["validation_rows_per_category"]              # every validation row at the end
    for tag in ("eval", "final_eval"):
        r = rows(run, tag)[-1]
        assert {"nll_bound", "nll_bound_specs", "nll_bound_functional", "acc_specs"} <= set(r)
    final = rows(run, "final_eval")[-1]
    # the overall bound is the token-weighted mean of the per-category bounds: between them
    lo, hi = sorted(float(final[f"nll_bound_{c}"]) for c in ("specs", "functional"))
    assert lo <= float(final["nll_bound"]) <= hi
    # keep_last_checkpoints null: every checkpoint is kept
    assert len(list((run / "checkpoints").glob("step_*"))) == 2


def test_keep_last_checkpoints_must_be_null_or_positive(toy_cfg, cli):
    with pytest.raises(ValueError, match="keep_last_checkpoints"):
        cli("train", toy_cfg[0], "training.keep_last_checkpoints=0")


def test_causal_partner_gets_the_same_validation_rows(toy_cfg, cli):
    path = deeprtl_cfg(toy_cfg, training={"eval_rows": 8, "max_steps": 2})
    tmp = toy_cfg[1]
    cli("train", path, "run_name=pair")
    cli("train", path, "run_name=pair", "--model", "llama")
    a = json.loads((tmp / "runs/pair/data.json").read_text())
    b = json.loads((tmp / "runs/pair-llama3/data.json").read_text())
    assert a["evaluation_rows"] == b["evaluation_rows"]
    assert {"nll", "nll_specs", "nll_functional"} <= set(rows(tmp / "runs/pair-llama3", "final_eval")[-1])
