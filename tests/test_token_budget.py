"""``training.max_tokens_per_micro_batch``: the rows of each optimizer step packed into micro-batches by tokens.

What must hold: every micro-batch's padded size stays within the budget (a longer row alone); each step holds
exactly the rows it holds without a budget, and its loss weights sum to 1, so the step's gradient is the same
(checked on the deterministic causal objective); without a budget the plan is the loop before budgets
existed (the golden-vector and exact-resume tests cover that); a run with a budget trains and resumes exactly.
"""
from __future__ import annotations

import random

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from mlops.data.batching import Collator, pack_by_tokens, padded_length
from mlops.encoders.causal_lm import objective as causal
from mlops.training.curriculum import step_plan

from conftest import CAUSAL


def test_packing_respects_the_budget():
    rng = random.Random(0)
    lengths = [rng.randint(5, 400) for _ in range(200)] + [900]
    rows = list(range(len(lengths)))
    packed = pack_by_tokens(rows, lengths, 1024)
    assert sorted(i for m in packed for i in m) == rows                     # every row exactly once
    for m in packed:
        size = len(m) * max(padded_length(lengths[i]) for i in m)
        assert size <= 1024 or len(m) == 1                                  # the 900-token row: alone
    assert packed == pack_by_tokens(list(reversed(rows)), lengths, 1024)    # deterministic


def test_steps_keep_their_rows():
    rng = random.Random(1)
    lengths = [rng.randint(5, 300) for _ in range(97)]
    passes = [{"stage": "mix", "rows": None}] * 2
    plain = step_plan(passes, 0, 0, lengths, 2, 4, 0, 20)
    packed = step_plan(passes, 0, 0, lengths, 2, 4, 0, 20, budget=600)
    for a, b in zip(plain, packed):
        assert sorted(i for m in a["micro"] for i in m) == sorted(i for m in b["micro"] for i in m)
        assert (a["epoch"], a["batch_in_epoch"]) == (b["epoch"], b["batch_in_epoch"])
        assert a["weights"] is None and abs(sum(b["weights"]) - 1) < 1e-9
    assert any(len(b["micro"]) < 4 for b in packed)                        # short rows: fewer forward passes
    assert any(a["epoch"] == 1 for a in plain)                             # steps run into the second pass


def test_the_gradient_of_a_step_does_not_depend_on_packing():
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(CAUSAL)
    model = AutoModelForCausalLM.from_pretrained(CAUSAL, torch_dtype=torch.float32)
    texts = ["module a; endmodule", "module counter (input clk, output reg q); always @(posedge clk) q <= ~q; endmodule",
             "assign y = a & b;", "module fifo (input clk, rst, push, pop, output full, empty); endmodule",
             "wire w;", "module m (input [7:0] a, b, output [8:0] s); assign s = a + b; endmodule"]
    rows = [{"input_ids": tok(t)["input_ids"] + [tok.eos_token_id], "prompt_len": 1} for t in texts]
    lengths = [len(r["input_ids"]) for r in rows]
    collate = Collator(tok, "response", "attention_mask")

    def grad(micro, weights, accum):
        model.zero_grad()
        for m, w in zip(micro, weights or [None] * len(micro)):
            loss, _ = causal.compute_loss(model, collate([rows[i] for i in m]), {})
            (loss / accum if w is None else loss * w).backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    passes = [{"stage": "mix", "rows": None}]
    plain = step_plan(passes, 0, 0, lengths, 2, 3, 0, 1)[0]
    packed = step_plan(passes, 0, 0, lengths, 2, 3, 0, 1, budget=64)[0]
    assert len(packed["micro"]) != len(plain["micro"]) or packed["micro"] != plain["micro"]
    assert torch.allclose(grad(plain["micro"], None, 3), grad(packed["micro"], packed["weights"], 3), atol=1e-6)


def test_a_run_with_a_budget_trains_and_resumes_exactly(toy_cfg, cli):
    import shutil
    path, tmp = toy_cfg
    budget = "training.max_tokens_per_micro_batch=1024"
    cli("train", path, "run_name=b", budget)
    shutil.copytree(tmp / "runs/b", tmp / "runs/b2")
    for later in ("checkpoints/step_000004", "final", "best"):
        shutil.rmtree(tmp / "runs/b2" / later)
    cli("train", path, "run_name=b2", budget)
    a = load_file(str(tmp / "runs/b/final/adapter_model.safetensors"))
    b = load_file(str(tmp / "runs/b2/final/adapter_model.safetensors"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="max_tokens_per_micro_batch"):
        cli("train", path, "run_name=c", "training.max_tokens_per_micro_batch=4")


def test_vram_check_runs_the_training_passes(toy_cfg, capsys):
    """The tool loads the model as training does and runs each budget in both shapes (no CUDA here: nothing is
    measured, so nothing is recommended); a recommendation needs every shape of a budget below the limit."""
    from tools.vram_check import main, recommend
    path, _ = toy_cfg
    assert main([path, "--budgets", "512,1024"]) == 0
    out = capsys.readouterr().out
    assert "no CUDA" in out and out.count("ran (no CUDA)") == 4
    def rows(peaks):
        return [{"budget": b, "shape": s, "ok": True, "peak_gb": g} for b, s, g in peaks]
    limit_27 = (32, 0.15)                                                   # 0.85 x 32 GB = 27.2 GB
    assert recommend(rows([(1, "long", 10), (1, "short", 9), (2, "long", 20), (2, "short", 26)]), *limit_27) == 2
    assert recommend(rows([(1, "long", 10), (1, "short", 9), (2, "long", 20), (2, "short", 30)]), *limit_27) == 1
    assert recommend(rows([(1, "long", 10), (1, "short", 9)]), None, 0.15) is None          # no GPU: no advice


def test_evaluation_budget_keeps_the_rows():
    """training.eval_max_tokens_per_micro_batch: every plan evaluates the same rows per group, packed by tokens."""
    from datasets import Dataset

    from mlops.training.validation import eval_plans
    rng = random.Random(2)
    n = 120
    val = Dataset.from_dict({"length": [rng.randint(5, 500) for _ in range(n)],
                             "category": [("functional", "specs")[i % 2] for i in range(n)]})
    tcfg = {"eval_rows": 40, "final_eval_full": True, "eval_max_batches": 50}
    plain = eval_plans(val, tcfg, 2, 0)
    packed = eval_plans(val, {**tcfg, "eval_max_tokens_per_micro_batch": 2048}, 2, 0)
    for a, b in zip(plain[:2], packed[:2]):
        assert a.keys() == b.keys()
        for c in a:
            assert sorted(i for m in a[c] for i in m) == sorted(i for m in b[c] for i in m)
            assert len(b[c]) < len(a[c])
    assert plain[2] == packed[2]


def test_a_run_with_an_evaluation_budget(toy_cfg, cli, capsys):
    from tools.vram_check import main
    path, tmp = toy_cfg
    cli("train", path, "run_name=e", "training.max_steps=2", "training.eval_max_tokens_per_micro_batch=2048")
    assert (tmp / "runs/e/final").exists()
    assert main([path, "--eval", "--budgets", "1024"]) == 0
    assert "evaluation" in capsys.readouterr().out
