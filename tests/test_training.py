"""Training: exact resume, refusing to resume with other settings, the loss's target tokens, the baseline run.

What must hold: an interrupted run resumed later ends with exactly the same weights and logged losses
as an uninterrupted one; resuming with settings that change what is learned stops; the loss covers
exactly the documented tokens; ``--model llama`` trains the partner model on the same data.
"""
from __future__ import annotations

import csv
import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mlops.data.batching import Collator

from conftest import CAUSAL, DIFFUSION


def losses(run):
    with open(run / "metrics/train.csv") as f:
        return [(r["step"], r.get("loss")) for r in csv.DictReader(f)]


def test_resume_is_exact(toy_cfg, cli):
    """Interrupt after step 2 (delete what came later), rerun the same command: same weights, same losses."""
    import shutil
    path, tmp = toy_cfg
    cli("train", path, "run_name=straight")
    shutil.copytree(tmp / "runs/straight", tmp / "runs/resumed")
    for later in ("checkpoints/step_000004", "final", "best"):
        shutil.rmtree(tmp / "runs/resumed" / later)
    cli("train", path, "run_name=resumed")                                   # continues from step 2 to 4
    a = load_file(str(tmp / "runs/straight/final/adapter_model.safetensors"))
    b = load_file(str(tmp / "runs/resumed/final/adapter_model.safetensors"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert losses(tmp / "runs/straight") == losses(tmp / "runs/resumed")


def test_resume_with_other_settings_stops(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("train", path, "run_name=r", "training.max_steps=2")
    for change in ("training.lr=1e-3", "training.micro_batch_size=1", "data.max_length=400", "seed=1",
                   "finetune.lora.r=8", 'objective.loss_scope="response"', 'prompt_style="plain"'):
        with pytest.raises(SystemExit, match="other settings"):
            cli("train", path, "run_name=r", change)
    cli("train", path, "run_name=r", "training.eval_every=4", "training.log_every=2")   # cadence may change
    assert (tmp / "runs/r/final").exists()


def test_llama_baseline_run(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("train", path, "--model", "llama", "training.max_steps=2")
    run = tmp / "runs" / "toy-llama3"
    saved = json.loads((run / "config.json").read_text())
    assert saved["model"]["name"] == CAUSAL and saved["model"]["family"] == "autoregressive"
    assert (run / "final/adapter_model.safetensors").exists()
    assert not (run / "token_matching.json").exists()                       # only LLaDA matches the baseline


def test_loss_target_tokens():
    tok = AutoTokenizer.from_pretrained(DIFFUSION)
    bos = tok.bos_token_id
    rows = [{"input_ids": [bos, 10, 11, 12, 13], "prompt_len": 3}, {"input_ids": [bos, 20, 21], "prompt_len": 2}]
    full = Collator(tok, "full", "attention_mask", multiple_of=1)(rows)
    assert full["maskable"].tolist() == [[False, True, True, True, True], [False, True, True, False, False]]
    assert full["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    resp = Collator(tok, "response", "attention_mask", multiple_of=1)(rows)
    assert resp["maskable"].tolist() == [[False, False, False, True, True], [False, False, True, False, False]]
    eos = Collator(tok, "response", "eos", multiple_of=1)(rows)            # LLaDA SFT: EOS padding is a target
    assert eos["attention_mask"] is None and eos["input_ids"][1, 3:].tolist() == [tok.eos_token_id] * 2
    assert eos["maskable"][1].tolist() == [False, False, True, True, True]
    assert Collator(tok, "full", "attention_mask", multiple_of=8)(rows)["input_ids"].shape[1] == 8
