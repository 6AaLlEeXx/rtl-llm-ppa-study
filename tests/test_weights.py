"""Which weights are used: fine-tuned adapters really apply, reload exactly, and never land on the wrong model.

What must hold: a trained adapter changes the vectors and reloads to exactly the same vectors;
LoRA, DoRA and full fine-tunes all restore; an adapter of another base model, a run without weights,
an inference-only model asked to train and a non-mask [MASK] id all stop with an error.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from config import load_config
from embedding import Embedder
from embedding.pipelines.designs import pretrained_run_name, resolve_checkpoint, weights_stamp
from mlops.loading import load_model
from mlops.loading.model import resolve_mask_id

from conftest import CAUSAL, DIFFUSION, FIX

CODE = (FIX / "designs/fifo/rtl/fifo.v").read_text()


def vector(cfg_path, ckpt, overrides=()):
    emb = Embedder(load_config(cfg_path, list(overrides)), checkpoint=ckpt)
    return emb.embed_texts([CODE])[0]


def test_training_run_folder(trained_run):
    path, run = trained_run
    for f in ("config.json", "final/adapter_config.json", "final/adapter_model.safetensors", "final/method.json",
              "best/adapter_config.json", "metrics/train.csv", "metrics/eval.csv", "token_matching.json"):
        assert (run / f).exists(), f
    assert json.loads((run / "final/method.json").read_text()) == {"method": "lora"}
    assert json.loads((run / "config.json").read_text())["model"]["name"] == DIFFUSION


def test_adapter_changes_and_reloads_exactly(trained_run):
    path, run = trained_run
    base = vector(path, None)
    tuned = vector(path, str(run / "final"))
    assert not np.allclose(base, tuned, atol=1e-4), "the fine-tuned adapter was not applied"
    assert np.array_equal(tuned, vector(path, str(run / "final")))
    lm = load_model(load_config(path), checkpoint_dir=str(run / "final"))
    assert type(lm.model).__name__ == "LlamaForCausalLM"            # LoRA merged for inference
    assert not any(p.requires_grad for p in lm.model.parameters())


def test_checkpoint_resolution(trained_run, toy_coder):
    path, run = trained_run
    cfg = load_config(path)
    assert resolve_checkpoint(cfg, None) == str(run / "final")             # "auto": final/ first, as the experiments
    assert resolve_checkpoint(cfg, "none") is None and resolve_checkpoint(cfg, "base") is None
    assert resolve_checkpoint(cfg, "/some/folder") == "/some/folder"
    with pytest.raises(SystemExit, match="no trained weights"):
        resolve_checkpoint(load_config(path, ["run_name=never_trained"]), None)
    coder = load_config(path, [f"model.name={toy_coder}", "model.family=auto"])
    assert resolve_checkpoint(coder, str(run / "final")) is None            # inference-only: own weights
    assert pretrained_run_name(load_config(path)) == "diffusion-pretrained"
    assert pretrained_run_name(coder) == "coder"


def test_adapter_of_another_base_model_stops(trained_run):
    path, run = trained_run
    other = [f"model.name={CAUSAL}", "model.family=diffusion"]
    with pytest.raises(ValueError, match="was trained on"):
        load_model(load_config(path, other), checkpoint_dir=str(run / "final"))
    load_model(load_config(path, other + ["model.check_checkpoint_base=false"]), checkpoint_dir=str(run / "final"))


def test_local_copy_of_the_base_is_accepted(trained_run, tmp_path):
    """model.path pointing to a local copy of the same model: the adapter is accepted."""
    import shutil
    path, run = trained_run
    copy = tmp_path / "diffusion"
    shutil.copytree(DIFFUSION, copy)
    load_model(load_config(path, [f"model.path={copy}"]), checkpoint_dir=str(run / "final"))


def test_weights_stamp_tracks_content(trained_run, tmp_path):
    import shutil
    path, run = trained_run
    a = tmp_path / "a"
    shutil.copytree(run / "final", a)
    s = weights_stamp(a)
    assert s == weights_stamp(a) and weights_stamp(None) is None
    t = load_file(str(a / "adapter_model.safetensors"))
    from safetensors.torch import save_file
    save_file({k: v + 1 for k, v in t.items()}, str(a / "adapter_model.safetensors"))
    assert weights_stamp(a) != s


@pytest.mark.parametrize("method", ["dora", "full"])
def test_dora_and_full_checkpoints_restore(toy_cfg, cli, method):
    path, tmp = toy_cfg
    extra = ["finetune.full.trainable_last_n_layers=1"] if method == "full" else []
    cli("train", path, f"finetune.method={method}", "training.max_steps=2", f"run_name={method}", *extra)
    final = tmp / "runs" / method / "final"
    assert json.loads((final / "method.json").read_text()) == {"method": method}
    if method == "full":
        saved = load_file(str(final / "trainable.safetensors"))
        lm = load_model(load_config(path, extra), checkpoint_dir=str(final))
        params = dict(lm.model.named_parameters())
        assert saved and all(torch.equal(params[k], v) for k, v in saved.items())
    last = ["embedding.layers=[1.0]"]          # the full fine-tune trains only the last block
    tuned = vector(path, str(final), last)
    assert not np.allclose(tuned, vector(path, None, last), atol=1e-4)


def test_inference_only_models_are_never_trained(toy_cfg, toy_coder, cli):
    path, _ = toy_cfg
    with pytest.raises(SystemExit, match="inference-only"):
        cli("train", path, f"model.name={toy_coder}", "model.family=auto")
    with pytest.raises(ValueError, match="inference-only"):
        load_model(load_config(path, [f"model.name={toy_coder}", "model.family=auto"]), training=True)


def test_mask_id():
    tok = AutoTokenizer.from_pretrained(DIFFUSION)
    mask = tok.convert_tokens_to_ids("<|mdm_mask|>")
    assert resolve_mask_id("auto", {"family": "diffusion"}, tok) == mask
    assert resolve_mask_id("auto", {"family": "diffusion", "mask_token_id": mask}, tok) == mask
    assert resolve_mask_id("auto", {"family": "autoregressive"}, tok) is None
    assert resolve_mask_id(5, {"family": "diffusion"}, tok) == 5                         # explicit: trusted
    with pytest.raises(ValueError, match="not a mask token"):
        resolve_mask_id("auto", {"family": "diffusion", "mask_token_id": 5}, tok)
    class NoMask:                                   # a tokenizer without any mask token
        mask_token_id, unk_token_id = None, 0

        def convert_tokens_to_ids(self, token):
            return 0
    with pytest.raises(ValueError, match="Cannot determine"):
        resolve_mask_id("auto", {"family": "diffusion"}, NoMask())


def test_final_first_then_best_never_a_step_checkpoint(trained_run, tmp_path):
    """Automatic weights: final/, else best/, else stop; a step_* folder only when given explicitly."""
    import shutil
    from mlops.loading.weights import pick_checkpoint, trained_run as find_run
    path, run = trained_run
    copy = tmp_path / "runs" / "copy"
    shutil.copytree(run, copy)
    assert pick_checkpoint(copy) == copy / "final"
    shutil.rmtree(copy / "final")
    assert pick_checkpoint(copy) == copy / "best"
    shutil.rmtree(copy / "best")
    assert pick_checkpoint(copy) is None and list((copy / "checkpoints").glob("step_*"))
    cfg_overrides = [f"output_dir={tmp_path / 'runs'}", "run_name=copy"]
    with pytest.raises(SystemExit, match="mid-training checkpoint explicitly"):
        find_run("diffusion", path, cfg_overrides)
    with pytest.raises(SystemExit, match="no trained weights"):
        resolve_checkpoint(load_config(path, cfg_overrides), None)


def test_weights_summary(trained_run, toy_coder):
    from mlops.loading.weights import weights_summary
    path, run = trained_run
    cfg = load_config(path)
    eval_rows = (run / "metrics/eval.csv").read_text().splitlines()
    final = weights_summary(cfg, run / "final")
    assert final["weights"] == "final" and final["weights_stamp"] == weights_stamp(run / "final")
    assert final["run"]["name"] == "toy" and final["run"]["step"] == 4 and final["run"]["epoch"] is not None
    assert final["run"]["val"]["nll_bound"] == float(eval_rows[-1].split(",")[1])
    assert final["run"]["val"]["final_eval"] is not None
    assert final["run"]["grad_accum"] >= 2 and final["run"]["token_factor"] > 1
    assert set(final["run"]["kept_rows_hash"]) == {"train", "val"} and set(final["code"]) == {"git_commit", "git_dirty"}
    best = weights_summary(cfg, run / "best")
    assert best["weights"] == "best" and best["run"]["step"] in (2, 4) and "final_eval" not in best["run"]["val"]
    step = weights_summary(cfg, run / "checkpoints" / "step_000004")
    assert step["weights"] == "step_000004" and step["run"]["step"] == 4
    assert step["run"]["val"] == {"nll_bound": final["run"]["val"]["nll_bound"]}
    pre = weights_summary(cfg, None)
    assert pre["weights"] == "pre-trained" and pre["run"] is None and pre["checkpoint"] is None
    coder = weights_summary(load_config(path, [f"model.name={toy_coder}", "model.family=auto"]), None)
    assert coder["weights"] == "inference-only"
