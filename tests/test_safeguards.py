"""Safeguards against silently wrong results (what goes into the publication must be what was asked for).

Each test feeds an input that used to "work" while producing something other than intended and checks
that it now stops with a clear message, or that the provenance needed to notice it is recorded.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from config import load_config
from mlops.data.pipeline import _source_spec, _text_cache, build_text_splits, check_source_rows
from mlops.loading.model import check_attention_mask

from conftest import DIFFUSION, FIX


# --------------------------------------------------------------------------- the model must honour the mask

class _Bidirectional(torch.nn.Module):
    """A tiny bidirectional "LM": each position sees the mean of the embeddings it may attend to."""

    def __init__(self, honour_mask: bool):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.out, self.honour = torch.nn.Embedding(800, 8), torch.nn.Linear(8, 800), honour_mask

    def forward(self, input_ids, attention_mask=None):
        e = self.emb(input_ids)
        w = attention_mask.float() if (self.honour and attention_mask is not None) else torch.ones(input_ids.shape)
        ctx = (e * w[..., None]).sum(1, keepdim=True) / w.sum(1, keepdim=True)[..., None]
        return (self.out(e + ctx),)


def test_model_ignoring_the_attention_mask_stops():
    tok = AutoTokenizer.from_pretrained(DIFFUSION)
    check_attention_mask(_Bidirectional(True), tok, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="attends to padded positions"):
        check_attention_mask(_Bidirectional(False), tok, torch.device("cpu"))


# --------------------------------------------------------------------------- data

def test_source_with_a_missing_column_stops(toy_cfg):
    src = {"path": str(FIX / "data.jsonl"), "prompt": "{instruction}\n\n{inputs}", "response": "{output}"}
    with pytest.raises(SystemExit, match=r"use column\(s\) \['inputs'\]"):
        build_text_splits(load_config(toy_cfg[0], ["data.sources=" + json.dumps([src])]))


def test_broken_or_empty_sources_stop():
    check_source_rows("ok", 1000, {"ok": 995, "null": 0, "where": 0, "malformed": 5})          # <= 1 %: reported only
    with pytest.raises(SystemExit, match="more than 1 %"):
        check_source_rows("bad", 1000, {"ok": 900, "null": 0, "where": 0, "malformed": 100})
    with pytest.raises(SystemExit, match="'None'"):
        check_source_rows("nulls", 1000, {"ok": 900, "null": 100, "where": 0, "malformed": 0})
    with pytest.raises(SystemExit, match="no usable rows"):
        check_source_rows("empty", 10, {"ok": 0, "null": 0, "where": 10, "malformed": 0})


def test_text_cache_follows_the_source_templates(toy_cfg, monkeypatch):
    """Editing a dataset's template (registry entry) must not reuse splits cached with the old one."""
    from mlops.data import registry
    monkeypatch.setitem(registry.DATASET_REGISTRY, "toy", {"path": str(FIX / "data.jsonl"),
                                                           "prompt": "{instruction}\n\n{input}", "response": "{output}"})
    cfg = load_config(toy_cfg[0], ['data.sources=["toy"]'])
    before = _text_cache(cfg)
    monkeypatch.setitem(registry.DATASET_REGISTRY, "toy", {**_source_spec("toy"), "prompt": "{input}"})
    assert _text_cache(cfg) != before


def test_run_records_which_rows_were_trained_on(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("train", path, "training.max_steps=2")
    cli("train", path, "--model", "llama", "training.max_steps=2")
    a = json.loads((tmp / "runs/toy/data.json").read_text())
    b = json.loads((tmp / "runs/toy-llama3/data.json").read_text())
    assert a["train"]["rows"] > 0 and a["text_cache"] == b["text_cache"]
    assert a["train"]["kept_rows_hash"] == b["train"]["kept_rows_hash"]      # the same rows for both families


# --------------------------------------------------------------------------- embedding outputs

def test_config_level_pretrained_gets_the_pretrained_folder(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("embed", path, 'embedding.checkpoint="none"', "--only", "counter")
    assert (tmp / "emb/diffusion-pretrained/toy/design_embeddings.npz").exists()
    assert not (tmp / "emb/toy").exists()


def test_vectors_record_their_provenance(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("embed", path, "--pretrained", "--only", "counter,blink_sv")
    meta = json.loads((tmp / "emb/diffusion-pretrained/toy/meta.json").read_text())
    w = meta["weights"]
    assert w["checkpoint"] is None and w["weights_stamp"] is None and w["weights"] == "pre-trained" and w["run"] is None
    assert meta["prompt_style_resolved"] == "alpaca" and meta["designs_source"]["folder"].endswith("designs")
    assert list(np.load(tmp / "emb/diffusion-pretrained/toy/design_embeddings.npz")["names"]) == ["blink_sv", "counter"]


def test_typos_in_design_and_variant_names_stop(toy_cfg, cli):
    path, _ = toy_cfg
    with pytest.raises(SystemExit, match="no design folder"):
        cli("embed", path, "--pretrained", "--only", "counter,countr")
    with pytest.raises(SystemExit, match="no variant 99"):
        cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01,99", "--only", "counter")


def test_input_longer_than_the_model_context_stops(toy_cfg, cli):
    path, _ = toy_cfg
    with pytest.raises(SystemExit, match="model context"):
        cli("embed", path, "--pretrained", "rtl.chunk_tokens=2040", "--only", "counter")


def test_old_results_for_other_designs_are_not_reused(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01")
    res = tmp / "emb/experiments/inhouse/diffusion-pretrained/no_reasoning/01_answer_ppa"
    meta = json.loads((res / "meta.json").read_text())
    del meta["fingerprint"]                                       # as written before fingerprints existed
    (res / "meta.json").write_text(json.dumps(meta))
    cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01")       # same designs: reused
    shutil.copytree(FIX / "designs/counter", tmp / "designs/counter")                 # another design set
    with pytest.raises(SystemExit, match="other designs"):
        cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01", "--data-dir", str(tmp / "designs"),
            "--out", str(res.parent))


def test_failed_variants_make_the_command_fail(toy_cfg, cli):
    path, tmp = toy_cfg
    # a prompt answer override applies to every job; the raw-code job (no prompt) must stop, not ignore it
    with pytest.raises(SystemExit, match="FAILED"):
        cli("experiments", "no_reasoning", path, "--pretrained", "--variants", "01,17", "--only", "counter",
            'embedding.prompt.answer="Area:"')
    root = tmp / "emb/experiments/inhouse/diffusion-pretrained/no_reasoning"
    assert (root / "all_designs.npz").exists()                    # the variants that worked are still written
    assert "01_answer_ppa__yosys_ok" in np.load(root / "all_designs.npz").files
    res = {r["name"]: r["status"] for r in json.loads((root / "experiment.json").read_text())["results"]}
    assert res["01_answer_ppa"] == "done" and "uses no prompt" in res["17_raw_code_mean"]


# --------------------------------------------------------------------------- options (old behaviour by default)

def test_split_by_module_keeps_each_module_on_one_side(toy_cfg):
    from mlops.data.pipeline import module_key
    code = (FIX / "designs/counter/rtl/counter.v").read_text()
    head, body = code.split(";", 1)
    a = module_key("Describe this code.\n\n" + code, "An up counter.")
    b = module_key(f"Description: An up counter. Verilog code: {head};", body)      # the other DeepRTL task
    assert a == b and a != module_key("Describe.\n\n" + (FIX / "designs/fifo/rtl/fifo.v").read_text(), "A FIFO.")
    rows = [{"instruction": "Describe this code.", "input": code, "output": "An up counter."},
            {"instruction": "Complete the code.", "input": f"Description: An up counter. Verilog code: {head};",
             "output": body}]
    data = toy_cfg[1] / "pairs.jsonl"
    extra = [json.loads(l) for l in (FIX / "data.jsonl").read_text().splitlines()]
    data.write_text("\n".join(json.dumps(r) for r in extra + rows * 1) + "\n")
    src = [{"path": str(data), "prompt": "{instruction}\n\n{input}", "response": "{output}"}]
    for val_fraction in (0.15, 0.5, 0.9):
        train, val = build_text_splits(load_config(toy_cfg[0], ["data.sources=" + json.dumps(src), 'data.split_by="module"',
                                                                f"data.val_fraction={val_fraction}"]))
        tk = {module_key(p, r) for p, r in zip(train["prompt"], train["response"])}
        vk = {module_key(p, r) for p, r in zip(val["prompt"], val["response"])}
        assert tk.isdisjoint(vk) and len(val) >= int((len(train) + len(val)) * val_fraction)
    row = build_text_splits(load_config(toy_cfg[0], ["data.sources=" + json.dumps(src)]))
    assert len(row[1]) == max(1, int((len(row[0]) + len(row[1])) * 0.15))           # default: the row split


def test_shared_length_filter(toy_cfg, cli, monkeypatch, tmp_path):
    """data.length_filter_models: a row is kept only if it fits max_length for every listed tokenizer."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from mlops.loading.registry import MODEL_REGISTRY
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.train_from_iterator(["module"], trainers.BpeTrainer(vocab_size=270, special_tokens=["<s>", "</s>", "<pad>"],
                                                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>").save_pretrained(tmp_path / "bytes")
    monkeypatch.setitem(MODEL_REGISTRY, "byte-tok", {"hf_id": str(tmp_path / "bytes"), "family": "autoregressive",
                                                     "instruct": False})
    path, tmp = toy_cfg
    cli("train", path, "run_name=own", "training.max_steps=1", "data.max_length=700")
    shared = ["data.max_length=700", 'data.length_filter_models=["byte-tok"]', "training.max_steps=1"]
    cli("train", path, "run_name=shared", *shared)
    cli("train", path, "--model", "llama", "run_name=shared", *shared)
    own, a, b = (json.loads((tmp / f"runs/{r}/data.json").read_text()) for r in ("own", "shared", "shared-llama3"))
    assert a["train"]["rows"] < own["train"]["rows"]                                  # byte-level is longer
    assert a["train"]["kept_rows_hash"] == b["train"]["kept_rows_hash"] and a["length_filter_models"] == ["byte-tok"]


def test_unmerged_lora_option(trained_run):
    from embedding import Embedder
    path, run = trained_run
    code = [(FIX / "designs/fifo/rtl/fifo.v").read_text()]
    merged = Embedder(load_config(path), checkpoint=str(run / "best"))
    plain = Embedder(load_config(path, ["model.merge_lora=false"]), checkpoint=str(run / "best"))
    assert type(merged.model).__name__ == "LlamaForCausalLM" and type(plain.model).__name__ == "PeftModel"
    np.testing.assert_allclose(merged.embed_texts(code), plain.embed_texts(code), atol=1e-5)    # float32 toy: equal
