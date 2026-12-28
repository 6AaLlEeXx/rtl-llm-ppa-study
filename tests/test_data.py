"""Training data: filters, deduplication and the train / validation split.

What must hold: no row (up to comments and whitespace) is in both train and validation; duplicates,
testbenches and (down-sampled) standard cells are removed as documented; the split depends only on
the data and the seed, so both model families see the same rows; tokenization marks the prompt.
"""
from __future__ import annotations

import json

from transformers import AutoTokenizer

from config import load_config
from mlops.data.pipeline import build_datasets, build_text_splits, is_stdcell, is_testbench, make_tokenize_fn, normalized_key

from conftest import CAUSAL, DIFFUSION, FIX

LOOSE = ["data.filters.min_chars=0"]
ROWS = [json.loads(l) for l in (FIX / "data.jsonl").read_text().splitlines()]


def keys(ds):
    return {normalized_key(p + "\x00" + r) for p, r in zip(ds["prompt"], ds["response"])}


def test_split_is_disjoint_and_deduplicated(toy_cfg):
    train, val = build_text_splits(load_config(toy_cfg[0], LOOSE))
    assert keys(train).isdisjoint(keys(val))
    assert len(keys(train)) == len(train) and len(keys(val)) == len(val)
    assert len(train) + len(val) == 60                     # 60 distinct rows; 6 exact copies removed


def test_testbenches_and_stdcells_filtered(toy_cfg):
    train, val = build_text_splits(load_config(toy_cfg[0], LOOSE + ["data.filters.stdcell_keep_prob=0.0"]))
    texts = list(train["prompt"]) + list(val["prompt"])
    assert not any(is_testbench(t) for t in texts) and not any(is_stdcell(t) for t in texts)
    kept = build_text_splits(load_config(toy_cfg[0], LOOSE + ["data.filters.drop_testbenches=false",
                                                              "data.filters.stdcell_keep_prob=1.0"]))
    texts = list(kept[0]["prompt"]) + list(kept[1]["prompt"])
    assert any(is_testbench(t) for t in texts) and sum(is_stdcell(t) for t in texts) == 4


def test_split_depends_only_on_data_and_seed(toy_cfg):
    a = build_text_splits(load_config(toy_cfg[0], LOOSE))
    b = build_text_splits(load_config(toy_cfg[0], LOOSE + ["data.cache_dir=" + str(toy_cfg[1] / "cache2")]))
    assert list(a[1]["prompt"]) == list(b[1]["prompt"])       # recomputed from scratch: identical
    c = build_text_splits(load_config(toy_cfg[0], LOOSE + ["seed=7"]))
    assert keys(a[0]) | keys(a[1]) == keys(c[0]) | keys(c[1]) and list(a[1]["prompt"]) != list(c[1]["prompt"])
    small = build_text_splits(load_config(toy_cfg[0], LOOSE + ["data.subsample=20"]))
    assert len(small[0]) + len(small[1]) == 20


def test_both_families_get_the_same_rows(toy_cfg):
    cfg = load_config(toy_cfg[0])
    d_train, d_val = build_datasets(cfg, AutoTokenizer.from_pretrained(DIFFUSION), instruct=False)
    c_train, c_val = build_datasets(cfg, AutoTokenizer.from_pretrained(CAUSAL), instruct=False)
    assert len(d_train) == len(c_train) and len(d_val) == len(c_val)    # same tokenizer vocab in the toys


def test_tokenization_marks_the_prompt():
    tok = AutoTokenizer.from_pretrained(DIFFUSION)
    out = make_tokenize_fn(tok, "alpaca")({"prompt": ["Describe it.", ""], "response": ["A counter.", "module m; endmodule"]})
    ids, plen = out["input_ids"][0], out["prompt_len"][0]
    assert ids[0] == tok.bos_token_id and ids[-1] == tok.eos_token_id
    assert tok.decode(ids[plen:-1]) == "A counter."
    assert "### Instruction:\nDescribe it." in tok.decode(ids[:plen]) and tok.decode(ids[:plen]).endswith("### Response:\n")
    assert out["prompt_len"][1] == 1 and out["length"] == [len(i) for i in out["input_ids"]]   # raw code: BOS only


def test_normalized_key_ignores_comments_and_whitespace():
    assert normalized_key("module a; // x\n  wire b;\nendmodule") == normalized_key("module a;/*y*/wire b; endmodule")
    assert normalized_key("module a; wire b; endmodule") != normalized_key("module a; wire c; endmodule")
