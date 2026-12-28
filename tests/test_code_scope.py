"""``objective.loss_scope = "code&response"``: targets are the response and the module code inside the prompt.

What must hold: the code is located in the prompt as ``row_code`` reads it (DeepRTL by position, other rows
from the first module declaration to the last ``endmodule``); its token range covers exactly the code - not
the instruction, the template or BOS - for fast tokenizers and for slow byte-level BPE ones (Dream's); the
token ids are the same as without code spans; the collator marks response OR code; a dataset tokenized
without code spans is refused; the other scopes and their cache keys are unchanged; training runs end to end.
"""
from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoTokenizer, GPT2Tokenizer

from config import load_config
from mlops.data.batching import Collator
from mlops.data.codekeys import prompt_code_span
from mlops.data.pipeline import _tokenized_cache, make_tokenize_fn

from conftest import DIFFUSION

CODE = "module counter (input clk, output reg q);\n    always @(posedge clk) q <= ~q; // toggle\nendmodule"
C2T = "Generate a simple yet accurate functional description for the given Verilog code.\n\n" + CODE
T2C = ("Based on the functional description and defined module head, complete the Verilog code.\n\n"
       "A toggle flip-flop.\nVerilog code:\nmodule counter (input clk, output reg q);")


def test_code_is_located_in_the_prompt():
    a, b = prompt_code_span(C2T, "It toggles.", "functional", "code2text")
    assert C2T[a:b] == CODE
    a, b = prompt_code_span(T2C, "  always ... endmodule", "specs", "text2code")
    assert T2C[a:b] == "module counter (input clk, output reg q);"
    other = "Explain this // module fake(x)\n" + CODE + "\nThanks."
    a, b = prompt_code_span(other, "", "other", "")
    assert other[a:b] == CODE                                  # not the commented "module", not "Thanks."
    assert prompt_code_span("Describe a counter.", "", "other", "") is None
    assert prompt_code_span(C2T, "", "line_level", "code2text") is None


def slow_byte_bpe(tmp_path, fast):
    """A slow byte-level BPE tokenizer (like Dream's DreamTokenizer) with the fast toy tokenizer's vocabulary."""
    model = json.loads(fast.backend_tokenizer.to_str())["model"]
    (tmp_path / "vocab.json").write_text(json.dumps(model["vocab"]))
    merges = [" ".join(m) if isinstance(m, list) else m for m in model["merges"]]
    (tmp_path / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
    slow = GPT2Tokenizer(str(tmp_path / "vocab.json"), str(tmp_path / "merges.txt"))
    slow.add_special_tokens({"bos_token": fast.bos_token, "eos_token": fast.eos_token})
    return slow


@pytest.mark.parametrize("kind", ["fast", "slow"])
def test_code_token_range_covers_exactly_the_code(tmp_path, kind):
    fast = AutoTokenizer.from_pretrained(DIFFUSION)
    tok = fast if kind == "fast" else slow_byte_bpe(tmp_path, fast)
    batch = {"prompt": [C2T, T2C, "Describe a counter."], "response": ["It toggles.", "  always ... endmodule", "x"],
             "category": ["functional", "specs", "other"], "direction": ["code2text", "text2code", ""]}
    with_spans = make_tokenize_fn(tok, "alpaca", code_spans=True)(batch)
    without = make_tokenize_fn(tok, "alpaca")(batch)
    assert with_spans["input_ids"] == without["input_ids"]                  # same tokens either way
    s, e = with_spans["code_start"][0], with_spans["code_end"][0]
    assert 0 < s < e <= with_spans["prompt_len"][0]                         # inside the prompt, never BOS
    text = tok.decode(with_spans["input_ids"][0][s:e])
    assert text.strip() == CODE
    s, e = with_spans["code_start"][1], with_spans["code_end"][1]
    assert tok.decode(with_spans["input_ids"][1][s:e]).strip() == "module counter (input clk, output reg q);"
    assert (with_spans["code_start"][2], with_spans["code_end"][2]) == (0, 0)   # no code in the prompt


def test_collator_marks_response_or_code():
    rows = [{"input_ids": list(range(10, 22)), "prompt_len": 8, "code_start": 3, "code_end": 6}]
    m = Collator(AutoTokenizer.from_pretrained(DIFFUSION), "code&response", "attention_mask")(rows)["maskable"][0]
    assert m[:12].tolist() == [False] * 3 + [True] * 3 + [False] * 2 + [True] * 4
    with pytest.raises(ValueError, match="code spans"):
        Collator(AutoTokenizer.from_pretrained(DIFFUSION), "code&response", "attention_mask")(
            [{"input_ids": [10, 11, 12], "prompt_len": 1}])


def test_other_scopes_keep_their_cache_keys(toy_cfg):
    path, _ = toy_cfg
    tok = AutoTokenizer.from_pretrained(DIFFUSION)
    keys = {s: _tokenized_cache(load_config(path, [f'objective.loss_scope="{s}"']), tok, "alpaca")
            for s in ("full", "response", "code&response")}
    assert keys["full"] == keys["response"] != keys["code&response"]       # scope never entered the key before


def test_training_with_code_and_response(toy_cfg, cli):
    path, tmp = toy_cfg
    cli("train", path, 'objective.loss_scope="code&response"', "training.max_steps=2")
    from datasets import load_from_disk
    caches = [p for p in (tmp / "cache").glob("tok_*") if (p / "train").exists()]
    ds = load_from_disk(str(caches[0] / "train"))
    spans = [e - s for s, e in zip(ds["code_start"], ds["code_end"])]
    assert any(n > 0 for n in spans)
    assert all(e <= p for e, p in zip(ds["code_end"], ds["prompt_len"]))
    assert torch.tensor(spans).ge(0).all()
