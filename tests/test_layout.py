"""Step 1 of an embedding: the model input. Checked on the tokenizer alone (no model).

What must hold: the code inside the input is exactly the chunk's code; the answer positions are
where the method says; raw code is BOS + code only; the DeepRTL format is the fine-tuning format
(instruction, blank line, unfenced code) with the module name in its opening; the prompt text is
exactly the documented one (golden file); ``overhead_tokens`` bounds what is added.
"""
from __future__ import annotations

import json

import pytest
import torch
from transformers import AutoTokenizer

from config import load_config
from mlops.data.prompts import resolve_style
from embedding.core.input.layout import Layout, module_name
from embedding.core.input.roles import CODE, FIELD_BASE, PROMPT, SLOT
from embedding.core.stats import EmbedStats
from mlops.loading import family_package

from conftest import CAUSAL, DIFFUSION, FIX, GOLDEN

CODE_TEXT = (FIX / "designs/counter/rtl/counter.v").read_text()


def make(cfg_path, overrides=(), causal=False):
    cfg = load_config(cfg_path, list(overrides) + ([f"model.name={CAUSAL}", "model.family=autoregressive"] if causal else []))
    tok = AutoTokenizer.from_pretrained(CAUSAL if causal else DIFFUSION)
    readout = family_package("autoregressive" if causal else "diffusion").readout
    style = resolve_style(cfg["prompt_style"], False, tok)
    mask = None if causal else tok.convert_tokens_to_ids("<|mdm_mask|>")
    stats = EmbedStats()
    lay = Layout(cfg, tok, style, readout, mask, torch.device("cpu"), stats)
    code = lay.ids(CODE_TEXT)
    ids, roles = lay.build(code)
    return lay, code, ids, roles, stats


def runs(ids, roles, tok):
    """``[(role, text), ...]`` of consecutive tokens with the same role."""
    out = []
    for i, r in zip(ids, roles):
        if out and out[-1][0] == r:
            out[-1][1].append(i)
        else:
            out.append((r, [i]))
    return [(r, tok.decode(t)) for r, t in out]


def test_code_is_exactly_the_chunk(toy_cfg):
    lay, code, ids, roles, _ = make(toy_cfg[0])
    assert [i for i, r in zip(ids, roles) if r == CODE] == code
    assert len(ids) == len(roles)


def test_diffusion_answer_slots_close_the_input(toy_cfg):
    lay, code, ids, roles, _ = make(toy_cfg[0])
    k = lay.k
    assert k == 8 and ids[-k:] == [lay.mask_id] * k and roles[-k:] == [SLOT] * k
    assert roles.count(SLOT) == k and lay.mask_id not in ids[:-k]


def test_causal_answer_is_the_last_token(toy_cfg):
    lay, code, ids, roles, _ = make(toy_cfg[0], causal=True)
    assert roles[-1] == SLOT and roles.count(SLOT) == 1
    assert lay.k == 0 and lay.ids(lay.tok.decode(ids[-1:])) == ids[-1:]      # an ordinary prompt token


def test_property_fields(toy_cfg):
    lay, code, ids, roles, _ = make(toy_cfg[0], ["embedding.answer_fields.enabled=true"])
    names = ["Function", "Area", "Power", "Timing", "Congestion"]
    for f, name in enumerate(names):
        pos = [i for i, r in enumerate(roles) if r == FIELD_BASE + f]
        assert len(pos) == lay.k and all(ids[p] == lay.mask_id for p in pos)
        label = lay.tok.decode(ids[pos[0] - len(lay.fields[f]):pos[0]])
        assert label == f"\n{name}:"
    assert SLOT not in roles


@pytest.mark.parametrize("causal", [False, True])
def test_raw_code_is_bos_and_code(toy_cfg, causal):
    lay, code, ids, roles, _ = make(toy_cfg[0], ["embedding.raw_code=true", 'embedding.pooling=["code_mean"]'], causal)
    bos = [lay.tok.bos_token_id] if lay.tok.bos_token_id is not None else []
    assert ids == bos + code and roles == [PROMPT] * len(bos) + [CODE] * len(code)
    assert lay.k == 0 and SLOT not in roles and lay.overhead_tokens() == len(bos)


def test_deeprtl_is_the_training_format(toy_cfg):
    from mlops.data.prompts import DEEPRTL_INSTRUCTION
    lay, code, ids, roles, stats = make(toy_cfg[0], ['embedding.prompt.preset="deeprtl"'])
    text = lay.tok.decode(ids[:len(ids) - lay.k])
    assert DEEPRTL_INSTRUCTION + "\n\n" + lay.tok.decode(code) in text and "```" not in text
    assert ids[-lay.k:] == [lay.mask_id] * lay.k and lay.opening is None and stats.openings_without_module == 0


@pytest.mark.parametrize("causal", [False, True])
def test_deeprtl_boiler_opening_has_the_module_name(toy_cfg, causal):
    lay, code, ids, roles, stats = make(toy_cfg[0], ['embedding.prompt.preset="deeprtl_boiler"'], causal)
    name = module_name(CODE_TEXT)
    assert name == "counter"
    end = len(ids) - lay.k
    assert lay.tok.decode(ids[:end]).endswith(f"The module `{name}` implements")
    assert stats.openings_without_module == 0
    # a chunk without a module header gets the opening without the name, and is counted
    ids2, _ = lay.build(lay.ids("assign y = a & b;\n"))
    assert lay.tok.decode(ids2[:len(ids2) - lay.k]).endswith("The module implements")
    assert stats.openings_without_module == 1 and stats.chunks == 2


def test_module_name_ignores_comments():
    assert module_name("// module fake_one\n/* module fake_two */\nmodule real_one #(parameter W = 8) (") == "real_one"
    assert module_name("assign a = b;") is None


@pytest.mark.parametrize("overrides", [[], ["embedding.answer_fields.enabled=true"], ['embedding.prompt.preset="deeprtl"'],
                                       ['embedding.prompt.preset="deeprtl_boiler"'],
                                       ["embedding.raw_code=true", 'embedding.pooling=["code_mean"]']])
def test_overhead_bounds_what_is_added(toy_cfg, overrides):
    lay, code, ids, roles, _ = make(toy_cfg[0], overrides)
    assert len(ids) - len(code) <= lay.overhead_tokens()


def test_pad_left_and_right(toy_cfg):
    lay, *_ = make(toy_cfg[0])
    items = [([5, 6, 7], [PROMPT, CODE, SLOT]), ([8], [SLOT])]
    ids, roles = lay.pad(items)
    assert ids.tolist() == [[5, 6, 7], [8, lay.tok.pad_token_id, lay.tok.pad_token_id]]
    assert roles[1].tolist() == [SLOT, -1, -1]
    ids, roles = lay.pad(items, left=True)
    assert ids[1].tolist() == [lay.tok.pad_token_id, lay.tok.pad_token_id, 8]


PROMPT_CASES = {
    "ppa_alpaca": ([], False), "ppa_chat": (["prompt_style=\"chat\""], False), "plain": (["prompt_style=\"plain\""], False),
    "function": (["embedding.prompt.preset=\"function\""], False), "one_word": (["embedding.prompt.preset=\"one_word\""], False),
    "code_only": (["embedding.prompt.preset=\"code_only\""], False),
    "fields": (["embedding.answer_fields.enabled=true"], False), "causal_ppa": ([], True),
    "deeprtl": (['embedding.prompt.preset="deeprtl"'], False),
    "poem": (['embedding.prompt.preset="poem"'], False),
    "deeprtl_boiler": (['embedding.prompt.preset="deeprtl_boiler"'], False),
    "raw_code": (["embedding.raw_code=true", 'embedding.pooling=["code_mean"]'], False),
    "causal_deeprtl_boiler": (['embedding.prompt.preset="deeprtl_boiler"'], True),
}


def test_prompt_text_golden(toy_cfg, update_golden):
    """The exact text around the code, per prompt preset / style (tests/golden/prompts.json)."""
    got = {}
    for name, (ov, causal) in PROMPT_CASES.items():
        lay, code, ids, roles, _ = make(toy_cfg[0], ov, causal)
        got[name] = [[r, t] for r, t in runs(ids, roles, lay.tok) if r != CODE]
    path = GOLDEN / "prompts.json"
    if update_golden:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(got, indent=1))
    assert got == json.loads(path.read_text())
