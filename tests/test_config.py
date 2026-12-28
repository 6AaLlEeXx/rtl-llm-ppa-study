"""Configs: every preset loads, typos and wrong types stop, overrides and inheritance work as documented."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import CONFIGS_DIR, ROOT, apply_override, baseline_config, load_config
from mlops.loading.registry import MODEL_REGISTRY, resolve_model


@pytest.mark.parametrize("preset", sorted(p.name for p in CONFIGS_DIR.glob("*.json")))
def test_every_preset_loads(preset):
    cfg = load_config(preset)
    assert cfg["_config_name"] == Path(preset).stem
    assert Path(cfg["output_dir"]).is_absolute() and Path(cfg["embeddings_dir"]).is_absolute()


def test_presets_extend_and_keep_run_name():
    """embed_* presets build on llada_instruct.json and reuse its trained run."""
    base = load_config("llada_instruct.json")
    for name in ("embed_fields.json", "embed_robust.json", "embed_code_mean.json"):
        cfg = load_config(name)
        assert cfg["run_name"] == base["run_name"] and cfg["model"] == base["model"]
    assert load_config("embed_fields.json")["embedding"]["answer_fields"]["enabled"] is True


@pytest.mark.parametrize("override, message", [
    ("embedding.fields.enabled=true", "did you mean embedding.answer_fields"),
    ("traning.lr=1e-4", "did you mean training"),
    ("training.lr=5e-5x", "training.lr must be a number"),
    ("embedding.layers=0.5", "embedding.layers must be a list"),
    ("embedding.normalize=1", "must be true or false"),
    ("embedding=3", "is a section"),
    ("data.mixture=[\"deeprtl\"]", "dataset mixtures were removed"),
    ("embedding.pooling=[\"nope\"]", "choose from"),
    ("training.schedule=linear", "choose from"),
    ('embedding.mode="reason"', "reasoning before the read"),
    ("embedding.comments.enabled=true", "in-code comments"),
    ('embedding.pooling=["reason_mean"]', "choose from"),
])
def test_wrong_settings_stop(override, message):
    with pytest.raises(ValueError, match=message):
        load_config("llada_instruct.json", [override])


def test_typo_in_a_json_preset_stops(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"extends": str(CONFIGS_DIR / "llada_instruct.json"), "embeding": {"raw_code": True}}))
    with pytest.raises(ValueError, match="embeding: unknown setting - did you mean embedding"):
        load_config(str(bad))


@pytest.mark.parametrize("override", ["data.mixture=null", "training.max_steps=null", "model.mask_token_id=126336",
                                      "finetune.lora.target_modules=[\"q_proj\"]", "embedding.prompt.head=\"Hi\""])
def test_valid_overrides_pass(override):
    load_config("llada_instruct.json", [override])


def test_override_values_are_parsed_as_json():
    cfg = {}
    for a in ("a.b=5e-5", "a.c=true", "a.d=[0.5]", "a.e=null", "a.f=text", 'a.g="quoted"'):
        apply_override(cfg, a)
    assert cfg == {"a": {"b": 5e-5, "c": True, "d": [0.5], "e": None, "f": "text", "g": "quoted"}}
    with pytest.raises(ValueError):
        apply_override(cfg, "no_equals_sign")


def test_overrides_are_recorded_and_win():
    cfg = load_config("llada_instruct.json", ["training.lr=5e-5", "run_name=x"])
    assert cfg["training"]["lr"] == 5e-5 and cfg["run_name"] == "x"
    assert cfg["_overrides"] == ["training.lr=5e-5", "run_name=x"]


def test_baseline_partner():
    """--model llama keeps everything except the model and the run name."""
    cfg = load_config("llada_instruct.json")
    b = baseline_config(cfg)
    assert b["model"]["name"] == "llama-3-8b-instruct" and b["model"]["family"] == "autoregressive"
    assert b["run_name"] == cfg["run_name"] + "-llama3"
    for section in ("data", "training", "finetune", "embedding", "objective", "seed"):
        assert b[section] == cfg[section]
    assert baseline_config(load_config("llada_base.json"))["model"]["name"] == "llama-3-8b"   # the former default
    d = baseline_config(load_config("default.json"))                  # Dream-Coder-7B-Base -> Qwen2.5-Coder-7B
    assert d["model"]["name"] == "qwen2.5-coder-7b" and d["run_name"] == "dream-coder-base-lora-qwen2.5-coder-7b"
    assert baseline_config(load_config("diffucoder.json"))["model"]["name"] == "qwen2.5-coder-7b-instruct"
    assert baseline_config(load_config("dream_base.json"))["model"]["name"] == "qwen2.5-7b"   # general control
    assert baseline_config(load_config("diffucoder_base.json"))["model"]["name"] == "qwen2.5-coder-7b"
    assert baseline_config(load_config("dream_coder_base.json"))["model"]["name"] == "qwen2.5-coder-7b"
    assert baseline_config(load_config("llada_instruct.json", ["model.path=/x", "baseline.path=/y"]))["model"]["path"] == "/y"
    rtl = load_config("rtlcoder.json", ["model.path=/x"])
    assert baseline_config(rtl)["model"]["path"] == "/x"           # a causal LM is its own baseline


def test_registry():
    assert resolve_model("rtlcoder") == resolve_model("rtlcoder-deepseek")
    spec = resolve_model("rtlcoder")
    assert spec["hf_id"] == "ishorn5/RTLCoder-Deepseek-v1.1" and spec["inference_only"] and spec["prompt_style"] == "plain"
    assert resolve_model("rtlcoder-mistral")["hf_id"] == "ishorn5/RTLCoder-v1.1"
    llada = resolve_model("llada-8b-instruct")
    assert llada["family"] == "diffusion" and llada["mask_token_id"] == 126336 and not llada["inference_only"]
    assert resolve_model("GSAI-ML/LLaDA-8B-Instruct") == llada                 # full HF id -> the same entry
    assert resolve_model("/models/some-llada-copy")["family"] == "diffusion"    # guessed from the name
    assert resolve_model("/models/other")["family"] == "autoregressive"
    assert all("hf_id" in v and v["family"] in ("diffusion", "autoregressive") for v in MODEL_REGISTRY.values())


def test_allowed_values_match_the_code():
    """config.py's allowed values must list exactly what the code implements (a new pooling or preset
    needs both)."""
    from config import CHOICES
    from mlops.data.prompts import EMBED_PRESETS
    from embedding.core.reading.pooling import POOLERS
    from mlops.encoders.simple_features.run import ALL
    assert CHOICES["embedding.pooling[]"] == set(POOLERS)
    assert CHOICES["embedding.prompt.preset"] == set(EMBED_PRESETS)
    assert CHOICES["simple_features.extractors[]"] == set(ALL)


def test_old_run_configs_with_removed_settings_still_load(tmp_path):
    """Run configs saved before reasoning / in-code comments were removed still carry those sections (off):
    they load, and the settings are ignored; a config that actually used them stops."""
    old = load_config("llada_instruct.json")
    old["embedding"].update(mode="direct", reasoning={"gen_length": 192, "snapshots": 0},
                            comments={"enabled": False, "strip_existing": False, "hint": "function_ppa"})
    old["experiments"] = {"reasoning": {"denoising_steps": [24, 48]}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({k: v for k, v in old.items() if not k.startswith("_")}))
    assert load_config(str(path))["embedding"]["pooling"] == ["answer"]
    for bad in ({"mode": "reason"}, {"comments": {"enabled": True}}, {"comments": {"strip_existing": True}}):
        path.write_text(json.dumps({"extends": str(CONFIGS_DIR / "llada_instruct.json"), "embedding": bad}))
        with pytest.raises(ValueError, match="removed"):
            load_config(str(path))
