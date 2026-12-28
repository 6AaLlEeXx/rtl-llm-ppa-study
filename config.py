"""Configuration handling.

Every run is described by one JSON file. It is deep-merged over
``mlops/configs/default.json``, so a config only needs the keys it changes. A config
can also build on another one with ``"extends"``:

    {"extends": "llada_instruct.json", "embedding": {"raw_code": true, "pooling": ["code_mean"]}}

(resolved relative to the file, or else a preset of that name in ``mlops/configs/``; chains are
allowed, and a list ``"extends": ["legacy_extended.json", "llada_instruct.json"]`` is merged left to right, so
later files win). A preset is also found by name alone: ``cli.py train llada_instruct.json``, or by its
pre-``mlops/`` path ``configs/llada_instruct.json``. Command-line overrides use
dotted keys: ``training.lr=5e-5`` (values are parsed as JSON when possible).

The resolved config carries ``_config_name`` (the file's stem), used to name
embedding output folders.
"""
from __future__ import annotations

import copy
import difflib
import json
from pathlib import Path

from mlops.loading.registry import resolve_model

ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = ROOT / "mlops" / "configs"            # the presets
DEFAULT_CONFIG = CONFIGS_DIR / "default.json"


def deep_merge(base: dict, override: dict, _path: str = "") -> dict:
    """Recursively merge two config dicts without modifying either.

    Args:
        base: the lower-priority dict (e.g. the defaults).
        override: the higher-priority dict; nested dicts are merged key by key,
            any other value (including lists) replaces the base value. Sections in ``FREE_FORM`` (lists of
            user-chosen names, e.g. ``data.cross_leak.targets``) are replaced as a whole, so ``{}`` clears them.

    Returns:
        A new dict.

    Used by: ``load_config`` (defaults <- preset chain) and the experiment runner.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        full = f"{_path}.{key}" if _path else key
        if isinstance(value, dict) and isinstance(out.get(key), dict) and full not in FREE_FORM:
            out[key] = deep_merge(out[key], value, full)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: dict, assignment: str) -> None:
    """Apply one command-line override ``"a.b.c=value"`` to ``cfg`` in place.

    Args:
        cfg: the config dict to modify.
        assignment: dotted key path and value. The value is parsed as JSON when
            possible (``5e-5``, ``true``, ``[0.5]``, ``null``, ``"text"``),
            otherwise kept as a plain string. Missing intermediate dicts are created.

    Raises:
        ValueError: if there is no "=" in ``assignment``.
    """
    key, sep, raw = assignment.partition("=")
    if not sep:
        raise ValueError(f"Override must look like key=value, got {assignment!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def _read_chain(path: Path) -> dict:
    """Read a config file and resolve its ``"extends"`` chain.

    Args:
        path: absolute path of a JSON config.

    Returns:
        The merged dict of the file and all its ancestors (parents first, the
        file itself last); ``extends`` paths are relative to the file that
        declares them, or else name a preset in ``CONFIGS_DIR`` (so a config of one's own outside
        that folder can still say ``"extends": "llada_instruct.json"``). The defaults are *not*
        included (see ``load_config``).
    """
    data = json.loads(path.read_text())
    parents = data.pop("extends", None) or []
    out = {}
    for parent in ([parents] if isinstance(parents, str) else parents):   # a list: merged left to right
        target = path.parent / parent
        if not target.exists() and (CONFIGS_DIR / Path(parent).name).exists():
            target = CONFIGS_DIR / Path(parent).name
        out = deep_merge(out, _read_chain(target.resolve()))
    return deep_merge(out, data)


def load_config(path: str | Path | None = None, overrides: list[str] = ()) -> dict:
    """Build the full config of a run: defaults <- (extended) preset <- overrides.

    Args:
        path: a JSON file path, a preset name from ``mlops/configs/`` (e.g.
            ``"llada_instruct.json"``), or None for ``mlops/configs/default.json``.
        overrides: dotted ``"key=value"`` strings applied last (see ``apply_override``).

    Returns:
        The resolved config dict. It also carries ``_config_name`` (the file
        stem, used to name embedding output folders), and ``output_dir``,
        ``embeddings_dir`` and ``data.cache_dir`` are made absolute inside the
        repo so scripts work from any working directory.

    Example:
        ``cfg = load_config("llada_instruct.json", ["training.lr=5e-5"])``
    """
    cfg = json.loads(DEFAULT_CONFIG.read_text())
    name = "default"
    if path is not None:
        path = Path(path)
        if not path.exists() and (CONFIGS_DIR / path.name).exists():
            path = CONFIGS_DIR / path.name               # "cli.py train llada_instruct.json" (or configs/...)
        name = path.stem
        if path.resolve() != DEFAULT_CONFIG:
            cfg = deep_merge(cfg, _read_chain(path.resolve()))
    for o in overrides:
        apply_override(cfg, o)
    check_keys(cfg, json.loads(DEFAULT_CONFIG.read_text()))   # typos fail here instead of being ignored
    cfg["_config_name"] = name
    cfg["_overrides"] = list(overrides)                  # e.g. names CircuitNet output folders per strategy
    # relative output/cache folders live in the repo root, whatever the working directory
    places = [(cfg, "output_dir"), (cfg, "embeddings_dir"), (cfg["data"], "cache_dir")]
    if "simple_features" in cfg:
        places += [(cfg["simple_features"], "out_dir"), (cfg["simple_features"]["hardware"], "cache_dir")]
    targets = cfg["data"].get("cross_leak", {}).get("targets")
    if isinstance(targets, dict):                        # leak-check folders: relative to the repo root too
        places += [(targets, k) for k in targets]
    for k in (targets if isinstance(targets, dict) else {}):
        if isinstance(targets[k], str):
            targets[k] = str(Path(targets[k]).expanduser())   # "~/data/circuitNetv3"
    for node, key in places:
        if isinstance(node.get(key), str) and node[key] and not Path(node[key]).is_absolute():
            node[key] = str(ROOT / node[key])
    return validate_config(cfg)


# allowed values of enumerated settings: a typo must fail loudly instead of silently falling back
CHOICES = {
    "prompt_style": {"auto", "alpaca", "chat", "plain"},
    "model.dtype": {"bfloat16", "float16", "float32"},
    "finetune.method": {"lora", "dora", "full"},
    "finetune.quantization": {"none", "4bit", "8bit"},
    "objective.loss_scope": {"full", "response", "code&response"},
    "objective.eval_masks": {"independent", "complementary"},
    "objective.pad_policy": {"attention_mask", "eos"},
    "objective.masking": {"exact", "bernoulli"},
    "objective.t_sampling": {"stratified", "uniform"},
    "training.schedule": {"wsd", "cosine", "constant"},
    "training.optimizer": {"adamw", "adamw_8bit", "paged_adamw_8bit"},
    "data.split_by": {"row", "module", "similarity"},
    "embedding.prompt.preset": {"ppa", "function", "one_word", "code_only", "deeprtl", "deeprtl_boiler", "poem"},
    "embedding.layer_aggregation": {"mean", "concat"},
    "embedding.pooling[]": {"answer", "code_mean", "code_max", "all_mean", "last_token", "masked_mean"},
    "training.wandb.mode": {"online", "offline"},
    "embedding.token_norm": {None, "none", "layernorm"},
    "embedding.answer_fields.pooling": {"mean", "concat"},
    "embedding.robust.maskable": {"prefix", "code", "full"},
    "embedding.robust.pool_over": {"answer", "masked_and_answer"},
    "rtl.yosys.metric": {"cells", "flops", "comb"},
    "rtl.yosys.transform": {"linear", "sqrt", "log1p"},
    "simple_features.tokens.module_weights": {"mean", "tokens", "yosys"},
    "simple_features.hardware.hierarchy": {"flatten", "text"},
    "simple_features.extractors[]": {"keywords", "tokens", "hw_regex", "hw_yosys"},
}


# settings that were removed: harmless when empty (old run configs still have them), an error when set
LEGACY = {
    "data.mixture": "dataset mixtures were removed; use data.sources, e.g. data.sources='[\"deeprtl\"]'",
    "simple_features.tokens.train_mixture": "removed with dataset mixtures; use simple_features.tokens.train_sources",
    "training.eval_per_source": "per-source evaluation was removed with dataset mixtures",
    "embedding.mode": "reasoning before the read (embedding.mode = \"reason\") was removed; only \"direct\" remains",
    "embedding.reasoning": "removed with the reasoning mode (old run configs still carry it; it is ignored)",
    "embedding.comments": "in-code comments (embedding.comments.enabled / strip_existing) were removed",
    "experiments": "removed with the reasoning experiment (old run configs still carry it; it is ignored)",
}
# settings added later, with the value that reproduces what happened before they existed: a run config saved
# before a setting was added behaved as if it had this value (``resume_conflicts`` compares against it, the
# ``legacy_extended`` preset sets it, and caches leave a setting out of their key while it has this value)
ADDED_SETTINGS = {
    "data.split_threshold": 0.8,
    "data.split_min_tokens": 30,
    "data.deeprtl": {"categories": {"line_level": 1.0, "functional": 1.0, "specs": 1.0}, "mix_share": None,
                     "curriculum": "mix", "replay": 0.0},
    "data.cross_leak": {"targets": {}, "threshold": 0.8, "min_tokens": 30},
    "objective.complementary_masks": False,
    "objective.loss_chunk_tokens": None,
    "objective.eval_masks": "independent",
    "training.eval_rows": None,
    "training.final_eval_full": False,
    "training.max_tokens_per_micro_batch": None,
    "training.eval_max_tokens_per_micro_batch": None,
}


def with_added_settings(saved: dict) -> dict:
    """A run config saved before some ``ADDED_SETTINGS`` existed, with those settings at their old value
    (so filling in today's defaults afterwards cannot silently change what the run did)."""
    out = copy.deepcopy(saved)
    for path, value in ADDED_SETTINGS.items():
        node, parts = out, path.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node.setdefault(parts[-1], copy.deepcopy(value))
    return out


# sections whose keys are names chosen by the user (not checked against default.json)
FREE_FORM = {"data.cross_leak.targets"}
# sections that may be null (turned off as a whole)
NULLABLE = {"data.deeprtl"}

# what an old config may still hold for a removed setting without changing anything (default: empty)
LEGACY_HARMLESS = {
    "embedding.mode": lambda v: v == "direct",
    "embedding.reasoning": lambda v: True,          # only read in reason mode, which embedding.mode rules out
    "embedding.comments": lambda v: not (isinstance(v, dict) and (v.get("enabled") or v.get("strip_existing"))),
    "experiments": lambda v: True,
}


def check_keys(cfg: dict, defaults: dict) -> None:
    """Every setting must exist in ``mlops/configs/default.json`` and have a compatible type.

    A misspelled key (in a JSON file or a ``key=value`` override) would otherwise be added next to the
    real one and silently ignored, so the run would use the default instead of what was asked for.

    Rules: an unknown key is an error (with the closest existing name as a hint); a section must stay a
    section; where the default is a number or a boolean the value must be one too (or null); where it is
    a list the value must be a list. Keys whose default is null or a string accept any value. Top-level
    keys starting with ``_`` are internal. Removed settings (``LEGACY``) are accepted when they change
    nothing (empty, or ``LEGACY_HARMLESS``), e.g. the reasoning / comments sections of old run configs.

    Raises:
        ValueError: listing every problem.
    """
    errors = []

    def walk(node: dict, ref: dict, path: str) -> None:
        for key, value in node.items():
            full = f"{path}.{key}" if path else key
            if not path and key.startswith("_"):
                continue
            if key not in ref:
                if full in LEGACY:
                    if not LEGACY_HARMLESS.get(full, lambda v: not v)(value):
                        errors.append(f"{full}: {LEGACY[full]}")
                    continue
                close = difflib.get_close_matches(key, list(ref), n=1, cutoff=0.6)
                hint = f" - did you mean {(path + '.') if path else ''}{close[0]}?" if close else ""
                errors.append(f"{full}: unknown setting{hint}")
                continue
            default = ref[key]
            if full in FREE_FORM:
                if not isinstance(value, dict):
                    errors.append(f"{full} must map names to values, got {value!r}")
            elif isinstance(default, dict):
                if value is None and full in NULLABLE:
                    continue
                if isinstance(value, dict):
                    walk(value, default, full)
                else:
                    errors.append(f"{full} is a section of settings, got {value!r}")
            elif value is None or default is None or isinstance(default, str):
                continue
            elif isinstance(default, bool) and not isinstance(value, bool):
                errors.append(f"{full} must be true or false, got {value!r}")
            elif isinstance(default, (int, float)) and not isinstance(default, bool) and \
                    (isinstance(value, bool) or not isinstance(value, (int, float))):
                errors.append(f"{full} must be a number, got {value!r}")
            elif isinstance(default, list) and not isinstance(value, list):
                errors.append(f"{full} must be a list, got {value!r}")

    walk(cfg, defaults, "")
    if errors:
        raise ValueError("Invalid config setting(s):\n  " + "\n  ".join(errors))


def validate_config(cfg: dict) -> dict:
    """Check enumerated settings against ``CHOICES``; raise ``ValueError`` listing every bad value.

    Keys that a config does not have are skipped (older run configs, partial dicts).
    """
    errors = []
    for key, allowed in CHOICES.items():
        is_list = key.endswith("[]")
        node = cfg
        for part in key.rstrip("[]").split("."):
            if not isinstance(node, dict) or part not in node:
                node = KeyError
                break
            node = node[part]
        if node is KeyError:
            continue
        values = node if is_list else [node]
        if is_list and not isinstance(node, list):
            errors.append(f"{key[:-2]} must be a list, got {node!r}")
            continue
        for v in values:
            if v not in allowed:
                errors.append(f"{key.rstrip('[]')} = {v!r}: choose from {sorted(map(str, allowed))}")
    if errors:
        raise ValueError("Invalid config value(s):\n  " + "\n  ".join(errors))
    return cfg


def partner_suffix(suffix: str, partner: str) -> str:
    """``baseline.run_suffix``; "auto" = "-<partner>" for registry partners other than LLaMA-3 (e.g.
    "-qwen2.5-coder-7b-instruct"), else "-llama3" (what every run before "auto" got)."""
    from mlops.loading.registry import MODEL_REGISTRY
    if suffix != "auto":
        return suffix
    if partner in MODEL_REGISTRY and "meta-llama" not in MODEL_REGISTRY[partner]["hf_id"].lower():
        return "-" + partner
    return "-llama3"


def baseline_config(cfg: dict) -> dict:
    """The same experiment with the autoregressive baseline model swapped in.

    Args:
        cfg: a resolved config (from ``load_config``).

    Returns:
        A copy where ``model.name`` is the baseline partner (``baseline.model``;
        "auto" picks the registry partner of ``model.name``: base -> LLaMA-3-8B,
        instruct -> LLaMA-3-8B-Instruct), ``model.family`` is "autoregressive",
        and ``run_name`` gets ``baseline.run_suffix`` ("auto": "-llama3" for the LLaMA-3 partners, else
        "-<partner>", e.g. "-qwen2.5-coder-7b-instruct").
        Data, prompts, LoRA, optimiser, schedule, batch size, steps and the
        embedding strategy are unchanged.

    Used by: ``cli.py --model llama`` and ``embedding/pipelines/experiment.py`` (``cli.py experiments``).
    """
    out = copy.deepcopy(cfg)
    b = cfg["baseline"]
    if b["model"] == "auto":
        spec = resolve_model(cfg["model"]["name"])
        partner = spec.get("baseline")
        if partner is None and spec["family"] == "autoregressive":
            partner = cfg["model"]["name"]                 # already a causal LM: it is its own baseline
        if partner is None:
            raise ValueError(f"No automatic autoregressive partner for model {cfg['model']['name']!r}; "
                             "set baseline.model, e.g. baseline.model=llama-3-8b-instruct")
    else:
        partner = b["model"]
    if partner != cfg["model"]["name"]:                    # another model: its own local copy, if any
        out["model"]["path"] = b.get("path")
    out["model"]["name"] = partner
    out["model"]["mask_token_id"] = "auto"
    out["model"]["family"] = "autoregressive"
    out["run_name"] = cfg["run_name"] + partner_suffix(b["run_suffix"], partner)
    out["_config_name"] = cfg["_config_name"]
    return out
