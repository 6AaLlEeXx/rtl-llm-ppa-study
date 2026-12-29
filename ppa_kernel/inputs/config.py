"""The ``ppa_kernel`` config: its own file type, pointing to a normal training config for the model.

A kernel config (``ppa_kernel/configs/default.json`` lists every key) has the sections ``base``,
``embedding``, ``dataset``, ``targets``, ``probe``, ``ntk``, ``kernel``, ``krr``, ``validation``,
``metrics`` and ``out_dir``. ``base.config`` is a training config (preset name or path) that decides the
model, its trained run and the embedding settings; ``embedding`` is merged into that config's
``embedding`` section and ``base.overrides`` are further dotted overrides of it. ``--model`` /
``--pretrained`` / ``--checkpoint`` mean what they mean for ``cli.py experiments`` (``mlops/loading/weights.py``).

``load_kernel_config`` checks every key (a typo stops instead of being ignored), every enumerated value
and every numeric range, resolves the base config and the weights, and checks that the embedding
strategy is differentiable (``gradients/diff_embed.check_supported``). The allowed values of
``ntk.transform``, ``krr.method`` and ``targets.transforms`` come from the registries that implement them.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from config import _read_chain, apply_override, check_keys, deep_merge
from embedding.pipelines.circuitnet import tagged_name

from ..features.transforms import TRANSFORMS
from ..regression.krr import KRR
from .targets import FORWARD

FOLDER = Path(__file__).resolve().parents[1]                  # ppa_kernel/
DEFAULT_KERNEL_CONFIG = FOLDER / "configs" / "default.json"

CHOICES = {
    "dataset.name": {"circuitnet"},
    "dataset.dedup_keep": {"structure", "lowest_id"},
    "targets.kind": {"ppa", "custom"},
    "ntk.transform": set(TRANSFORMS),
    "ntk.outputs": {"full", "per_output"},
    "kernel.layer_weighting": {"none", "normalize"},
    "kernel.device": {"auto", "cpu", "cuda"},
    "krr.method": set(KRR.METHODS),
}
TARGET_TRANSFORMS = set(FORWARD)
FREE_FORM = (("embedding",), ("targets", "transforms"))      # checked elsewhere (base config / here)


@dataclass
class KernelSetup:
    """Everything a run needs, resolved once.

    Attributes:
        kcfg: the kernel config (defaults <- file <- overrides).
        cfg: the resolved base training config (embedding section merged, ``model.merge_lora`` false).
        checkpoint: trained weights folder, or None for the pre-trained / inference-only model.
        family: "diffusion" or "autoregressive".
        name: result folder name (config stem plus the overrides that were given).
        overrides: the kernel-config overrides as given.
    """
    kcfg: dict
    cfg: dict
    checkpoint: Path | None
    family: str
    name: str
    overrides: list = field(default_factory=list)

    @property
    def out_root(self) -> Path:
        """``<out_dir or embeddings_dir/ppa_kernel>/<run_name>``: caches and result folders of this model."""
        base = Path(self.kcfg["out_dir"]) if self.kcfg["out_dir"] else Path(self.cfg["embeddings_dir"]) / "ppa_kernel"
        return base / self.cfg["run_name"]

    @property
    def result_dir(self) -> Path:
        """``<out_root>/<name>``: results.json, results.csv, predictions.csv, run.json of this run."""
        return self.out_root / self.name


def _strip(cfg: dict) -> dict:
    """A copy without the free-form sections (``check_keys`` cannot know their keys)."""
    out = copy.deepcopy(cfg)
    for path in FREE_FORM:
        node = out
        for p in path[:-1]:
            node = node.get(p, {})
        node.pop(path[-1], None)
    return out


def read_kernel_config(path: str | Path | None, overrides: list[str] = ()) -> dict:
    """Defaults <- kernel config file (with ``extends``) <- dotted overrides, checked.

    Raises:
        ValueError: unknown keys, wrong types, bad choices or out-of-range numbers (all listed).
    """
    defaults = json.loads(DEFAULT_KERNEL_CONFIG.read_text())
    kcfg = copy.deepcopy(defaults)
    name = "default"
    if path is not None:
        path = Path(path)
        if not path.exists() and (FOLDER / "configs" / path.name).exists():
            path = FOLDER / "configs" / path.name
        if not path.exists():
            raise SystemExit(f"kernel config {path} not found")
        name = path.stem
        kcfg = deep_merge(kcfg, _read_chain(path.resolve()))
    for o in overrides:
        apply_override(kcfg, o)
    check_keys(_strip(kcfg), _strip(defaults))
    _check_values(kcfg)
    kcfg["_config_name"] = name
    return kcfg


def _get(cfg: dict, dotted: str):
    """The value at a dotted key."""
    node = cfg
    for p in dotted.split("."):
        node = node[p]
    return node


def _check_values(k: dict) -> None:
    """Enumerated values and numeric ranges; raises ``ValueError`` listing every problem."""
    errors = [f"{key} = {_get(k, key)!r}: choose from {sorted(allowed)}"
              for key, allowed in CHOICES.items() if _get(k, key) not in allowed]
    if not isinstance(k["embedding"], dict):
        errors.append("embedding must be a section of embedding settings")
    if not isinstance(k["targets"]["transforms"], dict):
        errors.append("targets.transforms must map target names to transforms")
    else:
        errors += [f"targets.transforms.{n} = {t!r}: choose from {sorted(TARGET_TRANSFORMS)}"
                   for n, t in k["targets"]["transforms"].items() if t not in TARGET_TRANSFORMS]
    if not k["targets"]["names"] or len(set(k["targets"]["names"])) != len(k["targets"]["names"]):
        errors.append(f"targets.names must be a non-empty list without repeats, got {k['targets']['names']}")
    n = k["ntk"]
    if not 0 < n["keep"] <= 1:
        errors.append(f"ntk.keep = {n['keep']}: must be in (0, 1]")
    if n["lora_r"] < 1 or n["shard_designs"] < 1:
        errors.append("ntk.lora_r and ntk.shard_designs must be >= 1")
    bb = n["backward_batch"]
    if bb is not None and (not isinstance(bb, int) or isinstance(bb, bool) or bb < 1):
        errors.append(f"ntk.backward_batch must be null (all at once) or an integer >= 1, got {bb!r}")
    if not n["lora_seeds"] or not all(isinstance(s, int) for s in n["lora_seeds"]) or \
            len(set(n["lora_seeds"])) != len(n["lora_seeds"]):
        errors.append(f"ntk.lora_seeds must be distinct integers, got {n['lora_seeds']}")
    r = k["krr"]
    pw = r["part_weights"]
    if len(pw) != 2 or any(not isinstance(w, (int, float)) or w < 0 for w in pw) or sum(pw) == 0:
        errors.append(f"krr.part_weights must be two non-negative numbers, not both 0, got {pw}")
    if r["lambda_rel"] < 0 or k["probe"]["lambda"] < 0:
        errors.append("krr.lambda_rel and probe.lambda must be >= 0")
    if r["nystrom_m"] < 1 or r["cg_max_iter"] < 1 or r["cg_tol"] <= 0:
        errors.append("krr.nystrom_m and krr.cg_max_iter must be >= 1, krr.cg_tol > 0")
    if k["validation"]["folds"] < 2:
        errors.append(f"validation.folds = {k['validation']['folds']}: must be >= 2")
    if k["kernel"]["tile_columns"] < 8 or k["kernel"]["tile_columns"] % 8:
        errors.append("kernel.tile_columns must be a positive multiple of 8")
    if not 0 < k["dataset"]["dedup"] <= 1 or not 0 < k["dataset"]["leakage_threshold"] <= 1:
        errors.append("dataset.dedup and dataset.leakage_threshold must be in (0, 1]")
    lim = k["dataset"]["limit"]
    if lim is not None and (not isinstance(lim, int) or lim < 2):
        errors.append(f"dataset.limit must be null or an integer >= 2, got {lim!r}")
    if errors:
        raise ValueError("Invalid ppa_kernel setting(s):\n  " + "\n  ".join(errors))


def _flatten(prefix: str, node) -> list[str]:
    """``{"layers": [0.5], "answer_fields": {"enabled": true}}`` -> dotted overrides under ``prefix``."""
    if isinstance(node, dict):
        return [o for k, v in node.items() for o in _flatten(f"{prefix}.{k}", v)]
    return [f"{prefix}={json.dumps(node)}"]


def result_name(kcfg: dict, overrides: list[str]) -> str:
    """Config stem plus the given overrides (shortened with a hash when long), like CircuitNet folders."""
    return tagged_name(kcfg["_config_name"], list(overrides))


def load_kernel_config(path=None, overrides: list[str] = (), model: str = "llada", pretrained: bool = False,
                       checkpoint: str | None = None) -> KernelSetup:
    """Resolve a kernel config, its base config, the model and the weights.

    Args:
        path: kernel config file (default ``ppa_kernel/configs/default.json``).
        overrides: dotted overrides of the kernel config.
        model: ``llada`` (the base config's model), ``llama`` (its LLaMA partner) or any model name /
            HF id / path, as ``cli.py experiments --model``.
        pretrained, checkpoint: as ``cli.py experiments --pretrained / --checkpoint``.

    Raises:
        ValueError / SystemExit: bad settings, no trained weights, an embedding strategy that is not
            differentiable.
    """
    from mlops.loading import resolve_model
    from mlops.loading.weights import experiment_model, experiment_weights
    from ..gradients.diff_embed import check_supported

    overrides = list(overrides)
    kcfg = read_kernel_config(path, overrides)
    base_overrides = list(kcfg["base"]["overrides"]) + _flatten("embedding", kcfg["embedding"])
    if model in ("llada", "llama"):
        family, name = ("diffusion" if model == "llada" else "autoregressive"), None
    else:
        family, name = resolve_model(model)["family"], model
    family, inference_only = experiment_model(kcfg["base"]["config"], base_overrides, family, name)
    cfg, ckpt = experiment_weights(kcfg["base"]["config"], base_overrides, family, pretrained, checkpoint,
                                   inference_only)
    cfg["model"]["merge_lora"] = False          # the trained adapter stays a separate, frozen float32 path
    check_supported(cfg)
    return KernelSetup(kcfg, cfg, Path(ckpt) if ckpt else None, family, result_name(kcfg, overrides), overrides)
