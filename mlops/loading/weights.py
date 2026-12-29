"""Which model and which weights a command uses, and the output folder name that goes with them.

Every command that embeds goes through here, so the rules are in one place:

* **Trained runs** live in ``<output_dir>/<run_name>/`` with ``final/``, ``best/`` and ``checkpoints/step_*``.
  ``cli.py embed`` (``embed_checkpoint``), the experiments and the PPA kernel (``trained_run``) take
  ``final/``, else ``best/``, else stop: a ``checkpoints/step_*`` folder is used only when passed with
  ``--checkpoint``. Without a config the experiments take the run of the model family with the lowest
  validation NLL (and its ``final/``). History: until October 2026 ``embed`` took ``final/`` first and the
  experiments ``best/``; from 31 October to 6 November 2026 both took ``best/`` first (and the experiments
  fell back to the newest ``step_*``). An output's ``weights`` record (``weights_summary``) names the folder.
* **What is recorded with the outputs** (``weights_summary``): which folder (``final``, ``best``,
  ``step_N``, another folder, pre-trained or inference-only), its ``weights_stamp``, the model, the run's
  step / epoch / validation metric at that step, token matching and kept-rows hashes, the code version and
  the date.
* **Pre-trained weights** (``--pretrained`` or ``--checkpoint none``) write to their own run name,
  ``<HF model name>-pretrained`` (``pretrained_run_name``), so they never mix with a fine-tuned run.
* **Inference-only models** (RTLCoder) always use their own weights and are named after the model.
* A run's weights are only used for the model they were trained on (``check_trained_model``; ``load_model``
  checks the checkpoint itself too).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from config import DEFAULT_CONFIG, ROOT, apply_override, baseline_config, deep_merge, load_config

from .registry import family_package, resolve_model


def family_of(cfg: dict) -> str:
    """Model family of a config: ``model.family`` if set, else from the model registry."""
    fam = cfg["model"].get("family", "auto")
    return resolve_model(cfg["model"]["name"])["family"] if fam == "auto" else fam


def pretrained_run_name(cfg: dict) -> str:
    """Run name for embeddings of the pre-trained model: ``<HF model name>-pretrained`` (e.g.
    ``LLaDA-8B-Instruct-pretrained``), so they never mix with a fine-tuned run's outputs; an
    inference-only model (RTLCoder) is always pre-trained and gets no suffix.
    """
    spec = resolve_model(cfg["model"]["name"])
    name = re.sub(r"[^\w.-]+", "_", Path(spec["hf_id"]).name)
    return name if spec["inference_only"] else name + "-pretrained"


def is_pretrained_choice(pretrained: bool, checkpoint: str | None) -> bool:
    """``--pretrained`` or ``--checkpoint none|base``."""
    return bool(pretrained) or (checkpoint or "").lower() in ("none", "base")


# --------------------------------------------------------------------------- cli.py embed

def embed_choice(cfg: dict, pretrained: bool, checkpoint: str | None, command: str) -> tuple[dict, str | None]:
    """The run name and ``--checkpoint`` value ``cli.py embed`` (and train) work with.

    Args:
        cfg: the resolved config (after the ``--model llama`` swap).
        pretrained, checkpoint: ``--pretrained`` and ``--checkpoint``.
        command: "train" or "embed".

    Returns:
        ``(cfg, checkpoint)``: with the pre-trained model, ``run_name`` becomes ``pretrained_run_name``
        and the checkpoint "none"; an inference-only model is named after itself.

    Raises:
        SystemExit: ``--pretrained`` / ``--checkpoint none`` with ``train``.
    """
    if is_pretrained_choice(pretrained, checkpoint):
        if command == "train":
            raise SystemExit("--pretrained / --checkpoint none only apply to embed")
        cfg["run_name"] = pretrained_run_name(cfg)                 # own output folder
        return cfg, "none"
    if command == "embed" and checkpoint is None and str(cfg["embedding"]["checkpoint"]).lower() in ("none", "base"):
        # embedding.checkpoint = "none" in a config means the same as --pretrained: the pre-trained model,
        # so its vectors get the pre-trained run name too (they used to land in the fine-tuned run's folder)
        cfg["run_name"] = pretrained_run_name(cfg)
        return cfg, "none"
    if command == "embed" and resolve_model(cfg["model"]["name"])["inference_only"]:
        cfg["run_name"] = pretrained_run_name(cfg)                 # never write into the preset's LLaDA run
    return cfg, checkpoint


def embed_checkpoint(cfg: dict, cli_value: str | None) -> str | None:
    """Decide which trained weights to embed with.

    Args:
        cfg: resolved config (``embedding.checkpoint``, ``output_dir``, ``run_name``).
        cli_value: ``--checkpoint`` from the command line (wins if given).

    Returns:
        A checkpoint folder, or None for the pre-trained model. "auto" means this
        config's run: ``final/``, else ``best/`` (the same weights the experiments use);
        None / "none" / "base" mean the pre-trained model.

    Raises:
        SystemExit: "auto" and the run has no trained weights. (It used to fall back to the
            pre-trained model with a warning and write into the fine-tuned run's folder, so
            pre-trained vectors could be taken for fine-tuned ones.)
    """
    value = cli_value or cfg["embedding"]["checkpoint"]
    if resolve_model(cfg["model"]["name"])["inference_only"]:
        print(f"[embed] {cfg['model']['name']} is inference-only: using its pre-trained weights")
        return None
    if value in (None, "none", "base"):
        print("[embed] using the pre-trained model (no fine-tuned weights)")
        return None
    if value == "auto":
        run = Path(cfg["output_dir"]) / cfg["run_name"]
        ckpt = pick_checkpoint(run)
        if ckpt is not None:
            print(f"[embed] using fine-tuned weights {ckpt}")
            return str(ckpt)
        raise SystemExit(f"[embed] no trained weights in {run} (final/ or best/). Train first with the same config, "
                         "pass --checkpoint <folder>, or add --pretrained to embed the pre-trained model.")
    return value


# --------------------------------------------------------------------------- cli.py experiments

def experiment_model(config: str | None, overrides: list[str], family: str, model: str | None):
    """The model an experiment runs: ``--model <name>`` replaces the config's model.

    Args:
        config, overrides: the experiment's config and dotted overrides (``overrides`` is extended in place
            with the model choice, applied before the user's overrides so ``model.path=...`` still works).
        family: from ``--model llada|llama``.
        model: any other ``--model`` value (registry name, HF id or path), or None.

    Returns:
        ``(family, inference_only)``: a causal-LM config (e.g. rtlcoder.json) is that family already.
    """
    if model:                                       # that model, not the config's local weights
        overrides[:0] = [f"model.name={model}", "model.path=null", "model.family=auto"]
    given = load_config(config, overrides)
    if family_of(given) == "autoregressive":
        family = "autoregressive"
    return family, resolve_model(given["model"]["name"])["inference_only"]


def experiment_weights(config: str | None, overrides: list[str], family: str, pretrained: bool,
                       checkpoint: str | None, inference_only: bool) -> tuple[dict, Path | None]:
    """The config and weights an experiment evaluates.

    Pre-trained (``--pretrained``, ``--checkpoint none`` or an inference-only model): the config's model
    (or its LLaMA partner) as is, under ``pretrained_run_name``. Otherwise the trained run
    (``trained_run``), with ``--checkpoint <folder>`` replacing its weights.
    """
    if inference_only or is_pretrained_choice(pretrained, checkpoint):
        cfg = load_config(config, overrides)        # default.json if no config is given
        if family == "autoregressive" and family_of(cfg) != "autoregressive":
            cfg = baseline_config(cfg)
        cfg["run_name"] = pretrained_run_name(cfg)
        return cfg, None
    cfg, ckpt = trained_run(family, config, overrides)
    return cfg, Path(checkpoint) if checkpoint else ckpt


def pick_checkpoint(run: Path) -> Path | None:
    """The weights of a run folder used automatically: ``final/``, else ``best/`` (None if neither exists).

    A ``checkpoints/step_*`` folder holds mid-training weights and is never picked silently: pass it with
    ``--checkpoint``."""
    for name in ("final", "best"):
        if (run / name).exists():
            return run / name
    return None


def best_metric(run: Path, metric: str) -> float:
    """Lowest value of ``metric`` in a run's ``metrics/eval.csv`` (inf if missing)."""
    path = run / "metrics" / "eval.csv"
    if not path.exists():
        return float("inf")
    values = [float(r[metric]) for r in csv.DictReader(path.open()) if r.get(metric)]
    return min(values) if values else float("inf")


def trained_run(family: str, config: str | None, overrides: list[str]) -> tuple[dict, Path]:
    """Choose the trained run and weights the experiment evaluates.

    Args:
        family: "diffusion" or "autoregressive".
        config: a config file / preset name, or None. With a config, its run is
            used (for "autoregressive", the ``-llama3`` baseline run of it).
            Without one, every run in ``runs/`` of this family with weights is
            considered and the one with the lowest validation ``PRIMARY_METRIC``
            (nll_bound / nll) wins; ties go to the newest run.
        overrides: dotted overrides applied to the chosen config.

    Returns:
        ``(cfg, checkpoint_folder)``; old run configs are merged over the
        current defaults so keys added later exist.

    Raises:
        SystemExit: no trained run found (with the command to train one), or the run was trained on
            another model than the config names.
    """
    if config is not None:
        cfg = load_config(config, overrides)
        if family == "autoregressive" and family_of(cfg) != "autoregressive":
            cfg = baseline_config(cfg)
        run = Path(cfg["output_dir"]) / cfg["run_name"]
        ckpt = pick_checkpoint(run)
        if ckpt is None:
            steps = sorted((run / "checkpoints").glob("step_*"))
            raise SystemExit(f"No trained weights in {run} (final/ or best/). Train first: python cli.py train {config}"
                             + (" --model llama" if family == "autoregressive" else "")
                             + (f"; or use a mid-training checkpoint explicitly: --checkpoint {steps[-1]}" if steps else ""))
        check_trained_model(cfg, run)
        return cfg, ckpt

    metric = family_package(family).objective.PRIMARY_METRIC
    default = json.loads(DEFAULT_CONFIG.read_text())
    candidates = []
    for cfg_file in sorted((ROOT / default["output_dir"]).glob("*/config.json")):
        cfg = deep_merge(default, json.loads(cfg_file.read_text()))     # fills keys added since that run
        run = cfg_file.parent
        ckpt = pick_checkpoint(run)
        if family_of(cfg) == family and ckpt is not None:
            candidates.append((best_metric(run, metric), -cfg_file.stat().st_mtime, cfg, ckpt))
    if not candidates:
        raise SystemExit(f"No trained {family} run found in {ROOT / default['output_dir']}. Train one first "
                         f"(python cli.py train <config>{' --model llama' if family == 'autoregressive' else ''}), "
                         "or add --pretrained to use the pre-trained model.")
    score, _, cfg, ckpt = min(candidates, key=lambda c: c[:2])
    for o in overrides:
        apply_override(cfg, o)
    check_trained_model(cfg, ckpt.parent)
    print(f"[experiment] picked run {cfg['run_name']} ({metric} = {score:.4f}) out of {len(candidates)}")
    return cfg, ckpt


def check_trained_model(cfg: dict, run: Path) -> None:
    """Stop if the run's weights were trained on another model than ``cfg`` names (e.g. ``--model llada-1.5``
    with a run of LLaDA-8B-Instruct): its adapter would be put on the wrong model."""
    run = run.parent if run.name == "checkpoints" else run
    saved = run / "config.json"
    if saved.exists():
        trained = json.loads(saved.read_text())["model"]["name"]
        if resolve_model(trained)["hf_id"] != resolve_model(cfg["model"]["name"])["hf_id"]:
            raise SystemExit(f"run {run.name} was trained on {trained}, not {cfg['model']['name']}; "
                             "add --pretrained to use the pre-trained model, or pick a config trained on it")


# --------------------------------------------------------------------------- what is recorded with outputs

def weights_stamp(checkpoint) -> str | None:
    """A short id of the weights in a checkpoint folder (None for the pre-trained model).

    Built from every file's name and size and an MD5 of its first and last MiB, so retraining into
    the same folder gives a new id without reading gigabytes. Stored with results to tell whether
    they were made with the weights that are there now.
    """
    if not checkpoint:
        return None
    h = hashlib.md5()
    for f in sorted(p for p in Path(checkpoint).rglob("*") if p.is_file()):
        size = f.stat().st_size
        h.update(f"{f.relative_to(checkpoint)}:{size}".encode())
        with open(f, "rb") as fh:
            h.update(fh.read(1 << 20))
            if size > 2 << 20:
                fh.seek(-(1 << 20), 2)
                h.update(fh.read())
    return h.hexdigest()[:16]


def _rows(path: Path) -> list[dict]:
    """Rows of a metrics CSV ([] if missing)."""
    return list(csv.DictReader(path.open())) if path.exists() else []


def _number(value):
    """A CSV cell as int / float (None if empty)."""
    if value in (None, ""):
        return None
    f = float(value)
    return int(f) if f.is_integer() and "." not in str(value) else f


def _run_summary(ckpt: Path) -> dict | None:
    """Training facts of the run a checkpoint folder belongs to (None if it is not inside a run folder).

    ``step`` is the optimizer step of the weights: the last logged step for ``final/``, the step with the lowest
    validation metric for ``best/``, N for ``checkpoints/step_N``. ``val`` is the validation metric logged at that
    step (and ``final_eval`` for ``final/``). Values a run does not have (older runs) are None."""
    run = next((d for d in (ckpt.parent, ckpt.parent.parent) if (d / "config.json").exists()), None)
    if run is None:
        return None
    rcfg = json.loads((run / "config.json").read_text())
    metric = family_package(family_of(rcfg)).objective.PRIMARY_METRIC
    train, evals = _rows(run / "metrics" / "train.csv"), _rows(run / "metrics" / "eval.csv")
    scored = [r for r in evals if r.get(metric)]
    if ckpt.name == "final":
        step = _number(train[-1]["step"]) if train else None
    elif ckpt.name == "best":
        step = _number(min(scored, key=lambda r: float(r[metric]))["step"]) if scored else None
    else:
        m = re.fullmatch(r"step_(\d+)", ckpt.name)
        step = int(m.group(1)) if m else None

    def at(rows):
        """The last row logged at ``step`` ({} if none)."""
        return next((r for r in reversed(rows) if step is not None and _number(r["step"]) == step), {})

    val = {metric: _number(at(scored).get(metric))}
    if ckpt.name == "final":
        final = _rows(run / "metrics" / "final_eval.csv")
        val["final_eval"] = _number(final[-1].get(metric)) if final else None
    match = json.loads((run / "token_matching.json").read_text()) if (run / "token_matching.json").exists() else {}
    data = json.loads((run / "data.json").read_text()) if (run / "data.json").exists() else {}
    return {"name": run.name, "step": step, "epoch": _number(at(train).get("epoch")), "val": val,
            "grad_accum": match.get("matched_grad_accum", rcfg.get("training", {}).get("grad_accum_steps")),
            "token_factor": match.get("factor"),
            "kept_rows_hash": {s: data[s].get("kept_rows_hash") for s in ("train", "val") if s in data} or None}


def weights_summary(cfg: dict, checkpoint) -> dict:
    """Which weights made an output, in a few lines; written next to (never into) an output's fingerprint.

    Args:
        cfg: the resolved config the output was made with.
        checkpoint: the weights folder used (None: the model's own pre-trained weights).

    Returns:
        ``{"weights": final | best | step_N | <folder name> | pre-trained | inference-only, "checkpoint",
        "weights_stamp", "model", "hf_id", "model_path", "run": {name, step, epoch, val, grad_accum, token_factor,
        kept_rows_hash} or None, "code": {git_commit, git_dirty}, "date"}``.
    """
    from mlops.code_version import code_version
    spec = resolve_model(cfg["model"]["name"])
    ckpt = Path(checkpoint) if checkpoint else None
    kind = "inference-only" if spec["inference_only"] else ckpt.name if ckpt else "pre-trained"
    return {"weights": kind, "checkpoint": str(ckpt) if ckpt else None, "weights_stamp": weights_stamp(ckpt),
            "model": cfg["model"]["name"], "hf_id": spec["hf_id"], "model_path": cfg["model"].get("path"),
            "run": _run_summary(ckpt) if ckpt else None, "code": code_version(),
            "date": datetime.now().isoformat(timespec="seconds")}
