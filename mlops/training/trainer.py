"""Training loop with metrics and checkpoints, shared by both model families.

The objective comes from ``mlops/encoders/diffusion_rtl/objective.py`` (LLaDA) or
``mlops/encoders/causal_lm/objective.py`` (LLaMA baseline), chosen by the model's family; everything else - data,
batching, optimiser, schedule, logging, checkpointing - is identical.

Outputs (``<output_dir>/<run_name>/``)::

    config.json                  fully resolved config of the run
    token_matching.json          LLaDA only, if training.match_arm_token_count: the estimated factor
    metrics/train.jsonl|.csv     loss, acc, (mask_ratio), lr, grad_norm, tokens/s, memory,
                                 loss_tokens (per update), loss_tokens_total, target_tokens_total,
                                 epoch (fractional), elapsed_s
    metrics/eval.jsonl|.csv      LLaDA: nll_bound, ppl_bound, acc, ce_t0..ce_t4 | LLaMA: nll, ppl, acc
    checkpoints/step_XXXXXX/     trainable weights + optimizer state (last N kept)
    best/                        trainable weights with the lowest validation NLL (bound)
    final/                       trainable weights at the end of training

Eval rows also carry ``loss_tokens_total``, ``epoch`` and ``elapsed_s`` so curves can be
plotted against tokens or time (``plot_metrics.py``).

"Loss tokens" are the tokens that actually received a loss: all targets for the
autoregressive baseline, only the masked targets for LLaDA. With
``training.match_arm_token_count`` (default on) LLaDA's gradient accumulation is
scaled so that, in expectation, both families get the same loss tokens per
update and over the run (see ``mlops/training/token_matching.py``).

A checkpoint stores only what was trained (LoRA adapter or unfrozen tensors);
embedding uses ``final/`` of the same run unless ``embedding.checkpoint`` says otherwise.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mlops.data import Collator, build_datasets, length_grouped_batches
from mlops.data.pipeline import dataset_provenance
from mlops.loading import count_parameters, family_package, load_model, save_trainable

from .metrics import MetricLogger
from .optim import build_optimizer, lr_factor
from .token_matching import estimate_loss_token_factor, matched_grad_accum


def _to(batch, device):
    """Move every tensor of a batch dict to ``device`` (non-tensors are kept)."""
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def _get_rng() -> dict:
    """All random-number-generator states the training loop uses (for exact resume)."""
    out = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def _set_rng(st: dict) -> None:
    """Restore the states saved by ``_get_rng``."""
    random.setstate(st["python"]); np.random.set_state(st["numpy"]); torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _checkpoints(run_dir: Path) -> list[Path]:
    """Checkpoint folders ``checkpoints/step_*`` of a run, oldest first."""
    return sorted((run_dir / "checkpoints").glob("step_*"))


# settings that may differ when an interrupted run is resumed: they do not change what is learned
# (where to write, how often to log / evaluate / save, how long to train, monitoring)
RESUME_MAY_CHANGE = ("run_name", "output_dir", "embeddings_dir", "baseline.", "embedding.", "experiments.", "rtl.",
                     "simple_features.", "model.path", "model.check_checkpoint_base", "model.merge_lora",
                     "data.cache_dir", "data.num_proc",
                     "training.max_steps", "training.epochs", "training.log_every", "training.eval_every",
                     "training.eval_at_start", "training.eval_max_batches", "training.eval_mc_samples",
                     "training.final_eval_mc_samples", "training.save_every", "training.keep_last_checkpoints",
                     "training.resume", "training.tensorboard", "training.wandb.", "training.num_workers")


def _flat(d: dict, prefix: str = "") -> dict:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}`` (internal ``_`` keys left out)."""
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def resume_conflicts(saved: dict, cfg: dict) -> list[str]:
    """Settings that differ between a run's saved ``config.json`` and the config resuming it.

    Resuming with another learning rate, batch size, data, model or objective would silently train a
    mixture of two runs. Settings in ``RESUME_MAY_CHANGE`` and settings the saved config does not have
    (written before they existed) are not compared.
    """
    old, new = _flat(saved), _flat(json.loads(json.dumps(cfg)))
    return [f"{k}: {old[k]!r} -> {new[k]!r}" for k in old
            if k in new and old[k] != new[k] and not any(k == m or (m.endswith(".") and k.startswith(m))
                                                         for m in RESUME_MAY_CHANGE)]


def train(cfg: dict) -> Path:
    """Fine-tune a model on the configured data; the entry point of ``cli.py train``.

    The family's objective (``mlops/encoders/diffusion_rtl/objective.py`` or
    ``mlops/encoders/causal_lm/objective.py``) provides the loss and evaluation; everything else is
    shared: length-grouped batches, gradient accumulation, bf16 autocast,
    clipping, AdamW + LR schedule, periodic evaluation with fixed seeds,
    checkpoint rotation and exact resume (same batch order) after interruption.

    Args:
        cfg: resolved config.

    Returns:
        The run folder ``<output_dir>/<run_name>`` containing ``config.json``,
        ``metrics/``, ``checkpoints/``, ``best/`` and ``final/`` (see module docstring).
    """
    from mlops.loading import resolve_model
    if resolve_model(cfg["model"]["name"])["inference_only"]:     # refuse before creating a run folder
        raise SystemExit(f"{cfg['model']['name']} is inference-only: use it with `cli.py embed` / `cli.py experiments`, "
                         "it cannot be trained")
    tcfg, ocfg = cfg["training"], cfg["objective"]
    run_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    saved = run_dir / "config.json"
    if tcfg["resume"] and _checkpoints(run_dir) and saved.exists():
        conflicts = resume_conflicts(json.loads(saved.read_text()), cfg)
        if conflicts:
            raise SystemExit(f"[train] {run_dir} has checkpoints of a run with other settings:\n  " + "\n  ".join(conflicts)
                             + "\nResume with the same settings, or start a new run (another run_name=...).")
    saved.write_text(json.dumps(cfg, indent=2))
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True

    resume_from = _checkpoints(run_dir)[-1] if (tcfg["resume"] and _checkpoints(run_dir)) else None
    lm = load_model(cfg, training=True, checkpoint_dir=resume_from)
    model, device, method = lm.model, lm.device, cfg["finetune"]["method"]
    objective = family_package(lm.family).objective
    primary = objective.PRIMARY_METRIC
    trainable, total = count_parameters(model)
    print(f"[train] {cfg['model']['name']} ({lm.family}) | {method} | quant={cfg['finetune']['quantization']} | "
          f"trainable {trainable / 1e6:.1f}M / {total / 1e6:.0f}M params")

    train_ds, val_ds = build_datasets(cfg, lm.tokenizer, lm.instruct)
    # which rows were trained / validated on: compare a LLaDA run with its baseline via kept_rows_hash
    (run_dir / "data.json").write_text(json.dumps(dataset_provenance(cfg, lm.tokenizer, lm.instruct), indent=2))
    collate = Collator(lm.tokenizer, ocfg["loss_scope"], ocfg["pad_policy"])
    mb, base_accum = tcfg["micro_batch_size"], tcfg["grad_accum_steps"]
    if not (isinstance(mb, int) and mb >= 1 and isinstance(base_accum, int) and base_accum >= 1):
        raise ValueError(f"training.micro_batch_size ({mb}) and training.grad_accum_steps ({base_accum}) "
                         "must be integers >= 1 (1 = no accumulation)")
    lengths = train_ds["length"]
    batches_per_epoch = math.ceil(len(lengths) / mb)
    # optimizer steps are always computed with the configured accumulation, so a matched
    # LLaDA run makes exactly as many updates as its baseline (it just sees more data per update)
    total_steps = min(tcfg["max_steps"] or 10**12, tcfg["epochs"] * batches_per_epoch // base_accum)
    if total_steps < 1:
        raise ValueError(f"No optimizer steps: {len(lengths)} rows, micro_batch_size {mb}, "
                         f"grad_accum_steps {base_accum}, epochs {tcfg['epochs']}")
    accum = base_accum
    if tcfg.get("match_arm_token_count", False) and lm.family == "diffusion":
        reference = family_package("autoregressive").objective
        est = estimate_loss_token_factor(objective, reference, train_ds, collate, ocfg, lm.mask_id,
                                         mb, cfg["seed"], tcfg.get("match_estimate_batches", 512))
        accum = matched_grad_accum(base_accum, est["factor"])
        est.update(grad_accum_steps=base_accum, matched_grad_accum=accum, achieved_factor=accum / base_accum)
        (run_dir / "token_matching.json").write_text(json.dumps(est, indent=2))
        print(f"[train] match_arm_token_count: baseline gets {est['factor']:.3f} +- {est['factor_se']:.3f}x "
              f"LLaDA's loss tokens per micro-batch -> grad_accum {base_accum} -> {accum} "
              f"(achieved {accum / base_accum:.3f}x)")
    val_batches = length_grouped_batches(val_ds["length"], mb, cfg["seed"], shuffle=False)[:tcfg["eval_max_batches"]]

    def val_iter():
        """Fresh iterator over the (fixed) validation batches, already on the device."""
        loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate,
                            generator=torch.Generator().manual_seed(cfg["seed"]))   # never touch the global RNG
        return (_to(b, device) for b in loader)

    optimizer = build_optimizer(model, tcfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, total_steps, tcfg))
    logger = MetricLogger(run_dir / "metrics", tcfg["tensorboard"], tcfg.get("wandb"), cfg["run_name"],
                          {**cfg, "family": lm.family})
    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_nll": float("inf"),
             "loss_tokens_total": 0, "target_tokens_total": 0, "elapsed_s": 0.0, "grad_accum": accum}
    if resume_from is not None:
        saved = torch.load(resume_from / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        state = {**state, **saved["state"]}                  # older checkpoints lack the token counters
        if "rng" in saved:                                    # exact resume: masks / dropout continue identically
            _set_rng(saved["rng"])
        logger.truncate_after(state["step"])                  # drop rows logged after this checkpoint
        if state["grad_accum"] != accum:                      # keep the run's original accumulation
            print(f"[train] resume: keeping grad_accum {state['grad_accum']} of the run (estimate gave {accum})")
            accum = state["grad_accum"]
        print(f"[train] resumed from {resume_from} at step {state['step']}")

    def progress():
        """Counters attached to every metrics row (for plotting against tokens / time)."""
        return {"loss_tokens_total": state["loss_tokens_total"],
                "epoch": round(state["epoch"] + state["batch_in_epoch"] / batches_per_epoch, 4),
                "elapsed_s": round(state["elapsed_s"], 1)}

    def run_eval(mc: int, tag: str = "eval"):
        """Evaluate on the validation batches, log and print the metrics, return them.

        Args:
            mc: Monte-Carlo samples per batch (LLaDA's bound; ignored by LLaMA).
            tag: metrics file to write ("eval" or "final_eval").
        """
        model.eval()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            m = objective.evaluate(model, val_iter(), ocfg, lm.mask_id, mc, seed=cfg["seed"])
        model.train()
        logger.log(tag, state["step"], {**m, **progress()})
        print(f"[{tag}] step {state['step']}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
        return m

    def save(folder: Path, with_state: bool):
        """Save the trained weights to ``folder`` (+ optimizer / schedule / loop state if ``with_state``)."""
        save_trainable(model, folder, method)
        if with_state:
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state,
                        "rng": _get_rng()}, folder / "training_state.pt")

    print(f"[train] {len(lengths):,} train rows, {total_steps} optimizer steps of "
          f"{mb}x{accum} sequences (~{total_steps * accum / batches_per_epoch:.2f} epochs), run dir {run_dir}")
    if tcfg["eval_at_start"] and state["step"] == 0:
        run_eval(tcfg["eval_mc_samples"])

    model.train()
    window, t0, micro, steps_in_window = [], time.time(), 0, 0
    last = time.time()
    while state["step"] < total_steps:
        epoch_batches = length_grouped_batches(lengths, mb, cfg["seed"] + state["epoch"])
        todo = epoch_batches[state["batch_in_epoch"]:]
        loader = DataLoader(train_ds, batch_sampler=todo, collate_fn=collate,
                            num_workers=tcfg["num_workers"], pin_memory=True,
                            # own generator: creating an iterator must not consume the global RNG,
                            # otherwise a resumed run's masks / dropout would be shifted
                            generator=torch.Generator().manual_seed(cfg["seed"] + state["epoch"]))
        for batch in loader:
            batch = _to(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, stats = objective.compute_loss(model, batch, ocfg, lm.mask_id)
            (loss / accum).backward()
            window.append({"loss": loss.item(), **stats})
            state["loss_tokens_total"] += stats["loss_tokens"]
            state["target_tokens_total"] += stats["tokens"]
            micro += 1
            state["batch_in_epoch"] += 1
            if micro % accum:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], tcfg["max_grad_norm"])
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
            step = state["step"]
            now = time.time(); state["elapsed_s"] += now - last; last = now
            steps_in_window += 1

            if step % tcfg["log_every"] == 0 or step == total_steps:
                dt = time.time() - t0
                counts = ("tokens", "loss_tokens")
                m = {k: float(np.mean([w[k] for w in window])) for k in window[0] if k not in counts}
                m.update(lr=scheduler.get_last_lr()[0], grad_norm=float(grad_norm),
                         tokens_per_s=sum(w["tokens"] for w in window) / dt,
                         loss_tokens=sum(w["loss_tokens"] for w in window) / steps_in_window,
                         target_tokens_total=state["target_tokens_total"], **progress())
                if device.type == "cuda":
                    m["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                logger.log("train", step, m)
                print(f"[train] step {step}/{total_steps} loss {m['loss']:.4f} acc {m['acc']:.3f} "
                      f"lr {m['lr']:.2e} gnorm {m['grad_norm']:.2f} {m['tokens_per_s']:.0f} tok/s "
                      f"loss tokens {m['loss_tokens']:.0f}/update, {state['loss_tokens_total']:,} total")
                window, t0, steps_in_window = [], time.time(), 0

            if step % tcfg["eval_every"] == 0 or step == total_steps:
                m = run_eval(tcfg["eval_mc_samples"])
                if m[primary] < state["best_nll"]:
                    state["best_nll"] = m[primary]
                    save(run_dir / "best", with_state=False)

            if step % tcfg["save_every"] == 0:
                save(run_dir / "checkpoints" / f"step_{step:06d}", with_state=True)
                for old in _checkpoints(run_dir)[:-tcfg["keep_last_checkpoints"]]:
                    shutil.rmtree(old)

            if step >= total_steps:
                break
        else:  # loader exhausted -> next epoch
            state["epoch"] += 1
            state["batch_in_epoch"] = 0

    save(run_dir / "final", with_state=False)
    run_eval(tcfg["final_eval_mc_samples"], tag="final_eval")
    logger.close()
    print(f"[train] done. Final weights: {run_dir / 'final'}")
    return run_dir
