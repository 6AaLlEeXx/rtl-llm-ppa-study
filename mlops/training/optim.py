"""Optimiser and learning-rate schedule."""
from __future__ import annotations

import math

import torch


def lr_factor(step: int, total: int, tcfg: dict) -> float:
    """Learning-rate multiplier at a given optimizer step (for ``LambdaLR``).

    Linear warmup over ``warmup_steps``, then:
    * "wsd" (Warmup-Stable-Decay, as for LLaDA): constant until the last
      ``decay_fraction`` of training, then linear decay to ``min_lr_ratio``;
    * "cosine": cosine decay to ``min_lr_ratio``;
    * "constant": 1.0.

    Args:
        step: current optimizer step (0-based).
        total: total optimizer steps of the run.
        tcfg: the ``training`` config section.

    Returns:
        The factor that multiplies ``training.lr``.
    """
    warm = tcfg["warmup_steps"]
    if step < warm:
        return (step + 1) / warm
    lo = tcfg["min_lr_ratio"]
    if tcfg["schedule"] == "wsd":
        decay_start = max(int(total * (1 - tcfg["decay_fraction"])), warm)   # never decay during warmup
        if step < decay_start:
            return 1.0
        return 1.0 - (1.0 - lo) * (step - decay_start) / max(1, total - decay_start)
    if tcfg["schedule"] == "cosine":
        p = (step - warm) / max(1, total - warm)
        return lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return 1.0  # constant


def build_optimizer(model, tcfg: dict):
    """AdamW over the trainable parameters, without weight decay on 1-D tensors.

    Args:
        model: the training model (only ``requires_grad`` parameters are used).
        tcfg: the ``training`` section: ``lr``, ``betas``, ``weight_decay`` and
            ``optimizer`` ("adamw" fused on GPU, or bitsandbytes "adamw_8bit" /
            "paged_adamw_8bit" to save optimizer memory).

    Returns:
        The optimizer. Norm weights and biases (1-D) get no weight decay.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": tcfg["weight_decay"]},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    kw = dict(lr=tcfg["lr"], betas=tuple(tcfg["betas"]))
    if tcfg["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, fused=torch.cuda.is_available(), **kw)
    import bitsandbytes as bnb
    cls = {"adamw_8bit": bnb.optim.AdamW8bit, "paged_adamw_8bit": bnb.optim.PagedAdamW8bit}[tcfg["optimizer"]]
    return cls(groups, **kw)
