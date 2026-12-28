"""Match LLaDA's expected number of loss tokens to the autoregressive baseline's.

Why
---
On the same batch, the autoregressive baseline gets a loss on *every* target
token, while LLaDA only gets a loss on the targets it masked in that draw (on
average about half of them, since t ~ U[eps, 1]). With identical batch sizes
LLaDA therefore learns from roughly half as many token predictions per update.

``training.match_arm_token_count = true`` compensates by giving LLaDA a larger
gradient accumulation, so that each optimizer update contains (in expectation)
as many loss tokens as the baseline's update:

    factor     = E[baseline loss tokens per micro-batch] / E[LLaDA loss tokens per micro-batch]
    grad_accum = round(grad_accum_steps * factor)

The number of optimizer steps, the LR schedule and every step-based setting
stay those of the baseline; LLaDA simply sees more sequences per update (and
so passes over the data about ``factor`` times, each time with fresh masks).

How the factor is estimated
---------------------------
Empirically and without assumptions about the masking: real training
micro-batches (same length grouping and batch size as training) are passed
through each objective's ``loss_positions(batch, ocfg, mask_id, generator)``,
which returns the positions that would receive a loss. For LLaDA that function
runs the *training* noise process itself (``mlops.encoders.diffusion_rtl.objective.corrupt``),
so any new t-sampling or masking algorithm is measured automatically. No model
is needed; this takes a few seconds on the CPU.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from mlops.data import length_grouped_batches


def estimate_loss_token_factor(objective, reference, train_ds, collate, ocfg: dict, mask_id,
                               micro_batch_size: int, seed: int, num_batches: int = 512,
                               draws: int = 8) -> dict:
    """Estimate how many more micro-batches ``objective`` needs to match ``reference``'s loss tokens.

    Args:
        objective: the trained family's objective module (e.g. ``mlops.encoders.diffusion_rtl.objective``).
        reference: the baseline's objective module (``mlops.encoders.causal_lm.objective``).
        train_ds: tokenized training dataset (with a ``length`` column).
        collate: the training ``Collator``.
        ocfg: the ``objective`` config section.
        mask_id: the [MASK] id (None for causal models).
        micro_batch_size: sequences per micro-batch (matters for stratified t).
        seed: random seed (the estimate is reproducible).
        num_batches: number of training micro-batches sampled (all if fewer exist).
        draws: random noise draws per micro-batch.

    Returns:
        ``{"factor", "factor_se", "loss_tokens_per_batch", "reference_tokens_per_batch",
        "batches", "draws"}`` where ``factor`` = reference / objective loss tokens
        (>= 1 means the objective sees fewer tokens) and ``factor_se`` is its
        standard error (delta method over micro-batches).

    Used by: ``mlops.training.trainer.train`` when ``training.match_arm_token_count`` is on.
    """
    batches = length_grouped_batches(train_ds["length"], micro_batch_size, seed)
    rng = np.random.default_rng(seed)
    if len(batches) > num_batches:
        batches = [batches[i] for i in rng.choice(len(batches), num_batches, replace=False)]
    g = torch.Generator().manual_seed(seed)
    own, ref = [], []                                       # per micro-batch: mean own loss tokens, ref tokens
    for batch in DataLoader(train_ds, batch_sampler=batches, collate_fn=collate,
                            generator=torch.Generator().manual_seed(seed)):
        ref.append(float(reference.loss_positions(batch, ocfg, mask_id, g).sum()))
        own.append(float(np.mean([objective.loss_positions(batch, ocfg, mask_id, g).sum().item()
                                  for _ in range(draws)])))
    own, ref = np.array(own), np.array(ref)
    factor = ref.sum() / max(own.sum(), 1e-9)
    # ratio-of-means standard error: var(ref - factor * own) / (n * mean(own)^2)
    n = len(own)
    se = float(np.std(ref - factor * own, ddof=1) / (math.sqrt(n) * own.mean())) if n > 1 else float("nan")
    return {"factor": float(factor), "factor_se": se, "loss_tokens_per_batch": float(own.mean()),
            "reference_tokens_per_batch": float(ref.mean()), "batches": n, "draws": draws}


def matched_grad_accum(grad_accum_steps: int, factor: float) -> int:
    """Grad accumulation that gives ``factor`` times the micro-batches per update, at least 1."""
    return max(1, round(grad_accum_steps * factor))
