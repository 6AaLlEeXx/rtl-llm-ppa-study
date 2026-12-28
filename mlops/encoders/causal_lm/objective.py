"""Autoregressive (next-token) objective for causal LMs (the LLaMA baseline).

Same interface as ``mlops/encoders/diffusion_rtl/objective.py`` so the training loop does not care which
family it trains. Matched to the diffusion objective as closely as possible:

* the *target tokens* are identical (``batch["maskable"]``, set by
  ``objective.loss_scope``): LLaDA reconstructs them from a masked copy, the
  baseline predicts each of them from its left context;
* the loss is normalised the same way: mean over each sequence's target
  tokens, then mean over sequences.

``nll``/``ppl`` here are exact; LLaDA reports upper bounds (``nll_bound``,
``ppl_bound``). A LLaDA bound below the baseline's exact value therefore means
LLaDA's true likelihood is better still.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mlops.loading import forward_logits
from mlops.loading.head import target_ce, verify

PRIMARY_METRIC = "nll"


def _token_nll(model, batch):
    """Next-token negative log-likelihood of every target token.

    Position i predicts token i+1; a token contributes only if it is a target
    (``maskable``).

    Args:
        model: the causal LM.
        batch: collator output.

    Returns:
        ``(nll, targets, logits)``: [B, T-1] NLL (zero for non-targets), [B, T-1]
        bool target mask, and [B, T-1, vocab] logits.
    """
    ids, maskable = batch["input_ids"], batch["maskable"]
    logits = forward_logits(model, ids, batch.get("attention_mask"))[:, :-1]   # position i predicts token i+1
    targets = maskable[:, 1:]
    nll = F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")
    return nll * targets, targets, logits


def loss_positions(batch, ocfg: dict = None, mask_id=None, generator=None) -> torch.Tensor:
    """Which tokens get a loss: every target token (no randomness, no model needed).

    Args:
        batch: collator output (uses ``maskable``).
        ocfg, mask_id, generator: unused; same signature as LLaDA's.

    Returns:
        [B, T-1] bool tensor; entry i is the target token i+1 predicted from position i.
        Used as the reference count by ``training.match_arm_token_count``.
    """
    return batch["maskable"][:, 1:]


def _chunked(model, batch, chunk: int):
    """``_token_nll`` with logits computed only at the positions that predict a target (head.py)."""
    ids, maskable = batch["input_ids"], batch["maskable"]
    select = torch.zeros_like(maskable)
    select[:, :-1] = maskable[:, 1:]                                  # position i predicts token i+1
    ce, correct = target_ce(model, ids, batch.get("attention_mask"), select, ids[:, 1:][maskable[:, 1:]], chunk)
    row = select.nonzero()[:, 0]
    nll = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row, ce)
    return nll, maskable[:, 1:], correct


def check_chunked_loss(model, batch, ocfg: dict, mask_id=None) -> float:
    """Largest cross-entropy difference between ``loss_chunk_tokens`` and the full logits on one batch."""
    ids, maskable = batch["input_ids"], batch["maskable"]
    select = torch.zeros_like(maskable)
    select[:, :-1] = maskable[:, 1:]
    return verify(model, ids, batch.get("attention_mask"), select, ids[:, 1:][maskable[:, 1:]],
                  lambda lg: lg[:, :-1][maskable[:, 1:]], ocfg["loss_chunk_tokens"])


def compute_loss(model, batch, ocfg: dict, mask_id=None):
    """Next-token cross-entropy on the target tokens, normalised like LLaDA's loss.

    Args:
        model: the causal LM.
        batch: collator output.
        ocfg: the ``objective`` section (unused here; same signature as LLaDA's).
        mask_id: unused (no [MASK] token); same signature as LLaDA's.

    Returns:
        ``(loss, stats)``: mean over each sequence's targets, then over
        sequences; ``stats`` has ``acc`` (next-token accuracy), ``tokens``
        (target tokens) and ``loss_tokens`` (tokens with a loss: all targets).

    Used by: the training loop.
    """
    if ocfg and ocfg.get("loss_chunk_tokens"):
        per_row, targets, correct = _chunked(model, batch, ocfg["loss_chunk_tokens"])
        L = targets.sum(1).clamp(min=1)
        loss = (per_row / L).mean()
        with torch.no_grad():
            acc = correct.float().sum() / targets.sum().clamp(min=1)
            n = int(targets.sum().item())
            return loss, {"acc": acc.item(), "tokens": n, "loss_tokens": n}
    nll, targets, logits = _token_nll(model, batch)
    L = targets.sum(1).clamp(min=1)
    loss = (nll.sum(1) / L).mean()
    with torch.no_grad():
        acc = ((logits.argmax(-1) == batch["input_ids"][:, 1:]) & targets).sum() / targets.sum().clamp(min=1)
        n = int(targets.sum().item())
        stats = {"acc": acc.item(), "tokens": n, "loss_tokens": n}
    return loss, stats


@torch.no_grad()
def evaluate(model, batches, ocfg: dict, mask_id=None, mc_samples: int = 1, seed: int = 0):
    """Exact validation metrics on the target tokens.

    Args:
        model: the causal LM (eval mode).
        batches: iterable of collator outputs on the device.
        ocfg, mask_id, mc_samples, seed: unused; same signature as LLaDA's.

    Returns:
        ``{"nll", "ppl", "acc"}``: per-token NLL, its exponential, and
        next-token accuracy. Unlike LLaDA's values these are exact, not bounds.
    """
    return metrics(eval_sums(model, batches, ocfg, mask_id, mc_samples, None))


@torch.no_grad()
def eval_sums(model, batches, ocfg: dict, mask_id=None, mc_samples: int = 1, g=None) -> dict:
    """Additive totals of ``evaluate`` (``{"nll", "tokens", "correct"}``), so groups can be combined exactly."""
    tot_nll = tot_tok = correct = 0.0
    for batch in batches:
        nll, targets, logits = _token_nll(model, batch)
        tot_nll += nll.sum().item()
        tot_tok += targets.sum().item()
        correct += ((logits.argmax(-1) == batch["input_ids"][:, 1:]) & targets).sum().item()
    return {"nll": tot_nll, "tokens": tot_tok, "correct": correct}


def metrics(sums: dict) -> dict:
    """The metrics of ``evaluate`` from (possibly combined) ``eval_sums``."""
    nll_tok = sums["nll"] / max(sums["tokens"], 1)
    return {"nll": nll_tok, "ppl": math.exp(min(nll_tok, 50)), "acc": sums["correct"] / max(sums["tokens"], 1)}


def combine(parts: list[dict]) -> dict:
    """Sum several ``eval_sums`` results."""
    return {k: sum(p[k] for p in parts) for k in parts[0]}
