"""Loss logits only where they are needed: the output layer applied to the target positions, in chunks.

A forward pass normally projects every position onto the vocabulary: B x T x V logits (V = 126k-152k), in
float32 several GB for one 2k-token sequence, kept for the backward pass. The losses need them only at their
target positions (the masked tokens of a diffusion model, the response tokens of a causal LM). With
``objective.loss_chunk_tokens`` set, the output layer is bypassed during the forward pass (the model returns
its final hidden states), and the layer is applied to the target positions only, ``loss_chunk_tokens`` rows
at a time, each chunk recomputed in the backward pass (activation checkpointing), so at most one chunk of
logits exists at a time. The values are the same as from the full logits.

This assumes the model's logits are exactly ``output_layer(final hidden states)`` - true for LLaMA, Qwen2 and
Dream, but a model may scale or post-process them. ``verify`` therefore compares both paths once on a real
batch before training (``mlops/training/trainer.py``) and stops on any difference.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def output_layer(model) -> nn.Linear | None:
    """The model's output layer if it is a plain ``nn.Linear`` (else None: chunking is not possible)."""
    try:
        head = model.get_output_embeddings()
    except (AttributeError, NotImplementedError):
        return None
    return head if isinstance(head, nn.Linear) else None


@contextmanager
def hidden_instead_of_logits(model):
    """Within the block the model returns its final hidden states where it would return logits."""
    head = output_layer(model)
    if head is None:
        raise RuntimeError("the model has no plain linear output layer; set objective.loss_chunk_tokens=null")
    original = head.forward
    head.forward = lambda x: x
    try:
        yield head
    finally:
        head.forward = original


def _chunk(head_weight, head_bias, h, y):
    logits = F.linear(h, head_weight, head_bias).float()
    return F.cross_entropy(logits, y, reduction="none"), logits.argmax(-1) == y


def target_ce(model, input_ids, attention_mask, select, targets, chunk: int):
    """Cross-entropy and correctness at the selected positions, computing logits only there.

    Args:
        model: the language model (possibly PEFT-wrapped).
        input_ids, attention_mask: the model input.
        select: [B, T] bool, the positions whose logits predict ``targets`` (in the order of ``h[select]``).
        targets: [N] token ids, N = select.sum().
        chunk: rows of logits computed at a time.

    Returns:
        ``(ce [N] float32, correct [N] bool)``.
    """
    from .model import forward_logits
    with hidden_instead_of_logits(model) as head:
        h = forward_logits(model, input_ids, attention_mask)
    if h.shape[-1] != head.in_features:
        raise RuntimeError(f"the model returned {h.shape[-1]}-wide outputs with its output layer bypassed, not its "
                           f"{head.in_features}-wide hidden states; set objective.loss_chunk_tokens=null")
    h = h[select]
    ce, ok = [], []
    for i in range(0, h.shape[0], chunk):
        hc, yc = h[i:i + chunk], targets[i:i + chunk]
        if torch.is_grad_enabled():
            c, k = checkpoint(_chunk, head.weight, head.bias, hc, yc, use_reentrant=False)
        else:
            c, k = _chunk(head.weight, head.bias, hc, yc)
        ce.append(c)
        ok.append(k)
    if not ce:
        return torch.zeros(0, device=h.device), torch.zeros(0, dtype=torch.bool, device=h.device)
    return torch.cat(ce), torch.cat(ok)


@torch.no_grad()
def verify(model, input_ids, attention_mask, select, targets, logits_select, chunk: int) -> float:
    """Largest difference between the chunked cross-entropy and the one from the full logits (one batch).

    ``logits_select``: function ``logits -> [N, V]`` logits at the target positions (the objective's own).
    """
    from .model import forward_logits
    full = F.cross_entropy(logits_select(forward_logits(model, input_ids, attention_mask)).float(), targets,
                           reduction="none")
    part, _ = target_ce(model, input_ids, attention_mask, select, targets, chunk)
    return (full - part).abs().max().item() if full.numel() else 0.0
