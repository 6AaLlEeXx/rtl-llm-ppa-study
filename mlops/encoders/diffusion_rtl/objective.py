"""Masked-diffusion (LLaDA) training objective and likelihood-bound evaluation.

Training objective
------------------
For a clean sequence x0 with L target tokens, the forward process masks each
target token with probability t ~ U[0, 1]; the network predicts every masked
token at once and is trained with

    L(theta) = - E_{t, x_t} [ (1/t) * sum_i 1[x_t^i = M] log p(x0^i | x_t) ]      (LLaDA Eq. 3 / 5)

which upper-bounds the negative log-likelihood. We report it per token
(divided by L) so values are comparable across sequence lengths and with the
autoregressive baseline.

Variance reduction (both unbiased):
* ``t_sampling = "stratified"``: the B values of t in a micro-batch are
  (u + i) / B for one shared u, i.e. low-discrepancy instead of i.i.d.
* ``masking = "exact"``: mask exactly l = ceil(t L) tokens with weight L / l
  (Eq. 6 / 14) instead of independent Bernoulli(t) masking with weight 1 / t.

Interface shared with ``mlops/encoders/causal_lm/objective.py``: ``PRIMARY_METRIC``,
``compute_loss(model, batch, ocfg, mask_id)``, ``loss_positions(...)`` and ``evaluate(...)``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mlops.loading import forward_logits

PRIMARY_METRIC = "nll_bound"


def sample_t(batch_size: int, eps: float, stratified: bool, device, generator=None) -> torch.Tensor:
    """Sample one mask ratio t per sequence.

    Args:
        batch_size: number of sequences.
        eps: minimum ratio; t is mapped to [eps, 1] so the 1/t weight stays bounded.
        stratified: True gives evenly spaced values (u + i) / B with one shared
            random u, in random order (lower-variance, still unbiased);
            False gives i.i.d. uniform values.
        device: torch device.
        generator: optional ``torch.Generator`` for reproducibility.

    Returns:
        [B] tensor of mask ratios.
    """
    if stratified:
        u = torch.rand(1, device=device, generator=generator)
        t = (u + torch.arange(batch_size, device=device)) / batch_size
        t = t[torch.randperm(batch_size, device=device, generator=generator)]
    else:
        t = torch.rand(batch_size, device=device, generator=generator)
    return (1 - eps) * t + eps


def forward_process(input_ids, maskable, t, mask_id: int, masking: str, generator=None):
    """Corrupt a batch: replace a t-fraction of the target tokens by [MASK].

    Args:
        input_ids: [B, T] clean token ids.
        maskable: [B, T] bool, which positions may be masked (the targets).
        t: [B] mask ratios (from ``sample_t``).
        mask_id: id of the [MASK] token.
        masking: "bernoulli" masks each target independently with probability t
            (weight 1/t, LLaDA Eq. 3); "exact" masks exactly l = ceil(t*L) of the
            L targets (weight L/l, Eq. 6) - lower variance.
        generator: optional ``torch.Generator``.

    Returns:
        ``(noisy_ids, masked, weight)``: [B, T] ids with [MASK] inserted, [B, T]
        bool of masked positions, and [B, T] per-token ELBO weights (1/t or L/l).
    """
    B, T = input_ids.shape
    L = maskable.sum(1).clamp(min=1)                                  # target tokens per row
    u = torch.rand(B, T, device=input_ids.device, generator=generator)
    if masking == "bernoulli":
        masked = maskable & (u < t[:, None])
        weight = (1.0 / t)[:, None].expand(B, T)
    elif masking == "exact":
        l = torch.ceil(t * L).clamp(min=1)                            # exactly l masked tokens
        u = u.masked_fill(~maskable, 2.0)                             # never pick non-targets
        rank = u.argsort(1).argsort(1)                                # random rank of each position
        masked = maskable & (rank < l[:, None])
        weight = (L / l)[:, None].expand(B, T)
    else:
        raise ValueError(f"Unknown masking {masking!r}")
    noisy = torch.where(masked, torch.full_like(input_ids, mask_id), input_ids)
    return noisy, masked, weight


def corrupt(batch, ocfg: dict, mask_id: int, generator=None):
    """Draw the training noise for a micro-batch: mask ratios t, then the masked copy.

    This is the single place where the training-time masking is decided, so
    ``compute_loss`` and ``loss_positions`` (used to match the baseline's token
    count) always agree, whatever ``sample_t`` / ``forward_process`` do.

    Args:
        batch: collator output (``input_ids``, ``maskable``).
        ocfg: the ``objective`` section (``masking``, ``t_sampling``, ``eps``).
        mask_id: id of the [MASK] token.
        generator: optional ``torch.Generator``.

    Returns:
        ``(noisy_ids, masked, weight)`` as returned by ``forward_process``.
    """
    ids, maskable = batch["input_ids"], batch["maskable"]
    t = sample_t(ids.shape[0], ocfg["eps"], ocfg["t_sampling"] == "stratified", ids.device, generator)
    return forward_process(ids, maskable, t, mask_id, ocfg["masking"], generator)


def loss_positions(batch, ocfg: dict, mask_id: int, generator=None) -> torch.Tensor:
    """Which tokens get a loss in one training draw (here: the masked targets).

    No model is needed. The trainer samples this on training batches to
    estimate how many loss tokens LLaDA gets per sequence on average, compared
    with the autoregressive baseline (``training.match_arm_token_count``).

    Args:
        batch, ocfg, mask_id, generator: as in ``corrupt``.

    Returns:
        [B, T] bool tensor of positions that contribute to the loss.
    """
    return corrupt(batch, ocfg, mask_id, generator)[1]


def compute_loss(model, batch, ocfg: dict, mask_id: int, generator=None):
    """One Monte-Carlo estimate of the per-token masked-diffusion loss for a micro-batch.

    Args:
        model: the LLaDA model.
        batch: collator output (``input_ids``, ``maskable``, ``attention_mask``).
        ocfg: the ``objective`` section (``masking``, ``t_sampling``, ``eps``).
        mask_id: id of the [MASK] token.
        generator: optional ``torch.Generator``.

    Returns:
        ``(loss, stats)``. ``loss`` is the ELBO weighted cross-entropy of the
        masked tokens, divided by each sequence's number of targets and averaged
        over sequences (LLaDA's SFT normalisation). ``stats`` has ``acc``
        (top-1 accuracy on masked tokens), ``mask_ratio``, ``tokens`` (target
        tokens in the batch) and ``loss_tokens`` (masked tokens, i.e. the tokens
        that actually received a loss).

    Used by: the training loop.
    """
    ids, maskable = batch["input_ids"], batch["maskable"]
    noisy, masked, weight = corrupt(batch, ocfg, mask_id, generator)

    logits = forward_logits(model, noisy, batch.get("attention_mask"))
    ce = F.cross_entropy(logits[masked].float(), ids[masked], reduction="none")   # only masked tokens

    L = maskable.sum(1).clamp(min=1).float()
    row = masked.nonzero()[:, 0]
    per_row = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row, ce * weight[masked])
    loss = (per_row / L).mean()

    with torch.no_grad():
        acc = (logits[masked].argmax(-1) == ids[masked]).float().mean() if masked.any() else torch.tensor(0.0)
        n_masked = int(masked.sum().item())
        stats = {"acc": acc.item(), "mask_ratio": n_masked / maskable.sum().clamp(min=1).item(),
                 "tokens": int(maskable.sum().item()), "loss_tokens": n_masked}
    return loss, stats


@torch.no_grad()
def evaluate(model, batches, ocfg: dict, mask_id: int, mc_samples: int, seed: int = 0, n_buckets: int = 5):
    """Validation metrics with a fixed random seed (comparable across steps).

    * ``nll_bound``: per-token upper bound on -log p, estimated with ``mc_samples``
      draws of the lower-variance "exact l" estimator (paper Eq. 6), with the
      mask ratios stratified across draws. For ``loss_scope = response`` it is
      the conditional bound -log p(response | prompt).
    * ``ppl_bound = exp(nll_bound)``: an upper bound on true perplexity.
    * ``acc``: top-1 accuracy on masked tokens.
    * ``ce_t0..ce_t4``: mean cross-entropy of masked tokens per mask-ratio bucket
      (0-20 %, ..., 80-100 %), i.e. denoising quality at low vs. high noise.

    Args:
        model: the LLaDA model (eval mode).
        batches: iterable of collator outputs already on the device.
        ocfg: the ``objective`` section (uses ``eps``).
        mask_id: id of the [MASK] token.
        mc_samples: Monte-Carlo draws per batch (more = less noisy, slower).
        seed: seed of the evaluation masks.
        n_buckets: number of mask-ratio buckets for ``ce_t*``.

    Returns:
        Dict of the metrics above.
    """
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    tot_nll = tot_tok = correct = n_masked = 0.0
    b_ce = torch.zeros(n_buckets, dtype=torch.float64)
    b_n = torch.zeros(n_buckets, dtype=torch.float64)
    for batch in batches:
        ids, maskable = batch["input_ids"], batch["maskable"]
        B = ids.shape[0]
        L = maskable.sum(1).clamp(min=1).float()
        nll = torch.zeros(B, device=ids.device)
        for j in range(mc_samples):
            # stratify t across the MC draws of each row, random offset per row
            t = ((j + torch.rand(B, device=ids.device, generator=g)) / mc_samples).clamp(min=ocfg["eps"])
            noisy, masked, weight = forward_process(ids, maskable, t, mask_id, "exact", g)
            logits = forward_logits(model, noisy, batch.get("attention_mask"))
            ce = F.cross_entropy(logits[masked].float(), ids[masked], reduction="none")
            row = masked.nonzero()[:, 0]
            nll.index_add_(0, row, ce * weight[masked])
            correct += (logits[masked].argmax(-1) == ids[masked]).sum().item()
            n_masked += masked.sum().item()
            bucket = (t[row] * n_buckets).long().clamp(max=n_buckets - 1).cpu()
            b_ce.index_add_(0, bucket, ce.double().cpu())
            b_n.index_add_(0, bucket, torch.ones_like(bucket, dtype=torch.float64))
        tot_nll += (nll / mc_samples).sum().item()
        tot_tok += L.sum().item()
    nll_tok = tot_nll / max(tot_tok, 1)
    out = {"nll_bound": nll_tok, "ppl_bound": math.exp(min(nll_tok, 50)), "acc": correct / max(n_masked, 1)}
    out.update({f"ce_t{k}": (b_ce[k] / b_n[k]).item() for k in range(n_buckets) if b_n[k] > 0})
    return out
