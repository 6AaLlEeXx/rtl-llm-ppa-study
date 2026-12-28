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

Complementary masks (``objective.complementary_masks`` in training, ``objective.eval_masks =
"complementary"`` in evaluation): every sequence is used twice, with a mask M and with its complement,
so each target token is predicted exactly once per pair. Both members are unbiased estimates of the
same bound:

* exact: l ~ U{0..L} masked tokens with weight (L+1)/l; the complement then has L-l ~ U{0..L} with
  weight (L+1)/(L-l) (an empty mask contributes 0). E = sum_l f(l)/l, the bound of Eq. 6.
* bernoulli: t ~ U[eps, 1-eps], weights 1/t and 1/(1-t); the complement of a Bernoulli(t) mask is a
  Bernoulli(1-t) mask.

Interface shared with ``mlops/encoders/causal_lm/objective.py``: ``PRIMARY_METRIC``,
``compute_loss(model, batch, ocfg, mask_id)``, ``loss_positions(...)``, ``evaluate(...)`` and its two
halves ``eval_sums`` (additive, so groups such as categories can be combined exactly) and ``metrics``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from mlops.loading import forward_logits
from mlops.loading.head import target_ce, verify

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


def complementary_pair(input_ids, maskable, t, mask_id: int, masking: str, generator=None):
    """A mask and its complement for every row (see the module docstring).

    Args:
        input_ids, maskable: [B, T] as in ``forward_process``.
        t: [B] numbers in [0, 1): the first mask's ratio (exact: l = floor(t (L+1)) of L targets;
            bernoulli: probability t, which must lie in (0, 1)).
        mask_id, masking, generator: as in ``forward_process``.

    Returns:
        ``(noisy, masked, weight)`` for the mask and ``(noisy, masked, weight)`` for its complement.
    """
    B, T = input_ids.shape
    u = torch.rand(B, T, device=input_ids.device, generator=generator)
    if masking == "exact":
        L = maskable.sum(1)
        l = torch.minimum(torch.floor(t * (L + 1)).long(), L)        # U{0..L}
        rank = u.masked_fill(~maskable, 2.0).argsort(1).argsort(1)
        first = maskable & (rank < l[:, None])
        w = [((L + 1).float() / l.clamp(min=1).float())[:, None].expand(B, T),
             ((L + 1).float() / (L - l).clamp(min=1).float())[:, None].expand(B, T)]
    elif masking == "bernoulli":
        first = maskable & (u < t[:, None])
        w = [(1.0 / t)[:, None].expand(B, T), (1.0 / (1 - t))[:, None].expand(B, T)]
    else:
        raise ValueError(f"Unknown masking {masking!r}")
    out = []
    for masked, weight in ((first, w[0]), (maskable & ~first, w[1])):
        out.append((torch.where(masked, torch.full_like(input_ids, mask_id), input_ids), masked, weight))
    return out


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
        ``(noisy_ids, masked, weight)`` as returned by ``forward_process``; with
        ``ocfg["complementary_masks"]`` [2B, T]: the B masked rows, then their B complements.
    """
    ids, maskable = batch["input_ids"], batch["maskable"]
    if ocfg.get("complementary_masks"):                               # both copies, stacked: [2B, T]
        eps = ocfg["eps"] if ocfg["masking"] == "bernoulli" else 0.0
        t = sample_t(ids.shape[0], 0.0, ocfg["t_sampling"] == "stratified", ids.device, generator)
        t = eps + (1 - 2 * eps) * t                                   # [eps, 1-eps]: symmetric under 1-t
        a, b = complementary_pair(ids, maskable, t, mask_id, ocfg["masking"], generator)
        return tuple(torch.cat([x, y]) for x, y in zip(a, b))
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
        over sequences (LLaDA's SFT normalisation; with complementary masks over both copies).
        ``stats`` has ``acc``
        (top-1 accuracy on masked tokens), ``mask_ratio``, ``tokens`` (target
        tokens in the batch) and ``loss_tokens`` (masked tokens, i.e. the tokens
        that actually received a loss).

    Used by: the training loop.
    """
    noisy, masked, weight = corrupt(batch, ocfg, mask_id, generator)
    reps = noisy.shape[0] // batch["input_ids"].shape[0]             # 2 with complementary masks
    ids, maskable = batch["input_ids"].repeat(reps, 1), batch["maskable"].repeat(reps, 1)
    att = batch.get("attention_mask")

    att = att.repeat(reps, 1) if att is not None else None
    if ocfg.get("loss_chunk_tokens"):                                 # logits only at the masked tokens (head.py)
        ce, correct = target_ce(model, noisy, att, masked, ids[masked], ocfg["loss_chunk_tokens"])
    else:
        logits = forward_logits(model, noisy, att)
        ce = F.cross_entropy(logits[masked].float(), ids[masked], reduction="none")   # only masked tokens
        correct = logits[masked].argmax(-1) == ids[masked]

    L = maskable.sum(1).clamp(min=1).float()
    row = masked.nonzero()[:, 0]
    per_row = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row, ce * weight[masked])
    loss = (per_row / L).mean()

    with torch.no_grad():
        acc = correct.float().mean() if masked.any() else torch.tensor(0.0)
        n_masked = int(masked.sum().item())
        stats = {"acc": acc.item(), "mask_ratio": n_masked / maskable.sum().clamp(min=1).item(),
                 "tokens": int(batch["maskable"].sum().item()), "loss_tokens": n_masked}
    return loss, stats


def check_chunked_loss(model, batch, ocfg: dict, mask_id: int) -> float:
    """Largest cross-entropy difference between ``loss_chunk_tokens`` and the full logits on one batch."""
    g = torch.Generator(device=batch["input_ids"].device).manual_seed(0)
    noisy, masked, _ = corrupt(batch, {**ocfg, "complementary_masks": False}, mask_id, g)
    ids = batch["input_ids"]
    return verify(model, noisy, batch.get("attention_mask"), masked, ids[masked], lambda lg: lg[masked],
                  ocfg["loss_chunk_tokens"])


@torch.no_grad()
def evaluate(model, batches, ocfg: dict, mask_id: int, mc_samples: int, seed: int = 0, n_buckets: int = 5):
    """Validation metrics with a fixed random seed (comparable across steps).

    * ``nll_bound``: per-token upper bound on -log p, estimated with ``mc_samples``
      draws (forward passes) per batch: the lower-variance "exact l" estimator (paper Eq. 6) with the mask
      ratios stratified across draws, or, with ``ocfg["eval_masks"] = "complementary"``, ``mc_samples / 2``
      complementary pairs. For ``loss_scope = response`` it is the conditional bound -log p(response | prompt).
    * ``ppl_bound = exp(nll_bound)``: an upper bound on true perplexity.
    * ``acc``: top-1 accuracy on masked tokens.
    * ``ce_t0..ce_t4``: mean cross-entropy of masked tokens per mask-ratio bucket
      (0-20 %, ..., 80-100 %), i.e. denoising quality at low vs. high noise.

    Args:
        model: the LLaDA model (eval mode).
        batches: iterable of collator outputs already on the device.
        ocfg: the ``objective`` section (uses ``eps``, ``eval_masks``).
        mask_id: id of the [MASK] token.
        mc_samples: Monte-Carlo draws per batch (more = less noisy, slower).
        seed: seed of the evaluation masks.
        n_buckets: number of mask-ratio buckets for ``ce_t*``.

    Returns:
        Dict of the metrics above.
    """
    g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    return metrics(eval_sums(model, batches, ocfg, mask_id, mc_samples, g, n_buckets))


@torch.no_grad()
def eval_sums(model, batches, ocfg: dict, mask_id: int, mc_samples: int, g, n_buckets: int = 5) -> dict:
    """Additive totals of ``evaluate`` (sums over tokens), so that groups can be combined exactly.

    Args: as ``evaluate``, with the generator ``g`` in place of a seed (shared across groups).

    Returns:
        ``{"nll", "tokens", "correct", "masked", "bucket_ce", "bucket_n"}``.
    """
    complementary = ocfg.get("eval_masks", "independent") == "complementary"
    if complementary and mc_samples % 2:
        raise ValueError(f"eval_masks = complementary needs an even number of Monte-Carlo samples (forward "
                         f"passes: pairs x 2), got {mc_samples}")
    tot_nll = tot_tok = correct = n_masked = 0.0
    b_ce = torch.zeros(n_buckets, dtype=torch.float64)
    b_n = torch.zeros(n_buckets, dtype=torch.float64)
    for batch in batches:
        ids, maskable = batch["input_ids"], batch["maskable"]
        B = ids.shape[0]
        L = maskable.sum(1).clamp(min=1).float()
        nll = torch.zeros(B, device=ids.device)
        draws = []
        if complementary:
            pairs = mc_samples // 2
            for j in range(pairs):                                    # stratified over the pairs
                t = (j + torch.rand(B, device=ids.device, generator=g)) / pairs
                if ocfg.get("masking") == "bernoulli":
                    t = ocfg["eps"] + (1 - 2 * ocfg["eps"]) * t
                draws += complementary_pair(ids, maskable, t, mask_id, "exact" if ocfg.get("masking") != "bernoulli"
                                            else "bernoulli", g)
        else:
            for j in range(mc_samples):
                # stratify t across the MC draws of each row, random offset per row
                t = ((j + torch.rand(B, device=ids.device, generator=g)) / mc_samples).clamp(min=ocfg["eps"])
                draws.append((t,) + forward_process(ids, maskable, t, mask_id, "exact", g))
        for draw in draws:
            if complementary:
                noisy, masked, weight = draw
                ratio = masked.sum(1).float() / L                     # bucket by the actual mask ratio
            else:
                ratio, noisy, masked, weight = draw
            if not masked.any():
                continue
            logits = forward_logits(model, noisy, batch.get("attention_mask"))
            ce = F.cross_entropy(logits[masked].float(), ids[masked], reduction="none")
            row = masked.nonzero()[:, 0]
            nll.index_add_(0, row, ce * weight[masked])
            correct += (logits[masked].argmax(-1) == ids[masked]).sum().item()
            n_masked += masked.sum().item()
            bucket = (ratio[row] * n_buckets).long().clamp(max=n_buckets - 1).cpu()
            b_ce.index_add_(0, bucket, ce.double().cpu())
            b_n.index_add_(0, bucket, torch.ones_like(bucket, dtype=torch.float64))
        tot_nll += (nll / mc_samples).sum().item()
        tot_tok += L.sum().item()
    return {"nll": tot_nll, "tokens": tot_tok, "correct": correct, "masked": n_masked,
            "bucket_ce": b_ce, "bucket_n": b_n}


def metrics(sums: dict) -> dict:
    """The metrics of ``evaluate`` from (possibly combined) ``eval_sums``."""
    nll_tok = sums["nll"] / max(sums["tokens"], 1)
    out = {"nll_bound": nll_tok, "ppl_bound": math.exp(min(nll_tok, 50)), "acc": sums["correct"] / max(sums["masked"], 1)}
    b_ce, b_n = sums["bucket_ce"], sums["bucket_n"]
    out.update({f"ce_t{k}": (b_ce[k] / b_n[k]).item() for k in range(len(b_n)) if b_n[k] > 0})
    return out


def combine(parts: list[dict]) -> dict:
    """Sum several ``eval_sums`` results."""
    return {k: sum(p[k] for p in parts) for k in parts[0]}
