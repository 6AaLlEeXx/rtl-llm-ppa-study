"""Batching: length-grouped batch order and the padding collator.

The collator marks the *target tokens* (``maskable``) - the tokens the loss is
computed on - in the same way for both model families.
"""
from __future__ import annotations

import random

import torch


def length_grouped_batches(lengths, batch_size: int, seed: int, shuffle: bool = True) -> list[list[int]]:
    """Batch indices that group rows of similar length, in random order.

    Rows are shuffled, cut into mega-batches of 64 batches, sorted by length
    inside each mega-batch, sliced into batches, and the batches are shuffled.
    This cuts padding a lot while keeping batches random.

    Args:
        lengths: token length of every row.
        batch_size: rows per batch.
        seed: shuffling seed (the trainer uses ``seed + epoch``).
        shuffle: False keeps the original order (validation).

    Returns:
        List of batches, each a list of row indices; usable as a
        ``DataLoader(batch_sampler=...)``.
    """
    idx = list(range(len(lengths)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    mega = batch_size * 64
    batches = []
    for s in range(0, len(idx), mega):
        chunk = sorted(idx[s:s + mega], key=lambda i: lengths[i])
        batches += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


class Collator:
    """Pad rows and mark the *target* tokens - the ones the loss is computed on.

    ``maskable`` (named after the diffusion case) depends on ``objective.loss_scope``:
      * ``full``     - every real token except BOS (pre-training style; LLaDA Eq. 3);
      * ``response`` - only response tokens (SFT style; LLaDA Eq. 5).
    LLaDA may mask exactly these tokens; the autoregressive baseline predicts
    exactly these tokens from their prefix - the same targets for both.

    With ``pad_policy == "eos"`` padding is EOS, is attended to, and counts as
    response (the LLaDA SFT recipe). With ``"attention_mask"`` padding is
    invisible and never contributes to the loss.
    """

    def __init__(self, tokenizer, loss_scope: str, pad_policy: str, multiple_of: int = 8):
        """Configure padding and the target-token rule.

        Args:
            tokenizer: provides the pad / EOS / BOS ids.
            loss_scope: ``objective.loss_scope``, "full" or "response".
            pad_policy: ``objective.pad_policy``, "attention_mask" or "eos".
            multiple_of: pad the length up to a multiple of this (tensor-core friendly).
        """
        self.pad_id = tokenizer.eos_token_id if pad_policy == "eos" else tokenizer.pad_token_id
        self.bos_id = tokenizer.bos_token_id
        self.scope, self.pad_policy, self.multiple_of = loss_scope, pad_policy, multiple_of

    def __call__(self, rows):
        """Pad a list of tokenized rows into a batch.

        Args:
            rows: dataset rows with ``input_ids`` and ``prompt_len``.

        Returns:
            Dict of tensors: ``input_ids`` [B, T], ``attention_mask`` [B, T] (None
            with ``pad_policy = "eos"``), ``maskable`` [B, T] bool (the target
            tokens of the loss) and ``prompt_len`` [B].
        """
        T = max(len(r["input_ids"]) for r in rows)
        T = -(-T // self.multiple_of) * self.multiple_of
        B = len(rows)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        real = torch.zeros(B, T, dtype=torch.bool)
        prompt_len = torch.tensor([r["prompt_len"] for r in rows])
        for i, r in enumerate(rows):
            ids[i, :len(r["input_ids"])] = torch.tensor(r["input_ids"])
            real[i, :len(r["input_ids"])] = True
        pos = torch.arange(T)[None]
        visible = torch.ones_like(real) if self.pad_policy == "eos" else real
        if self.scope == "response":
            maskable = visible & (pos >= prompt_len[:, None])
        elif self.scope == "full":
            maskable = visible & (pos > 0) if self.bos_id is None else visible & (ids != self.bos_id) & (pos > 0)
        else:
            raise ValueError(f"Unknown loss_scope {self.scope!r}")
        return {"input_ids": ids, "attention_mask": real.long() if self.pad_policy != "eos" else None,
                "maskable": maskable, "prompt_len": prompt_len}
