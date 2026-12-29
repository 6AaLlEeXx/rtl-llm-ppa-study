"""Batching: length-grouped batch order, token-budget packing and the padding collator.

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


def padded_length(n: int, multiple_of: int = 8) -> int:
    """The length the collator pads a row of ``n`` tokens to (a multiple of ``multiple_of``)."""
    return -(-n // multiple_of) * multiple_of


def pack_by_tokens(rows: list[int], lengths, budget: int, multiple_of: int = 8) -> list[list[int]]:
    """Split ``rows`` into micro-batches whose padded size (rows x longest padded row) stays within ``budget``
    tokens: many short rows or few long ones (``training.max_tokens_per_micro_batch``).

    Rows are taken longest first, so each micro-batch holds rows of similar length (little padding). A row
    longer than the budget on its own forms a micro-batch alone. Deterministic: the same rows give the same
    micro-batches.
    """
    order = sorted(rows, key=lambda i: (-lengths[i], i))
    out, cur, width = [], [], 0
    for i in order:
        w = max(width, padded_length(lengths[i], multiple_of))
        if cur and (len(cur) + 1) * w > budget:
            out.append(cur)
            cur, w = [], padded_length(lengths[i], multiple_of)
        cur.append(i)
        width = w
    if cur:
        out.append(cur)
    return out


class Collator:
    """Pad rows and mark the *target* tokens - the ones the loss is computed on.

    ``maskable`` (named after the diffusion case) depends on ``objective.loss_scope``:
      * ``full``     - every real token except BOS (pre-training style; LLaDA Eq. 3);
      * ``response`` - only response tokens (SFT style; LLaDA Eq. 5);
      * ``code&response`` - response tokens and the module code inside the prompt (``code_start`` /
        ``code_end`` of each row, ``pipeline.make_tokenize_fn``), never the instruction or template text.
    LLaDA may mask exactly these tokens; the autoregressive baseline predicts
    exactly these tokens from their prefix - the same targets for both.

    With ``pad_policy == "eos"`` padding is EOS (or the registry's ``fill_token``, e.g. <|dlm_pad|> for
    DiffuCoder-Instruct), is attended to, and counts as response (the LLaDA / Dream SFT recipe). With
    ``"attention_mask"`` padding is invisible and never contributes to the loss.
    """

    def __init__(self, tokenizer, loss_scope: str, pad_policy: str, multiple_of: int = 8):
        """Configure padding and the target-token rule.

        Args:
            tokenizer: provides the pad / EOS / BOS ids.
            loss_scope: ``objective.loss_scope``, "full", "response" or "code&response".
            pad_policy: ``objective.pad_policy``, "attention_mask" or "eos".
            multiple_of: pad the length up to a multiple of this (tensor-core friendly).
        """
        fill = getattr(tokenizer, "response_fill_id", None)              # registry fill_token (DiffuCoder: <|dlm_pad|>)
        self.pad_id = (fill if fill is not None else tokenizer.eos_token_id) if pad_policy == "eos" else tokenizer.pad_token_id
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
            # position 0 is never a target: a model that predicts token i at position i-1 (Dream) cannot
            # predict it; only matters for tokenizers without BOS and an empty prompt (raw code)
            maskable = visible & (pos >= prompt_len[:, None]) & (pos > 0)
        elif self.scope == "full":
            maskable = visible & (pos > 0) if self.bos_id is None else visible & (ids != self.bos_id) & (pos > 0)
        elif self.scope == "code&response":
            if any("code_start" not in r for r in rows):
                raise ValueError("loss_scope 'code&response' needs rows with code spans (code_start / code_end); the "
                                 "dataset was tokenized without them - build it with this loss_scope "
                                 "(mlops/data/pipeline.py build_datasets)")
            cs = torch.tensor([r["code_start"] for r in rows])[:, None]
            ce = torch.tensor([r["code_end"] for r in rows])[:, None]
            code = (pos >= cs) & (pos < ce)
            maskable = visible & ((pos >= prompt_len[:, None]) | code) & (pos > 0)
        else:
            raise ValueError(f"Unknown loss_scope {self.scope!r}")
        return {"input_ids": ids, "attention_mask": real.long() if self.pad_policy != "eos" else None,
                "maskable": maskable, "prompt_len": prompt_len}
