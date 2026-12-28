"""Reading hidden states out of the network: which layers, and one forward pass stopped after the deepest.

Pooling them into vectors lives in pooling.py (``pool`` is re-exported here for compatibility)."""
from __future__ import annotations

import torch

from mlops.loading import find_blocks

from .pooling import pool  # noqa: F401 - kept importable from here


class _StopForward(Exception):
    """Raised by a forward hook once the deepest requested layer has run (stops the pass early)."""


def resolve_layers(spec, n_layers: int) -> list[int]:
    """Turn the ``embedding.layers`` spec into block indices.

    Args:
        spec: list of layer specs: ints are block indices (0 = token embeddings,
            i = output of block i, negative = counted from the end: -1 = last
            block); floats in (0, 1] are fractions of depth (0.75 -> 24 of 32).
        n_layers: number of transformer blocks.

    Returns:
        Sorted unique indices in [0, n_layers].

    Raises:
        ValueError: if a layer is out of range.
    """
    out = []
    for s in spec:
        if isinstance(s, float) and 0 < s <= 1:
            out.append(round(s * n_layers))
        elif int(s) < 0:
            out.append(n_layers + 1 + int(s))
        else:
            out.append(int(s))
    if any(not 0 <= i <= n_layers for i in out):
        raise ValueError(f"layers {spec} out of range for a {n_layers}-layer model")
    return sorted(set(out))


@torch.no_grad()
def capture_hidden(model, input_ids, attention_mask, layers: list[int]) -> dict[int, torch.Tensor]:
    """Hidden states after the requested blocks, from one forward pass.

    Forward hooks on the transformer blocks record the outputs; after the
    deepest requested block the hook raises ``_StopForward`` to skip the rest
    of the network and the large LM head.

    Args:
        model: the language model.
        input_ids: [B, T] ids.
        attention_mask: [B, T] 1 = real token, 0 = padding.
        layers: indices from ``resolve_layers``.

    Returns:
        Dict layer index -> [B, T, D] hidden states (0 = token embeddings).
    """
    _, blocks = find_blocks(model)
    out, hooks = {}, []

    def first_tensor(x):
        """Blocks may return a tuple; the hidden states are its first element."""
        return x[0] if isinstance(x, (tuple, list)) else x

    if 0 in layers:                                   # input of block 0 = token embeddings
        def pre(_m, args, kwargs):
            """Pre-hook on block 0: its input are the token embeddings (layer 0)."""
            out[0] = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        hooks.append(blocks[0].register_forward_pre_hook(pre, with_kwargs=True))
    last = max(layers)
    for i in layers:
        if i == 0:
            continue

        def post(_m, _a, output, i=i):
            """Post-hook on block i-1: record layer i; stop after the deepest one."""
            out[i] = first_tensor(output)
            if i == last:
                raise _StopForward
        hooks.append(blocks[i - 1].register_forward_hook(post))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask)
    except _StopForward:
        pass
    finally:
        for h in hooks:
            h.remove()
    return out
