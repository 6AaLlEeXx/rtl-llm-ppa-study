"""Pooling: the hidden states of one layer -> one vector per sequence, by token role.

Every strategy is a function registered under its ``embedding.pooling`` name with ``@pooler``;
adding a strategy is one function here (plus its name in the ``embedding.pooling[]`` choices that
config.py validates; tests/test_config.py checks the two lists agree). A pooler gets the float32
hidden states ``h`` [B, T, D], the token roles [B, T] and a ``PoolContext`` (property fields,
robust-vector masked positions), and returns [B, D'] vectors.

    answer       the answer positions: LLaDA's [MASK] slots / LLaMA's last token. With property
                 fields, ``field_mode="mean"`` averages all field slots (D' = D) and ``"concat"``
                 averages each field separately and concatenates them in field order (D' = n_fields*D).
    code_mean    mean over code tokens        code_max   max over code tokens
    all_mean     mean over all non-padding tokens
    last_token   the last non-padding token (with raw code: the last code token, the only one a causal
                 model has read the whole design with - the usual decoder embedding)
    masked_mean  mean over the positions a robust view replaced by [MASK] (needs embedding.robust):
                 the states the model is trained on - each predicts its own hidden token from the rest

Shift-1 models (Dream family: DiffuCoder, Dream-Coder) predict token i from the state at position i - 1, so
the states that hold the answer of slot i, or the prediction of masked token i, sit one position earlier.
With ``PoolContext.shift = 1`` the answer positions and the masked positions are read there (``read_at``);
``code_mean`` / ``code_max`` / ``all_mean`` / ``last_token`` read the tokens' own states, as for every model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..input.roles import CODE, FIELD_BASE, PAD, SLOT


@dataclass
class PoolContext:
    """What a pooler may need besides the hidden states and roles.

    Attributes:
        n_fields: number of property fields (0 = fields off).
        field_mode: "mean" or "concat" (``embedding.answer_fields.pooling``).
        extra: [B, T] bool of randomly masked input positions (robust vectors with
            ``pool_over="masked_and_answer"``), or None; only the ``answer`` pooler uses it.
        masked: [B, T] bool of the positions the current robust view masked, or None (no robust
            vectors); only the ``masked_mean`` pooler uses it.
        shift: 1 for models that predict token i at position i - 1 (answer / masked positions are read
            one earlier), else 0.
    """
    n_fields: int = 0
    field_mode: str = "mean"
    extra: torch.Tensor | None = None
    masked: torch.Tensor | None = None
    shift: int = 0


def read_at(select: torch.Tensor, shift: int) -> torch.Tensor:
    """The positions whose states predict the ``select`` [B, T] positions: themselves, or one earlier."""
    if not shift:
        return select
    out = torch.zeros_like(select)
    out[:, :-shift] = select[:, shift:]
    return out


POOLERS: dict[str, Callable[[torch.Tensor, torch.Tensor, PoolContext], torch.Tensor]] = {}


def pooler(name: str):
    """Register a pooling strategy under ``name`` (its ``embedding.pooling`` value)."""
    def register(fn):
        POOLERS[name] = fn
        return fn
    return register


def masked_mean(h: torch.Tensor, select: torch.Tensor) -> torch.Tensor:
    """Mean of ``h`` [B, T, D] over the positions where ``select`` [B, T] is True -> [B, D] (zeros if none)."""
    w = select.float()[..., None]
    return (h * w).sum(1) / w.sum(1).clamp(min=1)


def mean_over(name: str, select: Callable[[torch.Tensor], torch.Tensor]) -> None:
    """Register a pooler that averages the tokens ``select(roles)`` picks."""
    pooler(name)(lambda h, roles, ctx: masked_mean(h, select(roles)))


mean_over("code_mean", lambda roles: roles == CODE)
mean_over("all_mean", lambda roles: roles != PAD)


@pooler("last_token")
def _last_token(h, roles, ctx):
    """The hidden state of each row's last non-padding position (padding on either side)."""
    real = roles != PAD
    pos = torch.arange(roles.shape[1], device=roles.device).expand_as(roles)
    last = torch.where(real, pos, torch.full_like(pos, -1)).amax(1)
    return h[torch.arange(h.shape[0], device=h.device), last]


@pooler("masked_mean")
def _masked_mean(h, roles, ctx):
    """Mean over the positions this robust view masked (a view that masked nothing gives zeros)."""
    if ctx.masked is None:
        raise ValueError("pooling 'masked_mean' needs robust vectors (embedding.robust.enabled = true)")
    return masked_mean(h, read_at(ctx.masked, ctx.shift))


@pooler("code_max")
def _code_max(h, roles, ctx):
    """Element-wise max over the code tokens."""
    return h.masked_fill(~(roles == CODE)[..., None], -torch.inf).amax(1)


@pooler("answer")
def _answer(h, roles, ctx):
    """The answer positions (SLOT, or the property-field slots), plus robust masked positions if given."""
    if ctx.n_fields == 0 or ctx.field_mode == "mean":
        select = (roles == SLOT) if ctx.n_fields == 0 else (roles >= FIELD_BASE)
        select = select | ctx.extra if ctx.extra is not None else select
        return masked_mean(h, read_at(select, ctx.shift))
    parts = [masked_mean(h, read_at(roles == FIELD_BASE + f, ctx.shift)) for f in range(ctx.n_fields)]
    if ctx.extra is not None:
        parts.append(masked_mean(h, read_at(ctx.extra, ctx.shift)))
    return torch.cat(parts, -1)


def pool(hidden: torch.Tensor, roles: torch.Tensor, how: str, n_fields: int = 0,
         field_mode: str = "mean", extra: torch.Tensor | None = None,
         masked: torch.Tensor | None = None, shift: int = 0) -> torch.Tensor:
    """Pool the hidden states of one layer into one vector per sequence.

    Args:
        hidden: [B, T, D] hidden states.
        roles: [B, T] token roles (see roles.py).
        how: a registered strategy (module docstring).
        n_fields, field_mode, extra, masked, shift: see ``PoolContext``.

    Returns:
        [B, D'] float32 vectors.
    """
    if how not in POOLERS:
        raise ValueError(f"unknown pooling {how!r}; available: {', '.join(sorted(POOLERS))}")
    return POOLERS[how](hidden.float(), roles, PoolContext(n_fields, field_mode, extra, masked, shift))
