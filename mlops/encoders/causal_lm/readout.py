"""How a causal LM gives its answer for an embedding (the ``Readout`` of embedding/core/family.py).

A causal model's *last* input token is the only one that has seen the whole
input, and it is the one that predicts the first answer token - so it is the
answer position (PromptEOL, Jiang et al., 2023). No extra tokens are added::

    ... answer opening                                   <- last token

Not supported here:
* property fields - a causal model would read every field label in one pass,
  so each label's state would be conditioned on the earlier labels with no
  values between them, which corrupts the readout;
* robust vectors - a causal LM has no [MASK] token.
"""
from __future__ import annotations

from embedding.core.input.roles import SLOT

# neither masking nor fields (see above): those features are LLaDA only
CAPABILITIES = frozenset()


def answer_slots(ecfg: dict) -> int:
    """0: a causal model has no answer slots; its last token is the answer position."""
    return 0


def extend_input(layout, ids: list[int], roles: list[int]):
    """Mark the answer position of an embedding input: the last token's role becomes SLOT.

    Args:
        layout: the ``Layout``.
        ids, roles: the shared part of the input.

    Returns:
        ``(ids, roles)`` with the last token marked as the answer position.
    """
    return ids, roles[:-1] + [SLOT]
