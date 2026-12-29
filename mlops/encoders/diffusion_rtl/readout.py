"""How LLaDA gives its answer for an embedding (the ``Readout`` of embedding/core/family.py).

LLaDA is bidirectional and trained to fill [MASK] tokens, so the answer gets
its own positions: k ``[MASK]`` "answer slots" after the answer opening. The
model makes each slot's hidden state predictive of the token that belongs
there, so the slots hold its answer in vector form (pooled by ``answer``)::

    ... answer opening [M]*k

With property fields the k slots are repeated after each label::

    ... answer opening \\nFunction:[M]*k \\nArea:[M]*k \\nPower:[M]*k ...

All slots are filled in the same forward pass and attend to each other and to
the whole code. Robust vectors are supported (capability "masking"): the
input can be partially replaced by [MASK].

Every function gets the configuration's ``Layout`` (embedding/core/input/layout.py).
"""
from __future__ import annotations

# masking: robust vectors; fields: property fields
CAPABILITIES = frozenset({"masking", "fields"})


def answer_slots(ecfg: dict) -> int:
    """Number of [MASK] answer slots per answer (``embedding.num_answer_slots``)."""
    return ecfg["num_answer_slots"]


def extend_input(layout, ids: list[int], roles: list[int]):
    """Append the answer slots to an embedding input.

    Args:
        layout: the ``Layout`` (provides ``mask_id``, ``k`` and ``answer_part``).
        ids, roles: the shared part (prompt + code + text up to the answer opening).

    Returns:
        ``(ids, roles)`` followed by ``[MASK] * k``, or ``label + [MASK] * k`` per property field.
    """
    slot_ids, slot_roles = layout.answer_part(layout.mask_id, layout.k)
    return ids + slot_ids, roles + slot_roles
