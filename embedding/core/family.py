"""What the embedding core needs from a model family (``mlops/encoders/<family>/readout.py``).

A family readout is a plain module; ``Readout`` only documents (and lets a type checker verify)
the functions and constants it must have. The core never looks inside the model beyond this.

Capabilities (``CAPABILITIES``) name what a family can do; features that need one declare it and
``check_capabilities`` reports a missing one with the reason below. The experiment jobs
(``embedding/pipelines/experiment.py``) use the same names in ``Job.needs``.
"""
from __future__ import annotations

from typing import Protocol

# capability -> why a feature needs it (the error message when the family lacks it)
WHY = {
    "masking": "parts of the input are replaced by [MASK]; only diffusion models have one",
    "fields": "the answer slots of the fields must see each other; diffusion models only",
}


class Readout(Protocol):
    """Where a family's answer sits in the input.

    ``layout`` is the ``embedding.core.input.layout.Layout`` of the configuration (prompt and answer parts).
    """

    CAPABILITIES: frozenset[str]

    def answer_slots(self, ecfg: dict) -> int:
        """Answer positions per answer that the family appends (0 = it reads an existing token)."""

    def extend_input(self, layout, ids: list[int], roles: list[int]) -> tuple[list[int], list[int]]:
        """Append the family part (the answer positions) to one input."""


def check_capabilities(readout, needs: dict[str, str]) -> None:
    """Raise ``ValueError`` for the first needed capability the family lacks.

    Args:
        readout: the family readout module.
        needs: capability -> the feature that needs it (e.g. ``{"masking": "robust vectors"}``).
    """
    for cap, feature in needs.items():
        if cap not in readout.CAPABILITIES:
            raise ValueError(f"{feature}: {WHY[cap]}")
