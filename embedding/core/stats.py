"""Counters an ``Embedder`` collects while embedding (written to ``meta.json`` by the pipelines)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EmbedStats:
    """
    Attributes:
        batches: batches embedded so far.
        chunks: chunks built so far.
        openings_without_module: chunks whose answer opening needs a module name (``{module}``, e.g. the
            ``deeprtl_boiler`` preset) but whose code has no ``module <name>`` header; they get the
            opening without the name (``layout.py``).
    """
    batches: int = 0
    chunks: int = 0
    openings_without_module: int = 0
