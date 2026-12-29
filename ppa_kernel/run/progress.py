"""What the gradient stage is about to cost, and how far it is: printed so a wrong setting shows early.

``describe_features`` (once the new LoRA is attached and the row width is known, before the first backward
pass): rows, bytes on disk, backward passes, and a warning when the disk has less free space than the
features need. ``Progress``: done / total designs with elapsed time and an estimate of the time left.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path


def _size(n_bytes: float) -> str:
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n_bytes >= scale:
            return f"{n_bytes / scale:.1f} {unit}"
    return f"{n_bytes:.0f} B"


def describe_features(run, layout, n_chunks: int, folder: Path) -> str:
    """One message: the size and cost of the gradient features of ``run``."""
    S, F, N, d = len(run.k["ntk"]["lora_seeds"]), len(run.folds), run.N, run.d
    rows = N * F * d * S
    total = rows * layout.row_bytes
    msg = (f"gradient features: {N} designs x {F} folds x {d} targets x {S} seeds = {rows} rows of "
           f"{_size(layout.row_bytes)} = {_size(total)}; {n_chunks * F * d * S} backward passes "
           f"({n_chunks} chunks)")
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return msg
    if free < total:
        msg += f"\n  WARNING: only {_size(free)} free in {folder}; the features need {_size(total)} until the kernels are stored"
    return msg


class Progress:
    """Count finished designs and print elapsed time and the estimated time left."""

    def __init__(self, log, total: int):
        self.log, self.total, self.done, self.computed = log, total, 0, 0
        self.t0 = time.time()

    def skip(self, n: int) -> None:
        """Designs already done by an earlier (interrupted) run."""
        self.done += n

    def step(self, n: int, what: str) -> None:
        """``n`` more designs computed now."""
        self.done += n
        self.computed += n
        elapsed = time.time() - self.t0
        left = elapsed / self.computed * (self.total - self.done)
        self.log(f"{what} ({elapsed:.0f} s, about {left:.0f} s left)")
