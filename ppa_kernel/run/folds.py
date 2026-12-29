"""The validation folds of a run, with their kernel rows.

``CircuitNetData.folds`` decides which designs validate (clean only) and which train; a ``Fold`` adds what
the kernel stages need: the rows of those designs (``features.layout.rows_of``: d rows per design) and, for
Nystrom KRR, the landmark rows (the kernel's columns), drawn from the fold's training rows only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..features.layout import rows_of
from ..regression.krr import landmarks


@dataclass(frozen=True)
class Fold:
    """One validation fold.

    Attributes:
        index: fold number.
        train, val: design indices (into the run's designs).
        d: outputs per design.
        columns: kernel column rows (Nystrom landmarks), or None for all rows.
    """
    index: int
    train: np.ndarray
    val: np.ndarray
    d: int
    columns: np.ndarray | None

    @property
    def train_rows(self) -> np.ndarray:
        return rows_of(self.train, self.d)

    @property
    def val_rows(self) -> np.ndarray:
        return rows_of(self.val, self.d)

    def kernel_columns(self, n_rows: int) -> np.ndarray:
        """Row indices of the stored kernels' columns: all ``n_rows`` rows, or the landmarks."""
        return np.arange(n_rows) if self.columns is None else self.columns


def make_folds(data, kcfg: dict, d: int) -> list[Fold]:
    """The run's folds (``validation.folds``, ``validation.seed``), with landmarks for ``krr.method = nystrom``."""
    r = kcfg["krr"]
    out = []
    for f, (train, val) in enumerate(data.folds(kcfg["validation"]["folds"], kcfg["validation"]["seed"])):
        cols = landmarks(rows_of(train, d), r["nystrom_m"], r["seed"]) if r["method"] == "nystrom" else None
        out.append(Fold(f, train, val, d, cols))
    return out
