"""Reading stored feature rows for kernel products, and exact float32 multiplication.

``RowStore`` opens one fold's rows of one LoRA seed (all shards, memory-mapped) and hands out one column
range at a time as a dense float32 matrix, so a fold never has to fit in RAM. ``exact_float32`` switches off
TF32 while multiplying: ternary products are integers, which full float32 holds exactly up to 2**24.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


@contextmanager
def exact_float32():
    """Full float32 matmuls (no TF32, whose 10-bit mantissa is inexact) inside the block, restored after."""
    old, old_prec = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
        torch.set_float32_matmul_precision(old_prec)


def device_of(choice: str) -> torch.device:
    """``kernel.device``: ``auto`` (CUDA when available), ``cpu`` or ``cuda``."""
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


class RowStore:
    """The stored rows of one fold and seed: per shard, memory-mapped arrays, read one column range at a time.

    Ternary rows have ``plus`` / ``minus`` uint8 [rows, width]; float rows ``values`` float32 [rows, width].
    Reading a block's byte range touches only those bytes of every row.
    """

    def __init__(self, parts: list[dict[str, np.ndarray]], ternary: bool):
        self.parts, self.ternary = parts, ternary
        self.n_rows = sum(len(next(iter(p.values()))) for p in parts)

    @classmethod
    def from_arrays(cls, ternary: bool, **arrays) -> "RowStore":
        """Rows held in memory (tests, small inputs)."""
        return cls([arrays], ternary)

    @classmethod
    def open(cls, shard_dirs: list[Path], fold: int, ternary: bool) -> "RowStore":
        """The rows of ``fold`` in the given shard folders (in this order), memory-mapped."""
        keys = ("plus", "minus") if ternary else ("values",)
        return cls([{k: np.load(d / f"{k}{fold}.npy", mmap_mode="r") for k in keys} for d in shard_dirs], ternary)

    def tile(self, start: int, end: int) -> np.ndarray:
        """Feature values of byte / entry range [start, end) of every row, as float32 (-1 / 0 / +1 if ternary)."""
        if self.ternary:
            p = np.concatenate([np.unpackbits(np.asarray(x["plus"][:, start:end]), axis=1) for x in self.parts])
            m = np.concatenate([np.unpackbits(np.asarray(x["minus"][:, start:end]), axis=1) for x in self.parts])
            return p.astype(np.float32) - m.astype(np.float32)
        return np.concatenate([np.asarray(x["values"][:, start:end]) for x in self.parts]).astype(np.float32)
