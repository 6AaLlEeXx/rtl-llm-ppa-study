"""The LoRA part of the kernel, computed block by block from stored feature rows.

For one fold and one LoRA seed the rows are read one transformer block at a time (``PieceLayout``) and
multiplied tile by tile. Ternary tiles are -1 / 0 / +1 float32 matrices, so every entry of a product is an
integer (agreements minus disagreements among the kept entries), exact in float32 with TF32 off. The kernel
of a long vector is the sum of the kernels of its parts, so the sum over blocks is exactly the full kernel.

Returned per fold and seed: the kernel summed over blocks (``lora``), the same with every block scaled to unit
mean diagonal over the fold's training rows (``lora_blocknorm``, for ``kernel.layer_weighting = normalize``),
their diagonals, and optionally every block's kernel. ``columns`` restricts the kernel to some rows' columns
(Nystrom landmarks: N x m instead of N x N).
"""
from __future__ import annotations

import numpy as np
import torch

from ..features.layout import PieceLayout
from .rows import RowStore, exact_float32


def block_kernel(rows: RowStore, lo: int, hi: int, cols: np.ndarray, device: torch.device,
                 step: int) -> tuple[np.ndarray, np.ndarray]:
    """``(K [R, C], diag [R])`` (float64) of the feature range [lo, hi) of every row, ``step`` bytes / entries per tile."""
    K = torch.zeros((rows.n_rows, len(cols)), dtype=torch.float32, device=device)
    diag = torch.zeros(rows.n_rows, dtype=torch.float32, device=device)
    for s in range(lo, hi, step):
        A = torch.from_numpy(rows.tile(s, min(s + step, hi))).to(device)
        K += A @ A[cols].T
        diag += (A * A).sum(1)
    return K.double().cpu().numpy(), diag.double().cpu().numpy()


def lora_kernels(rows: RowStore, layout: PieceLayout, columns: np.ndarray | None, device: torch.device,
                 tile_columns: int, save_blocks: bool, scale_rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Kernels of one seed's stored rows.

    Args:
        rows: the stored rows (``RowStore``).
        layout: the piece layout of the rows.
        columns: row indices of the kernel's columns, or None for all rows.
        device: where to multiply.
        tile_columns: feature entries per tile (``kernel.tile_columns``).
        save_blocks: also return every block's kernel (``block_<b>``).
        scale_rows: rows whose mean diagonal scales each block in ``lora_blocknorm`` (the fold's training
            rows, so nothing is derived from validation designs); default all rows.

    Returns:
        ``lora`` [R, C], ``lora_blocknorm`` [R, C], ``diag`` [R], ``diag_blocknorm`` [R] (float64), and
        ``block_<b>`` [R, C] (float32) with ``save_blocks``.
    """
    n = rows.n_rows
    cols = np.arange(n) if columns is None else np.asarray(columns)
    total, normed = np.zeros((n, len(cols))), np.zeros((n, len(cols)))
    diag, diag_n = np.zeros(n), np.zeros(n)
    blocks = {}
    step = tile_columns // 8 if layout.ternary else tile_columns         # 8 entries per byte when packed
    with exact_float32():
        for b in sorted(set(layout.blocks)):
            Kb, db = block_kernel(rows, *layout.block_range(b), cols, device, step)
            ref = db if scale_rows is None else db[scale_rows]
            scale = ref.mean() if ref.mean() > 0 else 1.0                 # a block without features keeps scale 1
            total += Kb
            normed += Kb / scale
            diag += db
            diag_n += db / scale
            if save_blocks:
                blocks[f"block_{b}"] = Kb.astype(np.float32)
    return {"lora": total, "lora_blocknorm": normed, "diag": diag, "diag_blocknorm": diag_n, **blocks}
