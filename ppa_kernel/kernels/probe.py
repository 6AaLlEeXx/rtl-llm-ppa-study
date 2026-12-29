"""The probe part of the kernel, in closed form.

The probe f_k(x) = w_k . z(x) + b_k has grad_W f_k = z(x) in row k (zeros elsewhere) and grad_b f_k = the
unit vector e_k. After the transform T (``features/transforms.py``) the kernel of these pieces is

    K_probe((x, k), (x', l)) = delta_kl * (<T(z(x)), T(z(x'))> + 1)

so no gradient has to be computed or stored for the probe.
"""
from __future__ import annotations

import numpy as np

from ..features.transforms import probe_features


def probe_kernel(Z: np.ndarray, d: int, kind: str, keep: float, columns: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """``(K [R, C], diag [R])`` for standardised embeddings Z [N, D], d outputs, rows design-major.

    Args:
        Z: standardised embeddings (z = (e - mu) / sigma of the fold's probe).
        d: number of outputs.
        kind, keep: the transform (``ntk.transform``, ``ntk.keep``).
        columns: row indices of the kernel's columns, or None for all rows.
    """
    F = np.stack([probe_features(z, kind, keep) for z in Z])
    K = np.kron(F @ F.T + 1.0, np.eye(d))                 # [N, N] design kernel, block-diagonal over outputs
    cols = np.arange(K.shape[0]) if columns is None else np.asarray(columns)
    return K[:, cols], np.diag(K).copy()
