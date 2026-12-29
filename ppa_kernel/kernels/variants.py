"""The kernels of one fold and the four variants every run reports.

    probe       the probe alone (no kernel: KRR is not run, predictions are f0)
    probe_ntk   the probe-gradient kernel                (with identity: ridge regression on the embeddings)
    lora_ntk    the LoRA-gradient kernel
    entk        both: w_p K_probe + w_l K_lora           (krr.part_weights)

``krr.normalize_parts`` first scales each part to unit mean diagonal over the fold's training rows, so the
weights mean "relative importance"; with false, weights 1 give the exact eNTK sum. Variants are registered
with ``@variant``; the order of ``VARIANTS`` is the column order of every result file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..features.layout import output_of


@dataclass
class FoldKernels:
    """The stored kernels of one fold (seeds averaged). Rows are all N*d rows; columns all rows or the landmarks.

    Attributes:
        lora, lora_blocknorm: LoRA kernel summed over blocks, plain and with blocks at unit mean diagonal.
        diag, diag_blocknorm: their diagonals [N*d] (over all rows, also with Nystrom columns).
        probe, diag_probe: the probe kernel and its diagonal.
    """
    lora: np.ndarray
    lora_blocknorm: np.ndarray
    diag: np.ndarray
    diag_blocknorm: np.ndarray
    probe: np.ndarray
    diag_probe: np.ndarray

    FILES = ("lora", "lora_blocknorm", "diag", "diag_blocknorm", "probe", "diag_probe")

    @classmethod
    def load(cls, folder: Path) -> "FoldKernels":
        return cls(**{name: np.load(folder / f"{name}.npy") for name in cls.FILES})


@dataclass(frozen=True)
class KernelSettings:
    """The settings that turn stored kernels into a variant's kernel."""
    layer_weighting: str            # kernel.layer_weighting: "none" | "normalize" (blocks at unit mean diagonal)
    per_output: bool                # ntk.outputs == "per_output": LoRA kernel 0 between different outputs
    normalize_parts: bool           # krr.normalize_parts
    part_weights: tuple             # krr.part_weights (w_probe, w_lora)
    d: int                          # outputs per design

    @classmethod
    def from_config(cls, kcfg: dict, d: int) -> "KernelSettings":
        return cls(kcfg["kernel"]["layer_weighting"], kcfg["ntk"]["outputs"] == "per_output",
                   kcfg["krr"]["normalize_parts"], tuple(kcfg["krr"]["part_weights"]), d)


def kernel_parts(K: FoldKernels, s: KernelSettings, train_rows: np.ndarray,
                 cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(K_probe, K_lora)`` [R, C] of a fold, prepared as the settings say (see the module docstring)."""
    Kl, dl = (K.lora_blocknorm, K.diag_blocknorm) if s.layer_weighting == "normalize" else (K.lora, K.diag)
    if s.per_output:
        Kl = Kl * (output_of(np.arange(Kl.shape[0]), s.d)[:, None] == output_of(cols, s.d)[None, :])
    Kp = K.probe
    if s.normalize_parts:
        Kp = Kp / K.diag_probe[train_rows].mean()
        Kl = Kl / max(dl[train_rows].mean(), 1e-30)
    return Kp, Kl


VARIANT_KERNELS: dict[str, Callable] = {}


def variant(name: str):
    """Register ``fn(K_probe, K_lora, (w_probe, w_lora)) -> kernel`` as a variant with a kernel."""
    def wrap(fn):
        VARIANT_KERNELS[name] = fn
        return fn
    return wrap


@variant("probe_ntk")
def _probe_ntk(Kp, Kl, w):
    return Kp


@variant("lora_ntk")
def _lora_ntk(Kp, Kl, w):
    return Kl


@variant("entk")
def _entk(Kp, Kl, w):
    return w[0] * Kp + w[1] * Kl


VARIANTS = ("probe", *VARIANT_KERNELS)          # "probe" has no kernel: its predictions are the probe's


def variant_kernel(K: FoldKernels, name: str, s: KernelSettings, train_rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The kernel [R, C] of variant ``name`` (not ``probe``) for one fold."""
    Kp, Kl = kernel_parts(K, s, train_rows, cols)
    return VARIANT_KERNELS[name](Kp, Kl, s.part_weights)
