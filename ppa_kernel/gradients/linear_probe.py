"""The linear probe f(x) = W (e(x) - mu) / sigma + b, and how it is trained.

The probe is fitted in closed form (ridge regression, ``probe.lambda``) on standardised embeddings:
exact, deterministic and instant. Standardisation matters because LLM embeddings are strongly
anisotropic (all vectors in a narrow cone), and the probe's weights enter every LoRA gradient feature
(grad_B f_k = J^T w_k). mu, sigma and the targets' scale come from the training designs only.

``LinearProbeTrainer`` embeds texts with a ``DiffEmbedder`` and fits; the pipeline fits on cached
embeddings with ``fit_probe`` (``run/stages.py``). (Formerly ``ppa_kernel/linear_probe_trainer.py``; that
import path still works.)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class LinearProbe(nn.Module):
    """``f(e) = W (e - mu) / sigma + b`` with d outputs; W, b are parameters, mu, sigma fixed buffers."""

    def __init__(self, mu: np.ndarray, sigma: np.ndarray, W: np.ndarray, b: np.ndarray):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sigma", torch.as_tensor(sigma, dtype=torch.float32))
        self.W = nn.Parameter(torch.as_tensor(W, dtype=torch.float32))
        self.b = nn.Parameter(torch.as_tensor(b, dtype=torch.float32))

    def standardize(self, e: torch.Tensor) -> torch.Tensor:
        """z = (e - mu) / sigma."""
        return (e - self.mu) / self.sigma

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        """[..., D] embeddings -> [..., d] outputs."""
        return self.standardize(e) @ self.W.T + self.b

    def numpy_outputs(self, E: np.ndarray) -> np.ndarray:
        """Outputs for [n, D] embeddings in float64 (used as f0 by KRR)."""
        mu, sd = self.mu.double().cpu().numpy(), self.sigma.double().cpu().numpy()
        return ((E.astype(np.float64) - mu) / sd) @ self.W.detach().double().cpu().numpy().T + \
            self.b.detach().double().cpu().numpy()

    def state(self) -> dict:
        """mu, sigma, W, b as numpy arrays (saved in the probe stage's ``probe.npz``)."""
        return {k: v.detach().cpu().numpy() for k, v in (("mu", self.mu), ("sigma", self.sigma), ("W", self.W), ("b", self.b))}

    @classmethod
    def from_state(cls, s) -> "LinearProbe":
        """The probe saved by ``state``."""
        return cls(s["mu"], s["sigma"], s["W"], s["b"])


def fit_probe(E: np.ndarray, Y: np.ndarray, lam: float) -> LinearProbe:
    """Ridge regression of Y [n, d] on standardised E [n, D].

    sigma of a constant embedding dimension is set to 1 (the dimension is then 0 after centring).
    With ``lam = 0`` the minimum-norm least-squares solution is used.
    """
    E, Y = E.astype(np.float64), Y.astype(np.float64)
    mu, sigma = E.mean(0), E.std(0)
    sigma[sigma < 1e-8] = 1.0
    Z = (E - mu) / sigma
    Yc = Y - Y.mean(0)
    n, D = Z.shape
    if lam == 0:
        W = np.linalg.lstsq(Z, Yc, rcond=None)[0].T
    elif n < D:                                            # dual form: an n x n system
        W = (Z.T @ np.linalg.solve(Z @ Z.T + lam * np.eye(n), Yc)).T
    else:
        W = np.linalg.solve(Z.T @ Z + lam * np.eye(D), Z.T @ Yc).T
    return LinearProbe(mu, sigma, W, Y.mean(0))


class LinearProbeTrainer:
    """Embed designs and fit a probe on them (``probe.lambda``)."""

    def __init__(self, diff_embedder, lam: float):
        self.diff, self.lam = diff_embedder, lam

    def fit(self, texts: list[str], Y: np.ndarray) -> tuple[LinearProbe, np.ndarray]:
        """``(probe, embeddings [n, D])`` for Verilog texts and targets Y [n, d] (already transformed)."""
        E = np.stack([self.diff.embed(t)[0] for t in texts])
        return fit_probe(E, Y, self.lam), E
