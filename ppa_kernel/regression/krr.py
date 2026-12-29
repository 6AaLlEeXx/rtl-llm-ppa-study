"""Kernel ridge regression for kernels of the form K(x, y) = <phi(x), phi(y)>.

    KRR(method="exact", lambda_rel=1e-2).fit(K_train, y).predict(K_test_train)
    KRR(...).fit_features(Phi_train, y).predict_features(Phi_test)      # K = Phi Phi^T

lambda = lambda_rel * ||K_train||_op (largest eigenvalue, by power iteration), so one value suits kernels of
any scale (as in Malladi et al.). Methods:

* ``exact``: (K + lambda I) alpha = y by Cholesky in float64 (a tiny jitter when lambda = 0).
* ``nystrom``: m landmark training points; K is approximated by K_nm K_mm^-1 K_mn and
  beta = (K_mn K_nm + lambda K_mm)^-1 K_mn y, predictions K_xm beta. Only the m landmark columns of the
  kernel are needed (the pipeline computes just those). ||K_train|| is estimated as (n / m) ||K_mm||.
* ``cg``: conjugate gradients on the exact system with a diagonal (Jacobi) preconditioner.
"""
from __future__ import annotations

import numpy as np


def op_norm(K: np.ndarray, iters: int = 2000, seed: int = 0) -> float:
    """Largest eigenvalue of a symmetric positive semi-definite matrix (power iteration)."""
    v = np.random.default_rng(seed).standard_normal(K.shape[0])
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = K @ v
        new = float(np.linalg.norm(w))
        if new == 0:
            return 0.0
        v = w / new
        if abs(new - lam) <= 1e-10 * new:
            return new
        lam = new
    return lam


def landmarks(train_rows: np.ndarray, m: int, seed: int) -> np.ndarray:
    """m landmark rows chosen from the training rows (sorted; all of them if m >= n)."""
    train_rows = np.asarray(train_rows)
    if m >= len(train_rows):
        return np.sort(train_rows)
    return np.sort(np.random.default_rng(seed).choice(train_rows, m, replace=False))


class KRR:
    """Kernel ridge regression (see the module docstring)."""

    METHODS = ("exact", "nystrom", "cg")            # the allowed krr.method values

    def __init__(self, method: str = "exact", lambda_rel: float = 1e-2, cg_tol: float = 1e-6, cg_max_iter: int = 1000):
        if method not in self.METHODS:
            raise ValueError(f"unknown KRR method {method!r}")
        self.method, self.lambda_rel, self.cg_tol, self.cg_max_iter = method, lambda_rel, cg_tol, cg_max_iter
        self.lam = None

    # ------------------------------------------------------------------ kernels
    def fit(self, K: np.ndarray, y: np.ndarray, K_mm: np.ndarray | None = None) -> "KRR":
        """Fit on the training kernel.

        Args:
            K: [n, n] training kernel (exact / cg), or [n, m] training-to-landmark kernel (nystrom).
            y: [n] targets.
            K_mm: [m, m] landmark kernel (nystrom only).
        """
        K, y = np.asarray(K, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if self.method == "nystrom":
            if K_mm is None:
                raise ValueError("nystrom needs K_mm (the landmark kernel)")
            return self._fit_nystrom(K, np.asarray(K_mm, dtype=np.float64), y)
        return self._fit_full(K, y)

    def _fit_full(self, K: np.ndarray, y: np.ndarray) -> "KRR":
        """exact / cg: (K + lambda I) alpha = y."""
        norm = op_norm(K)
        if norm == 0:                                   # an all-zero kernel explains nothing: predict 0
            self.lam, self.coef = 0.0, np.zeros(len(K))
            return self
        self.lam = self.lambda_rel * norm
        A = K + self.lam * np.eye(len(K))
        if self.lam == 0:                               # lambda_rel = 0: a tiny jitter keeps Cholesky defined
            A += 1e-10 * np.trace(K) / len(K) * np.eye(len(K))
        self.coef = self._cg(A, y) if self.method == "cg" else self._cholesky(A, y)
        return self

    def _fit_nystrom(self, K_nm: np.ndarray, K_mm: np.ndarray, y: np.ndarray) -> "KRR":
        """beta = (K_mn K_nm + lambda K_mm)^-1 K_mn y, lambda from ||K_train|| ~ (n / m) ||K_mm||."""
        norm = op_norm(K_mm)
        if norm == 0:
            self.lam, self.coef = 0.0, np.zeros(K_nm.shape[1])
            return self
        self.lam = self.lambda_rel * norm * K_nm.shape[0] / K_mm.shape[0]
        A = K_nm.T @ K_nm + self.lam * K_mm
        A += 1e-10 * np.trace(A) / len(A) * np.eye(len(A))
        self.coef = np.linalg.solve(A, K_nm.T @ y)
        return self

    def predict(self, K_test: np.ndarray) -> np.ndarray:
        """Predictions from the [t, n] test-to-training kernel ([t, m] test-to-landmark for nystrom)."""
        return np.asarray(K_test, dtype=np.float64) @ self.coef

    @staticmethod
    def _cholesky(A: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Solve A x = y for symmetric positive definite A."""
        try:
            L = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            raise ValueError("the kernel system is not positive definite; raise krr.lambda_rel") from None
        return np.linalg.solve(L.T, np.linalg.solve(L, y))

    def _cg(self, A: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Jacobi-preconditioned conjugate gradients on A x = y."""
        d = np.diag(A).copy()
        d[d <= 0] = 1.0
        x = np.zeros_like(y)
        r = y - A @ x
        z = r / d
        p = z.copy()
        rz = r @ z
        norm_y = np.linalg.norm(y) or 1.0
        for _ in range(self.cg_max_iter):
            if np.linalg.norm(r) <= self.cg_tol * norm_y:
                return x
            Ap = A @ p
            a = rz / (p @ Ap)
            x += a * p
            r -= a * Ap
            z = r / d
            rz_new = r @ z
            p = z + (rz_new / rz) * p
            rz = rz_new
        if np.linalg.norm(r) > self.cg_tol * norm_y:
            raise ValueError(f"conjugate gradients did not reach cg_tol {self.cg_tol} in {self.cg_max_iter} "
                             "iterations; raise krr.cg_max_iter or krr.lambda_rel")
        return x

    # ------------------------------------------------------------------ features
    def fit_features(self, Phi: np.ndarray, y: np.ndarray) -> "KRR":
        """Fit with K = Phi Phi^T (exact / cg)."""
        self._phi = np.asarray(Phi, dtype=np.float64)
        return self.fit(self._phi @ self._phi.T, y)

    def predict_features(self, Phi_test: np.ndarray) -> np.ndarray:
        """Predictions for test features (after ``fit_features``)."""
        return self.predict(np.asarray(Phi_test, dtype=np.float64) @ self._phi.T)
