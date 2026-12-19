"""RPCA / Principal Component Pursuit (secțiunea 4).

    min_{L,S} ||L||_* + lambda ||S||_1   cu   X = L + S   (sau ||X-L-S||_F <= delta)

Rezolvat cu metoda Lagrangianului augmentat (Inexact ALM, Lin et al. 2010).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def soft_threshold(A: np.ndarray, tau: float) -> np.ndarray:
    """Operatorul proximal al normei l1."""
    return np.sign(A) * np.maximum(np.abs(A) - tau, 0.0)


def singular_value_threshold(A: np.ndarray, tau: float):
    """Operatorul proximal al normei nucleare. Întoarce (matrice, rang)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s_thr = np.maximum(s - tau, 0.0)
    rank = int(np.count_nonzero(s_thr))
    return (U[:, :rank] * s_thr[:rank]) @ Vt[:rank], rank


@dataclass
class RPCAResult:
    L: np.ndarray
    S: np.ndarray
    n_iter: int
    converged: bool
    rank: int
    residual: float  # ||X - L - S||_F / ||X||_F


def rpca_pcp(
    X: np.ndarray,
    lam: float | None = None,
    tol: float = 1e-7,
    max_iter: int = 500,
    rho: float = 1.5,
) -> RPCAResult:
    """Principal Component Pursuit prin Inexact ALM.

    Parametri
    ---------
    lam : parametrul de regularizare; implicit 1/sqrt(max(m, p)) (valoarea teoretică).
    tol : toleranța relativă ||X-L-S||_F/||X||_F. Pentru zgomot cu ||E||_F <= delta
          alegeți tol ~ delta/||X||_F (constrângere relaxată, secțiunea 4).
    """
    X = np.asarray(X, dtype=float)
    m, p = X.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, p))

    norm_X = np.linalg.norm(X)
    spec = np.linalg.norm(X, 2)
    if norm_X == 0:
        z = np.zeros_like(X)
        return RPCAResult(z, z.copy(), 0, True, 0, 0.0)

    Y = X / max(spec, np.abs(X).max() / lam)  # dual inițial
    mu = 1.25 / spec
    mu_bar = mu * 1e7
    L = np.zeros_like(X)
    S = np.zeros_like(X)
    rank = 0
    res = np.inf
    converged = False

    for it in range(1, max_iter + 1):
        L, rank = singular_value_threshold(X - S + Y / mu, 1.0 / mu)
        S = soft_threshold(X - L + Y / mu, lam / mu)
        Z = X - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        res = np.linalg.norm(Z) / norm_X
        if res < tol:
            converged = True
            break

    return RPCAResult(L, S, it, converged, rank, float(res))
